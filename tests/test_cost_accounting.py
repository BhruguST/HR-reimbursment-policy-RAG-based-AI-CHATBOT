"""Focused unit tests for transparent 4-category cost accounting, anti-double-counting rules,
allocation assumptions, workload comparability checks, and the zero-correct-answers edge case.
Runs fully offline with no Postgres, Redis, or live LLM calls required.
"""
import pytest

from hrassist import meter
from hrassist.report_gen import build_quality_report_markdown


def _sample_price_table(*, includes_local: bool = True) -> dict:
    return {
        "price_date": "2026-12-07",
        "usd_inr": 85.0,
        "models": {
            "groq/openai/gpt-oss-120b": {"in_per_m": 12.75, "out_per_m": 51.00},
            "groq/openai/gpt-oss-20b": {"in_per_m": 6.38, "out_per_m": 25.50},
        },
        "embedding": {
            "local-bge-small": {"per_m": 0.0, "hosted": False},
            "hosted-embed-v1": {"per_m": 10.0, "hosted": True},
        },
        "reranker": {
            "local-bge-reranker": {"per_search": 0.0, "hosted": False},
        },
        "compute": {"inr_per_cpu_second": 0.0005, "basis": "assumed"},
        "infra": {
            "monthly_inr": 3000.0,
            "expected_monthly_queries": 10000,
            "includes_local_compute": includes_local,
            "basis": "assumed",
        },
        "ingestion": {
            "expected_lifetime_queries": 50000,
            "basis": "assumed",
        },
    }


def test_direct_and_allocation_formulas_full_precision():
    pt = _sample_price_table()
    # Direct LLM formula: (1000 * 12.75 + 200 * 51.00) / 1e6 = 0.02295
    assert meter.llm_cost("groq/openai/gpt-oss-120b", 1000, 200, pt=pt) == pytest.approx(0.02295, rel=1e-12)
    # Local embedding has 0 hosted fee; hosted embedding charges per 1M tokens
    assert meter.embed_cost("local-bge-small", 5000, pt=pt) == 0.0
    assert meter.embed_cost("hosted-embed-v1", 5000, pt=pt) == pytest.approx(0.05, rel=1e-12)
    # Fixed infra allocation: 3000 / 10000 = 0.30 per query turn
    assert meter.infra_alloc_per_query(pt=pt) == pytest.approx(0.30, rel=1e-12)
    # Compute estimate: 1.5 CPU-s * 0.0005 = 0.00075
    assert meter.compute_cost(1.5, pt=pt) == pytest.approx(0.00075, rel=1e-12)

    assump = meter.accounting_assumptions(pt=pt)
    assert assump["infra_basis"] == "assumed"
    assert assump["ingestion_basis"] == "assumed"
    assert assump["compute_basis"] == "assumed"
    assert assump["infra_alloc_per_turn_inr"] == pytest.approx(0.30, rel=1e-12)


def test_no_double_counting_context_and_local_compute():
    stage_rows = [
        {"stage": "llm", "model": "groq/openai/gpt-oss-120b", "calls": 2, "in_tokens": 2000, "out_tokens": 400, "cost_inr": 0.0459},
        # Context tokens are already billed in llm.in_tokens; must contribute 0.0 even if non-zero tokens logged
        {"stage": "context", "model": None, "calls": 2, "in_tokens": 500, "out_tokens": 0, "cost_inr": 0.0},
        # Local components
        {"stage": "embed", "model": "local-bge-small", "calls": 2, "in_tokens": 100, "out_tokens": 0, "cost_inr": 0.0012},
        {"stage": "rerank", "model": "local-bge-reranker", "calls": 2, "in_tokens": 0, "out_tokens": 0, "cost_inr": 0.0020},
        {"stage": "guard_in", "model": "presidio+regex", "calls": 2, "in_tokens": 0, "out_tokens": 0, "cost_inr": 0.0003},
        # Allocations
        {"stage": "infra_alloc", "model": None, "calls": 2, "in_tokens": 0, "out_tokens": 0, "cost_inr": 0.60},
        {"stage": "ingest_alloc", "model": None, "calls": 2, "in_tokens": 0, "out_tokens": 0, "cost_inr": 0.0001},
    ]

    # Case 1: Self-hosted infra covers local compute -> local estimate excluded from all-in (no double count!)
    pt_incl = _sample_price_table(includes_local=True)
    agg_incl = meter.aggregate_stage_rows(stage_rows, pt=pt_incl)
    assert agg_incl["context_fee_inr"] == 0.0
    assert agg_incl["context_tokens_telemetry"] == 500
    assert agg_incl["direct_variable_total_inr"] == pytest.approx(0.0459, rel=1e-12)
    assert agg_incl["local_estimate_total_inr"] == pytest.approx(0.0035, rel=1e-12)
    assert agg_incl["fixed_infra_total_inr"] == pytest.approx(0.60, rel=1e-12)
    assert agg_incl["amortized_ingest_total_inr"] == pytest.approx(0.0001, rel=1e-12)
    assert agg_incl["all_in_total_inr"] == pytest.approx(0.0459 + 0.60 + 0.0001, rel=1e-12)

    # Case 2: If infra does NOT include local compute (e.g. serverless billing), local estimate IS included
    pt_excl = _sample_price_table(includes_local=False)
    agg_excl = meter.aggregate_stage_rows(stage_rows, pt=pt_excl)
    assert agg_excl["all_in_total_inr"] == pytest.approx(0.0459 + 0.0035 + 0.60 + 0.0001, rel=1e-12)

    # Meter explicitly refuses charging a separate context fee
    m = meter.Meter(con=None, session_id="s1", turn=1, config_id="opt-6-full", pt=pt_incl)
    with pytest.raises(ValueError, match="Context tokens"):
        m.record("context", 0.001, in_tok=100)


def test_hosted_embedding_classified_as_direct_variable():
    pt = _sample_price_table(includes_local=True)
    rows = [
        # 10,000 tokens * 10 INR/1M = 0.10 hosted direct + 0.0002 local client CPU estimate
        {"stage": "embed", "model": "hosted-embed-v1", "calls": 1, "in_tokens": 10000, "out_tokens": 0, "cost_inr": 0.1002},
    ]
    agg = meter.aggregate_stage_rows(rows, pt=pt)
    assert agg["direct_variable_total_inr"] == pytest.approx(0.10, rel=1e-12)
    assert agg["local_estimate_total_inr"] == pytest.approx(0.0002, rel=1e-12)


def test_meter_timed_uses_process_cpu_time_not_wall_time(monkeypatch):
    pt = _sample_price_table(includes_local=True)
    wall_vals = iter([100.0, 102.5])  # 2.5 seconds elapsed wall time (e.g. DB/network wait)
    cpu_vals = iter([10.0, 10.04])    # 0.04 seconds actual process CPU time
    monkeypatch.setattr(meter.time, "perf_counter", lambda: next(wall_vals))
    monkeypatch.setattr(meter.time, "process_time", lambda: next(cpu_vals))

    m = meter.Meter(con=None, session_id="s-cpu", turn=1, config_id="opt-6-full", pt=pt)
    with m.timed("retrieve", tier=0):
        pass

    # Local estimate must reflect 0.04s CPU time (0.00002), NOT 2.5s wall time (0.00125)
    assert m.local_estimate_inr == pytest.approx(0.04 * 0.0005, rel=1e-12)
    assert m.direct_variable_inr == 0.0

    # Adding fixed infra + direct LLM must reconcile without double-counting local_estimate_inr
    m.record("llm", 0.02, tier=2, model="groq/openai/gpt-oss-20b", in_tok=1000, out_tok=500)
    m.record_allocations(tier=2)
    bd = m.breakdown()
    assert bd["local_compute_timing_basis"] == "process_cpu_time"
    assert bd["fixed_infra_inr"] == pytest.approx(0.30, rel=1e-12)
    assert bd["all_in_inr"] == pytest.approx(0.02 + 0.30, rel=1e-12)
    assert m.total == pytest.approx(bd["all_in_inr"], rel=1e-12)


def test_one_time_ingestion_deduplication_and_amortization():
    pt = _sample_price_table(includes_local=True)
    # Simulate 3 repeated test ingests for v1.1 — only the latest row per stage should count
    rows = [
        {"id": 1, "stage": "ingest_embed", "model": "local-bge-small", "in_tokens": 1200, "out_tokens": 0, "cost_inr": 0.0005, "ts": "2026-12-08T01:00:00Z"},
        {"id": 2, "stage": "ingest_embed", "model": "local-bge-small", "in_tokens": 1200, "out_tokens": 0, "cost_inr": 0.0006, "ts": "2026-12-08T02:00:00Z"},
        {"id": 3, "stage": "ingest_rules", "model": "groq/openai/gpt-oss-120b", "in_tokens": 1800, "out_tokens": 3000, "cost_inr": 0.20, "ts": "2026-12-08T01:00:00Z"},
        {"id": 4, "stage": "ingest_rules", "model": "groq/openai/gpt-oss-120b", "in_tokens": 1800, "out_tokens": 3000, "cost_inr": 0.18, "ts": "2026-12-08T02:00:00Z"},
        {"id": 5, "stage": "ingest_faqs", "model": "groq/openai/gpt-oss-120b", "in_tokens": 1400, "out_tokens": 2000, "cost_inr": 0.12, "ts": "2026-12-08T02:01:00Z"},
    ]
    summary = meter.summarize_ingestion_rows(rows, domain="reimbursement", version="1.1", pt=pt)
    # Latest direct = 0.18 + 0.12 = 0.30 (NOT 0.20 + 0.18 + 0.12)
    assert summary["direct_inr"] == pytest.approx(0.30, rel=1e-12)
    # Latest local = 0.0006 (NOT 0.0005 + 0.0006)
    assert summary["local_estimate_inr"] == pytest.approx(0.0006, rel=1e-12)
    assert summary["total_incl_local_inr"] == pytest.approx(0.3006, rel=1e-12)
    # Amortized direct over 50,000 lifetime queries = 0.30 / 50000 = 0.000006
    assert summary["amortized_direct_per_query_inr"] == pytest.approx(0.30 / 50000.0, rel=1e-12)
    # Since includes_local=True, all-in amortization uses direct only (no local double count)
    assert summary["amortized_for_all_in_per_query_inr"] == pytest.approx(0.30 / 50000.0, rel=1e-12)


def test_reconciled_metrics_and_savings_vs_baseline():
    pt = _sample_price_table(includes_local=True)
    base = meter.compute_cost_metrics(
        conversations=50,
        turns=58,
        correct_conversations=50,
        direct_variable_total_inr=1.1594085,
        local_estimate_total_inr=0.004498,
        one_time_ingest_direct_inr=0.0,
        one_time_ingest_local_inr=0.0005,
        pt=pt,
    )
    opt = meter.compute_cost_metrics(
        conversations=50,
        turns=58,
        correct_conversations=49,
        direct_variable_total_inr=0.0454191,
        local_estimate_total_inr=0.010383,
        one_time_ingest_direct_inr=0.30,
        one_time_ingest_local_inr=0.0006,
        pt=pt,
    )

    assert base["reconciliation_diff_inr"] < 1e-12
    assert opt["reconciliation_diff_inr"] < 1e-12
    assert base["accuracy"] == pytest.approx(1.0, rel=1e-12)
    assert opt["accuracy"] == pytest.approx(49 / 50, rel=1e-12)
    assert opt["amortized_ingest_total_inr"] == pytest.approx((0.30 / 50000.0) * 58, rel=1e-12)
    assert opt["all_in_total_inr"] == pytest.approx(
        0.0454191 + (0.30 * 58) + ((0.30 / 50000.0) * 58), rel=1e-12
    )
    assert opt["cost_per_correct_inr"] == pytest.approx(opt["all_in_total_inr"] / 49, rel=1e-12)

    diff = meter.compare_to_baseline(opt, base)
    assert diff["accuracy_diff_pp"] == pytest.approx(-2.0, rel=1e-12)
    assert diff["direct_variable_savings_pct"] == pytest.approx(
        (1.1594085 - 0.0454191) / 1.1594085 * 100.0, rel=1e-12
    )
    assert diff["all_in_savings_pct"] > 0.0


def test_no_correct_answers_edge_case():
    pt = _sample_price_table(includes_local=True)
    base = meter.compute_cost_metrics(
        conversations=10,
        turns=12,
        correct_conversations=10,
        direct_variable_total_inr=0.20,
        local_estimate_total_inr=0.001,
        pt=pt,
    )
    zero_ok = meter.compute_cost_metrics(
        conversations=10,
        turns=12,
        correct_conversations=0,
        direct_variable_total_inr=0.05,
        local_estimate_total_inr=0.002,
        pt=pt,
    )

    assert zero_ok["accuracy"] == 0.0
    assert zero_ok["all_in_total_inr"] == pytest.approx(0.05 + 3.60, rel=1e-12)
    assert zero_ok["all_in_per_conv_inr"] == pytest.approx(0.365, rel=1e-12)
    # Critical: cost_per_correct_inr MUST be None (undefined), NEVER 0.0
    assert zero_ok["cost_per_correct_inr"] is None
    assert meter.format_inr(zero_ok["cost_per_correct_inr"]) == "N/A (0 correct)"

    cmp = meter.compare_to_baseline(zero_ok, base)
    assert cmp["accuracy_diff_pp"] == pytest.approx(-100.0, rel=1e-12)
    assert cmp["cost_per_correct_savings_inr"] is None
    assert cmp["cost_per_correct_savings_pct"] is None
    assert cmp["all_in_savings_pct"] == pytest.approx((0.38 - 0.365) / 0.38 * 100.0, rel=1e-12)

    # Report generator must format the zero-correct run cleanly without ZeroDivisionError
    reconciled = {
        "assumptions": meter.accounting_assumptions(pt),
        "postgres_available": False,
        "baseline": {
            "config_id": "baseline-v1",
            "domain": "reimbursement",
            "policy_version": "1.0",
            "price_date": "2026-12-07",
            "conversations": 10,
            "turns": 12,
            "correct_conversations": 10,
            "accuracy": base["accuracy"],
            "groundedness": 1.0,
            "retrieval_hit_rate": 1.0,
            "refusal_accuracy": 1.0,
            "wrong_cache_hits": 0,
            "tier0_pct": 0.0,
            "tier1_pct": 0.0,
            "tier2_pct": 0.0,
            "tier3_pct": 1.0,
            "gate_passed": True,
            "local_compute_timing_basis": "process_cpu_time",
            "cost_breakdown": base,
            "vs_baseline": meter.compare_to_baseline(base, base),
            "details": [],
        },
        "runs": [],
        "one_time_ingestion_by_version": [],
        "stages_by_config": {},
        "comparability": {
            "comparable_workload": True,
            "fully_controlled": True,
            "workload_fingerprint": "testfp1234",
            "workload_mismatches": [],
            "limitations": [],
            "per_config_notes": {},
        },
    }
    zero_run = {
        **reconciled["baseline"],
        "config_id": "opt-broken",
        "correct_conversations": 0,
        "accuracy": 0.0,
        "gate_passed": False,
        "cost_breakdown": zero_ok,
        "vs_baseline": cmp,
    }
    reconciled["runs"] = [reconciled["baseline"], zero_run]

    md = build_quality_report_markdown(reconciled, load_sim={})
    assert "N/A (0 correct)" in md
    assert "`opt-broken`" in md
    assert "**FAIL**" in md


def test_workload_comparability_checks_parity_and_flags_confounders():
    common_details = [
        {"id": "G01", "turns": [{"q": "Hotel cap for L3?", "retrieved_clauses": ["3.1", "4.1"]}]},
    ]
    base_run = {
        "config_id": "baseline-v1",
        "domain": "reimbursement",
        "policy_version": "1.0",
        "price_date": "2026-12-07",
        "conversations": 1,
        "turns": 1,
        "local_compute_timing_basis": "process_cpu_time",
        "details": common_details,
    }
    matching_opt = {**base_run, "config_id": "opt-6-full"}

    ok = meter.check_workload_comparability([base_run, matching_opt])
    assert ok["comparable_workload"] is True
    assert ok["fully_controlled"] is True
    assert ok["limitations"] == []

    # Different policy version must flag workload mismatch
    diff_ver = {**matching_opt, "policy_version": "1.1"}
    bad_ver = meter.check_workload_comparability([base_run, diff_ver])
    assert bad_ver["comparable_workload"] is False
    assert any("policy_version" in m for m in bad_ver["limitations"])

    # Duplicate retrieved clauses (cross-domain leakage) must flag non-controlled limitation
    leaked = {
        **matching_opt,
        "config_id": "opt-1-memory",
        "details": [{"id": "G01", "turns": [{"q": "Hotel cap for L3?", "retrieved_clauses": ["2.1", "2.1"]}]}],
    }
    bad_leak = meter.check_workload_comparability([base_run, leaked])
    assert bad_leak["comparable_workload"] is True
    assert bad_leak["fully_controlled"] is False
    assert any("duplicate clause IDs" in m for m in bad_leak["limitations"])


def test_cascaded_llm_guardrail_classified_as_direct_variable():
    pt = _sample_price_table(includes_local=True)
    # Local regex/Presidio guardrail stays a local compute estimate
    local_g = meter.classify_stage_row("guard_in", "presidio+regex", 0.0001, pt=pt)
    assert local_g["category"] == "local_estimate"
    assert local_g["direct_variable_inr"] == 0.0
    assert local_g["local_estimate_inr"] == pytest.approx(0.0001, rel=1e-12)

    # Small-LLM cascaded guardrail is billed as direct variable API cost
    llm_g = meter.classify_stage_row("guard_in", "groq/openai/gpt-oss-20b", 0.0028, in_tokens=300, pt=pt)
    assert llm_g["category"] == "direct_variable"
    assert llm_g["direct_variable_inr"] == pytest.approx(0.0028, rel=1e-12)
    assert llm_g["local_estimate_inr"] == 0.0
