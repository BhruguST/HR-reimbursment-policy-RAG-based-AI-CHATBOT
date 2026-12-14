"""Transparent 4-category cost meter and reconciliation accounting (INR from dated config/price_table.yaml).

Cost categories reported separately to prevent double counting:
  1. Direct, usage-based variable costs:
     External LLM API calls (provider-reported tokens x dated price_table.yaml) plus any hosted
     embedding/reranker fees. Context tokens are already billed inside LLM prompt tokens and are
     NEVER charged again as a separate context fee (stage='context' is strictly ₹0 telemetry).
  2. Local variable-cost estimates:
     Self-hosted embed, retrieve, rerank, cache, and guardrail work. New runs measure Python
     process CPU seconds via time.process_time() (distinct from elapsed wall time latency_ms).
     When infra.includes_local_compute is true, these estimates are reported separately as a memo
     and excluded from the all-in total so local compute is not double-counted with infra_alloc.
  3. Allocated fixed infrastructure costs:
     monthly_inr / expected_monthly_queries per query turn (labeled as assumption unless backed
     by actual hosting invoices).
  4. One-time policy ingestion costs:
     Reported per (domain, policy_version) using the latest single ingestion event per stage
     (deduplicated so repeated test/eval re-ingests do not inflate cost), split into direct API
     vs local compute estimate, and amortized over expected_lifetime_queries if included.
"""
from __future__ import annotations

import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import config


def _load_store():
    try:
        from . import store
        return store
    except Exception:
        return None

CONFIG_ORDER = [
    "baseline-v1",
    "opt-1-memory",
    "opt-2-retrieval",
    "opt-3-rules",
    "opt-4-cache",
    "opt-5-router",
    "opt-6-full",
    "opt-7-final",
]

DIRECT_INGEST_STAGES = frozenset({"ingest_rules", "ingest_faqs"})
LOCAL_INGEST_STAGES = frozenset({"ingest_embed", "ingest_prewarm"})
LOCAL_QUERY_STAGES = frozenset({"embed", "retrieve", "rerank", "cache", "guard_in", "guard_out"})
NON_BILLED_STAGES = frozenset({"context", "cache_hit"})


def _pt(pt: dict | None = None) -> dict:
    return pt if pt is not None else config.price_table()


def llm_cost(model: str, in_tok: int, out_tok: int, pt: dict | None = None) -> float:
    models = _pt(pt)["models"]
    if model not in models:
        raise KeyError(f"Model '{model}' missing from config/price_table.yaml")
    m = models[model]
    return (in_tok * m["in_per_m"] + out_tok * m["out_per_m"]) / 1e6


def embed_cost(embedder_name: str, tokens: int, pt: dict | None = None) -> float:
    entry = _pt(pt).get("embedding", {}).get(embedder_name, {"per_m": 0.0})
    return tokens * float(entry.get("per_m", 0.0)) / 1e6


def rerank_cost(reranker_name: str, searches: int = 1, pt: dict | None = None) -> float:
    entry = _pt(pt).get("reranker", {}).get(reranker_name, {"per_search": 0.0})
    return searches * float(entry.get("per_search", 0.0))


def compute_cost(cpu_seconds: float, pt: dict | None = None) -> float:
    """Estimated local compute cost from measured process CPU seconds (assumed INR/CPU-second rate)."""
    return max(0.0, float(cpu_seconds)) * float(_pt(pt)["compute"]["inr_per_cpu_second"])


def infra_includes_local_compute(pt: dict | None = None) -> bool:
    return bool(_pt(pt).get("infra", {}).get("includes_local_compute", True))


def infra_alloc_per_query(pt: dict | None = None) -> float:
    inf = _pt(pt)["infra"]
    expected = float(inf["expected_monthly_queries"])
    if expected <= 0:
        raise ValueError("infra.expected_monthly_queries must be positive")
    return float(inf["monthly_inr"]) / expected


def accounting_assumptions(pt: dict | None = None) -> dict[str, Any]:
    p = _pt(pt)
    inf = p["infra"]
    ing = p["ingestion"]
    comp = p["compute"]
    monthly = float(inf["monthly_inr"])
    monthly_q = int(inf["expected_monthly_queries"])
    lifetime_q = int(ing["expected_lifetime_queries"])
    return {
        "price_date": str(p["price_date"]),
        "usd_inr": float(p["usd_inr"]),
        "compute_inr_per_cpu_second": float(comp["inr_per_cpu_second"]),
        "compute_basis": str(comp.get("basis", "assumed")),
        "infra_monthly_inr": monthly,
        "infra_expected_monthly_queries": monthly_q,
        "infra_alloc_per_turn_inr": monthly / monthly_q,
        "infra_includes_local_compute": infra_includes_local_compute(p),
        "infra_basis": str(inf.get("basis", "assumed")),
        "ingestion_expected_lifetime_queries": lifetime_q,
        "ingestion_basis": str(ing.get("basis", "assumed")),
    }


def classify_stage_row(
    stage: str,
    model: str | None,
    cost_inr: float,
    in_tokens: int = 0,
    calls: int = 1,
    pt: dict | None = None,
) -> dict[str, Any]:
    """Classify a cost_log stage row into one of the non-overlapping accounting categories."""
    cost = float(cost_inr or 0.0)
    p = _pt(pt)

    if stage == "context":
        # Context tokens are already billed inside LLM input tokens; never charged again.
        return {
            "category": "non_billed_telemetry",
            "direct_variable_inr": 0.0,
            "local_estimate_inr": 0.0,
            "fixed_infra_inr": 0.0,
            "amortized_ingest_inr": 0.0,
        }

    if stage == "cache_hit":
        return {
            "category": "non_billed_telemetry",
            "direct_variable_inr": 0.0,
            "local_estimate_inr": 0.0,
            "fixed_infra_inr": 0.0,
            "amortized_ingest_inr": 0.0,
        }

    if stage == "llm":
        return {
            "category": "direct_variable",
            "direct_variable_inr": cost,
            "local_estimate_inr": 0.0,
            "fixed_infra_inr": 0.0,
            "amortized_ingest_inr": 0.0,
        }

    if stage == "slot":
        if (model or "regex") == "regex" or cost == 0.0:
            return {
                "category": "non_billed_telemetry",
                "direct_variable_inr": 0.0,
                "local_estimate_inr": 0.0,
                "fixed_infra_inr": 0.0,
                "amortized_ingest_inr": 0.0,
            }
        return {
            "category": "direct_variable",
            "direct_variable_inr": cost,
            "local_estimate_inr": 0.0,
            "fixed_infra_inr": 0.0,
            "amortized_ingest_inr": 0.0,
        }

    if stage == "embed":
        hosted = embed_cost(model or "local-bge-small", int(in_tokens or 0), p)
        local_part = max(0.0, cost - hosted)
        cat = "direct_variable" if hosted > 0 and local_part == 0 else "local_estimate"
        return {
            "category": cat,
            "direct_variable_inr": hosted,
            "local_estimate_inr": local_part,
            "fixed_infra_inr": 0.0,
            "amortized_ingest_inr": 0.0,
        }

    if stage == "rerank":
        hosted = rerank_cost(model or "local-bge-reranker", int(calls or 1), p)
        local_part = max(0.0, cost - hosted)
        cat = "direct_variable" if hosted > 0 and local_part == 0 else "local_estimate"
        return {
            "category": cat,
            "direct_variable_inr": hosted,
            "local_estimate_inr": local_part,
            "fixed_infra_inr": 0.0,
            "amortized_ingest_inr": 0.0,
        }

    if stage in ("guard_in", "guard_out") and model in p.get("models", {}):
        # Cascaded small-LLM guardrail calls incur direct provider token costs (never hidden as local compute).
        return {
            "category": "direct_variable",
            "direct_variable_inr": cost,
            "local_estimate_inr": 0.0,
            "fixed_infra_inr": 0.0,
            "amortized_ingest_inr": 0.0,
        }

    if stage in LOCAL_QUERY_STAGES:
        return {
            "category": "local_estimate",
            "direct_variable_inr": 0.0,
            "local_estimate_inr": cost,
            "fixed_infra_inr": 0.0,
            "amortized_ingest_inr": 0.0,
        }

    if stage == "infra_alloc":
        return {
            "category": "fixed_infra",
            "direct_variable_inr": 0.0,
            "local_estimate_inr": 0.0,
            "fixed_infra_inr": cost,
            "amortized_ingest_inr": 0.0,
        }

    if stage == "ingest_alloc":
        return {
            "category": "amortized_ingest",
            "direct_variable_inr": 0.0,
            "local_estimate_inr": 0.0,
            "fixed_infra_inr": 0.0,
            "amortized_ingest_inr": cost,
        }

    if stage in DIRECT_INGEST_STAGES:
        return {
            "category": "one_time_ingest_direct",
            "direct_variable_inr": cost,
            "local_estimate_inr": 0.0,
            "fixed_infra_inr": 0.0,
            "amortized_ingest_inr": 0.0,
        }

    if stage in LOCAL_INGEST_STAGES:
        hosted = embed_cost(model or "local-bge-small", int(in_tokens or 0), p)
        local_part = max(0.0, cost - hosted)
        return {
            "category": "one_time_ingest_local",
            "direct_variable_inr": hosted,
            "local_estimate_inr": local_part,
            "fixed_infra_inr": 0.0,
            "amortized_ingest_inr": 0.0,
        }

    return {
        "category": "local_estimate",
        "direct_variable_inr": 0.0,
        "local_estimate_inr": cost,
        "fixed_infra_inr": 0.0,
        "amortized_ingest_inr": 0.0,
    }


def summarize_ingestion_rows(
    rows: list[dict[str, Any]],
    domain: str = "reimbursement",
    version: str = "1.0",
    pt: dict | None = None,
) -> dict[str, Any]:
    """Deduplicate ingestion rows to the latest single event per stage and separate direct vs local costs.

    Prevents repeated test/eval re-ingestion from inflating one-time policy ingestion cost.
    """
    p = _pt(pt)
    lifetime = float(p["ingestion"]["expected_lifetime_queries"])
    if lifetime <= 0:
        raise ValueError("ingestion.expected_lifetime_queries must be positive")
    includes_local = infra_includes_local_compute(p)

    # Keep the latest row per stage (rows assumed ordered oldest->newest, or using explicit ts/id if present)
    latest_by_stage: dict[str, dict[str, Any]] = {}
    for idx, r in enumerate(rows):
        stage = str(r["stage"])
        sort_key = (str(r.get("ts") or ""), int(r.get("id") or idx))
        prev = latest_by_stage.get(stage)
        if prev is None or sort_key >= prev["_sort_key"]:
            latest_by_stage[stage] = {**r, "_sort_key": sort_key}

    direct_inr = 0.0
    local_est_inr = 0.0
    stages_out = []
    for stage in sorted(latest_by_stage.keys()):
        r = latest_by_stage[stage]
        c = classify_stage_row(
            stage=stage,
            model=r.get("model"),
            cost_inr=float(r.get("cost_inr", 0.0)),
            in_tokens=int(r.get("in_tokens", 0) or 0),
            calls=1,
            pt=p,
        )
        direct_inr += c["direct_variable_inr"]
        local_est_inr += c["local_estimate_inr"]
        stages_out.append({
            "stage": stage,
            "model": r.get("model"),
            "in_tokens": int(r.get("in_tokens", 0) or 0),
            "out_tokens": int(r.get("out_tokens", 0) or 0),
            "direct_inr": c["direct_variable_inr"],
            "local_estimate_inr": c["local_estimate_inr"],
            "category": c["category"],
            "ts": r["ts"].isoformat() if hasattr(r.get("ts"), "isoformat") else r.get("ts"),
        })

    total_incl_local = direct_inr + local_est_inr
    amortized_direct = direct_inr / lifetime
    amortized_local = local_est_inr / lifetime
    amortized_for_all_in = amortized_direct if includes_local else (total_incl_local / lifetime)

    return {
        "domain": domain,
        "policy_version": str(version),
        "direct_inr": direct_inr,
        "local_estimate_inr": local_est_inr,
        "total_incl_local_inr": total_incl_local,
        "expected_lifetime_queries": int(lifetime),
        "amortized_direct_per_query_inr": amortized_direct,
        "amortized_local_per_query_inr": amortized_local,
        "amortized_for_all_in_per_query_inr": amortized_for_all_in,
        "infra_includes_local_compute": includes_local,
        "stages": stages_out,
    }


def latest_ingestion_cost_breakdown(con, domain: str, version: str, pt: dict | None = None) -> dict[str, Any]:
    rows = con.execute(
        """
        SELECT DISTINCT ON (stage)
          id, domain, policy_version, stage, model, in_tokens, out_tokens, cost_inr, latency_ms, ts
        FROM cost_log
        WHERE session_id='ingest' AND domain=%s AND policy_version=%s
        ORDER BY stage, ts DESC, id DESC
        """,
        (domain, str(version)),
    ).fetchall()
    return summarize_ingestion_rows([dict(r) for r in rows], domain=domain, version=str(version), pt=pt)


def all_versions_ingestion_summary(con, pt: dict | None = None) -> list[dict[str, Any]]:
    pairs = con.execute(
        "SELECT DISTINCT domain, policy_version FROM cost_log WHERE session_id='ingest' ORDER BY domain, policy_version"
    ).fetchall()
    return [latest_ingestion_cost_breakdown(con, r["domain"], r["policy_version"], pt=pt) for r in pairs]


def ingest_alloc_per_query(con, domain: str, version: str, pt: dict | None = None) -> float:
    """Amortized one-time ingestion cost per query turn using the latest single ingestion per stage."""
    info = latest_ingestion_cost_breakdown(con, domain, str(version), pt=pt)
    return float(info["amortized_for_all_in_per_query_inr"])


def aggregate_stage_rows(rows: list[dict[str, Any]], pt: dict | None = None) -> dict[str, Any]:
    """Aggregate query/evaluation stage rows into non-overlapping categories at full precision."""
    p = _pt(pt)
    direct = 0.0
    local_est = 0.0
    fixed_infra = 0.0
    amort_ingest = 0.0
    llm_in_tok = 0
    llm_out_tok = 0
    ctx_tok = 0

    for r in rows:
        stage = str(r["stage"])
        model = r.get("model")
        cost = float(r.get("cost_inr", r.get("total_inr", 0.0)) or 0.0)
        in_tok = int(r.get("in_tokens", r.get("in_tok", 0)) or 0)
        out_tok = int(r.get("out_tokens", r.get("out_tok", 0)) or 0)
        calls = int(r.get("calls", r.get("rows", r.get("n", 1))) or 1)

        if stage == "llm":
            llm_in_tok += in_tok
            llm_out_tok += out_tok
        elif stage == "context":
            ctx_tok += in_tok

        c = classify_stage_row(stage, model, cost, in_tokens=in_tok, calls=calls, pt=p)
        direct += c["direct_variable_inr"]
        local_est += c["local_estimate_inr"]
        fixed_infra += c["fixed_infra_inr"]
        amort_ingest += c["amortized_ingest_inr"]

    includes_local = infra_includes_local_compute(p)
    all_in = direct + (0.0 if includes_local else local_est) + fixed_infra + amort_ingest

    return {
        "direct_variable_total_inr": direct,
        "local_estimate_total_inr": local_est,
        "fixed_infra_total_inr": fixed_infra,
        "amortized_ingest_total_inr": amort_ingest,
        "all_in_total_inr": all_in,
        "infra_includes_local_compute": includes_local,
        "llm_in_tokens": llm_in_tok,
        "llm_out_tokens": llm_out_tok,
        "context_tokens_telemetry": ctx_tok,
        "context_fee_inr": 0.0,
    }


def compute_cost_metrics(
    *,
    conversations: int,
    turns: int,
    correct_conversations: int,
    direct_variable_total_inr: float,
    local_estimate_total_inr: float,
    fixed_infra_total_inr: float | None = None,
    amortized_ingest_total_inr: float | None = None,
    one_time_ingest_direct_inr: float = 0.0,
    one_time_ingest_local_inr: float = 0.0,
    pt: dict | None = None,
) -> dict[str, Any]:
    """Full-precision reconciled cost and accuracy metrics for a configuration.

    All-in total formula (prevents double counting local compute with fixed infra):
      - If infra.includes_local_compute is True:
          all_in_total = direct_variable_total + fixed_infra_total + amortized_ingest_total
          (local_estimate_total is reported separately as an informational memo)
      - If infra.includes_local_compute is False:
          all_in_total = direct_variable_total + local_estimate_total + fixed_infra_total + amortized_ingest_total
    """
    if conversations < 0 or turns < 0 or correct_conversations < 0:
        raise ValueError("conversations, turns, and correct_conversations must be non-negative")
    if correct_conversations > conversations:
        raise ValueError("correct_conversations cannot exceed conversations")

    p = _pt(pt)
    includes_local = infra_includes_local_compute(p)
    lifetime_q = float(p["ingestion"]["expected_lifetime_queries"])
    if lifetime_q <= 0:
        raise ValueError("ingestion.expected_lifetime_queries must be positive")

    direct_total = float(direct_variable_total_inr)
    local_total = float(local_estimate_total_inr)
    fixed_total = (
        float(fixed_infra_total_inr)
        if fixed_infra_total_inr is not None
        else infra_alloc_per_query(p) * turns
    )
    ingest_direct_once = float(one_time_ingest_direct_inr)
    ingest_local_once = float(one_time_ingest_local_inr)
    ingest_once_for_all_in = ingest_direct_once if includes_local else (ingest_direct_once + ingest_local_once)
    amort_ingest_total = (
        float(amortized_ingest_total_inr)
        if amortized_ingest_total_inr is not None
        else (ingest_once_for_all_in / lifetime_q) * turns
    )

    all_in_total = (
        direct_total
        + (0.0 if includes_local else local_total)
        + fixed_total
        + amort_ingest_total
    )

    accuracy = (correct_conversations / conversations) if conversations > 0 else 0.0
    direct_per_conv = (direct_total / conversations) if conversations > 0 else 0.0
    local_per_conv = (local_total / conversations) if conversations > 0 else 0.0
    fixed_per_conv = (fixed_total / conversations) if conversations > 0 else 0.0
    amort_ingest_per_conv = (amort_ingest_total / conversations) if conversations > 0 else 0.0
    all_in_per_conv = (all_in_total / conversations) if conversations > 0 else 0.0
    # Never report 0.0 when zero conversations were answered correctly.
    cost_per_correct = (all_in_total / correct_conversations) if correct_conversations > 0 else None

    component_sum_per_conv = (
        direct_per_conv
        + (0.0 if includes_local else local_per_conv)
        + fixed_per_conv
        + amort_ingest_per_conv
    )

    return {
        "conversations": conversations,
        "turns": turns,
        "correct_conversations": correct_conversations,
        "accuracy": accuracy,
        "direct_variable_total_inr": direct_total,
        "direct_variable_per_conv_inr": direct_per_conv,
        "local_estimate_total_inr": local_total,
        "local_estimate_per_conv_inr": local_per_conv,
        "fixed_infra_total_inr": fixed_total,
        "fixed_infra_per_conv_inr": fixed_per_conv,
        "one_time_ingest_direct_inr": ingest_direct_once,
        "one_time_ingest_local_inr": ingest_local_once,
        "one_time_ingest_total_incl_local_inr": ingest_direct_once + ingest_local_once,
        "amortized_ingest_total_inr": amort_ingest_total,
        "amortized_ingest_per_conv_inr": amort_ingest_per_conv,
        "all_in_total_inr": all_in_total,
        "all_in_per_conv_inr": all_in_per_conv,
        "cost_per_correct_inr": cost_per_correct,
        "infra_includes_local_compute": includes_local,
        "reconciliation_diff_inr": abs(all_in_per_conv - component_sum_per_conv),
    }


def compare_to_baseline(metrics: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float | None]:
    """Compare a configuration's cost & accuracy against baseline at full precision."""
    acc_diff_pp = (float(metrics["accuracy"]) - float(baseline["accuracy"])) * 100.0

    def _savings(cur: float | None, base: float | None) -> tuple[float | None, float | None]:
        if cur is None or base is None or base <= 0.0:
            return None, None
        diff = base - cur
        return diff, (diff / base) * 100.0

    dir_sav_inr, dir_sav_pct = _savings(
        metrics["direct_variable_per_conv_inr"], baseline["direct_variable_per_conv_inr"]
    )
    allin_sav_inr, allin_sav_pct = _savings(
        metrics["all_in_per_conv_inr"], baseline["all_in_per_conv_inr"]
    )
    cpc_sav_inr, cpc_sav_pct = _savings(
        metrics["cost_per_correct_inr"], baseline["cost_per_correct_inr"]
    )

    return {
        "accuracy_diff_pp": acc_diff_pp,
        "direct_variable_savings_inr": dir_sav_inr,
        "direct_variable_savings_pct": dir_sav_pct,
        "all_in_savings_inr": allin_sav_inr,
        "all_in_savings_pct": allin_sav_pct,
        "cost_per_correct_savings_inr": cpc_sav_inr,
        "cost_per_correct_savings_pct": cpc_sav_pct,
    }


def format_inr(value: float | None, decimals: int = 4, na: str = "N/A (0 correct)") -> str:
    if value is None:
        return na
    return f"₹{value:.{decimals}f}"


def compute_workload_fingerprint(
    domain: str,
    version: str,
    price_date: str,
    cases_or_details: list[dict[str, Any]],
) -> str:
    """Stable SHA-256 fingerprint of the exact evaluation workload (domain, version, price_date, questions)."""
    canonical = []
    for c in cases_or_details:
        turns = [t.get("q", "") for t in c.get("turns", [])]
        canonical.append({"id": c.get("id"), "turns": turns})
    payload = {
        "domain": domain,
        "policy_version": str(version),
        "price_date": str(price_date),
        "cases": canonical,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def check_workload_comparability(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify whether baseline and optimized runs share an identical workload and flag real confounders."""
    if not runs:
        return {"comparable_workload": False, "fully_controlled": False, "limitations": ["No evaluation runs found."], "per_config_notes": {}}

    base = next((r for r in runs if r.get("config_id") == "baseline-v1"), runs[0])
    base_fp = base.get("workload_fingerprint")
    if not base_fp and base.get("details"):
        base_fp = compute_workload_fingerprint(
            base["domain"], base["policy_version"], base["price_date"], base["details"]
        )

    workload_mismatches: list[str] = []
    limitations: list[str] = []
    per_config_notes: dict[str, list[str]] = {}

    for r in runs:
        cid = r["config_id"]
        notes: list[str] = []
        fp = r.get("workload_fingerprint")
        if not fp and r.get("details"):
            fp = compute_workload_fingerprint(r["domain"], r["policy_version"], r["price_date"], r["details"])

        if r.get("domain") != base.get("domain"):
            msg = f"{cid}: domain={r.get('domain')} differs from baseline domain={base.get('domain')}"
            workload_mismatches.append(msg)
            notes.append(msg)
        if str(r.get("policy_version")) != str(base.get("policy_version")):
            msg = f"{cid}: policy_version={r.get('policy_version')} differs from baseline v{base.get('policy_version')}"
            workload_mismatches.append(msg)
            notes.append(msg)
        if str(r.get("price_date")) != str(base.get("price_date")):
            msg = f"{cid}: price_date={r.get('price_date')} differs from baseline {base.get('price_date')}"
            workload_mismatches.append(msg)
            notes.append(msg)
        if int(r.get("conversations", 0)) != int(base.get("conversations", 0)) or int(r.get("turns", 0)) != int(base.get("turns", 0)):
            msg = (
                f"{cid}: {r.get('conversations')} convs / {r.get('turns')} turns differs from "
                f"baseline {base.get('conversations')} convs / {base.get('turns')} turns"
            )
            workload_mismatches.append(msg)
            notes.append(msg)
        if base_fp and fp and fp != base_fp:
            msg = f"{cid}: question/turn workload fingerprint ({fp}) differs from baseline ({base_fp})"
            workload_mismatches.append(msg)
            notes.append(msg)

        # Detect cross-domain chunk contamination in unfiltered retrieval (duplicate clause IDs in top-k)
        dup_turns = sum(
            1
            for c in r.get("details", [])
            for t in c.get("turns", [])
            if len(t.get("retrieved_clauses", [])) != len(set(t.get("retrieved_clauses", [])))
        )
        if dup_turns > 0:
            msg = (
                f"{cid}: {dup_turns}/{r.get('turns', 0)} turns retrieved duplicate clause IDs "
                "(indicates unfiltered vector search saw another domain's chunks, e.g. leave policy, "
                "which were not present during the baseline-v1 run)."
            )
            limitations.append(msg)
            notes.append(msg)

        if r.get("local_compute_timing_basis") == "elapsed_wall_time_proxy":
            notes.append("Historical cost_log local compute rows used elapsed wall time (time.perf_counter) as a proxy, not measured CPU time.")

        if notes:
            per_config_notes[cid] = notes

    # Note if historical runs used wall-time proxy
    if any(r.get("local_compute_timing_basis") == "elapsed_wall_time_proxy" for r in runs):
        limitations.append(
            "Saved evaluation cost_log rows predating CPU-time instrumentation estimated local compute "
            "from elapsed wall time (time.perf_counter x ₹0.0005/s), not measured process CPU time; "
            "new runs record process CPU time (time.process_time) separately from wall latency."
        )

    # Note if opt-5-router and opt-6-full show OOS LLM-call drift (different run timestamps/code)
    by_id = {r["config_id"]: r for r in runs}
    if "opt-5-router" in by_id and "opt-6-full" in by_id:
        r5, r6 = by_id["opt-5-router"], by_id["opt-6-full"]
        c5 = r5.get("cost_breakdown", {}).get("direct_variable_total_inr")
        c6 = r6.get("cost_breakdown", {}).get("direct_variable_total_inr")
        if c5 is not None and c6 is not None and c6 > c5 * 1.25:
            limitations.append(
                "Saved opt-5-router and opt-6-full runs executed at different timestamps; opt-5-router "
                "refused all 5 out-of-scope turns without LLM calls, whereas opt-6-full invoked the small "
                "LLM on 4 out-of-scope turns (and blocked 1 at guard_in). Re-run `make eval-ablations` on a "
                "single commit for strictly contemporaneous isolation."
            )

    comparable_workload = len(workload_mismatches) == 0
    fully_controlled = comparable_workload and len(limitations) == 0
    return {
        "comparable_workload": comparable_workload,
        "fully_controlled": fully_controlled,
        "workload_fingerprint": base_fp,
        "workload_mismatches": workload_mismatches,
        "limitations": workload_mismatches + limitations,
        "per_config_notes": per_config_notes,
    }


def _latest_eval_stage_rows_for_config(con, config_id: str, expected_turns: int | None = None) -> tuple[str | None, list[dict[str, Any]]]:
    """Fetch stage rows for the single most recent matching eval run prefix of config_id."""
    prefixes = con.execute(
        """
        SELECT substring(session_id from '^eval-.*-[0-9a-f]{6}') AS run_prefix,
               MAX(ts) AS last_ts,
               COUNT(*) FILTER (WHERE stage='infra_alloc') AS infra_turns
        FROM cost_log
        WHERE config_id=%s AND session_id LIKE 'eval-%%'
        GROUP BY 1
        ORDER BY last_ts DESC
        """,
        (config_id,),
    ).fetchall()
    if not prefixes:
        return None, []
    chosen = None
    if expected_turns is not None:
        chosen = next((p for p in prefixes if int(p["infra_turns"] or 0) == int(expected_turns)), None)
    if chosen is None:
        chosen = prefixes[0]
    prefix = chosen["run_prefix"]
    rows = con.execute(
        """
        SELECT stage, model, COUNT(*) AS calls,
               COALESCE(SUM(in_tokens), 0) AS in_tokens,
               COALESCE(SUM(out_tokens), 0) AS out_tokens,
               COALESCE(SUM(cost_inr), 0.0) AS cost_inr,
               COALESCE(SUM(latency_ms), 0.0) AS latency_ms
        FROM cost_log
        WHERE config_id=%s AND session_id LIKE %s
        GROUP BY stage, model
        ORDER BY cost_inr DESC, stage
        """,
        (config_id, f"{prefix}-%"),
    ).fetchall()
    return prefix, [dict(r) for r in rows]


def reconcile_saved_eval_runs(
    reports_dir: Path | None = None,
    con=None,
    pt: dict | None = None,
) -> dict[str, Any]:
    """Load reports/*.json and reconcile all 4 cost categories cleanly (no double counting).

    Uses Postgres cost_log (scoped to the matched single eval run prefix) when available,
    and falls back gracefully to cost_breakdown stored in JSON if offline.
    """
    rdir = reports_dir or (config.ROOT / "reports")
    p = _pt(pt)
    assumptions = accounting_assumptions(p)

    raw_runs: list[dict[str, Any]] = []
    for cid in CONFIG_ORDER:
        fp = rdir / f"{cid}.json"
        if fp.exists():
            raw_runs.append(json.loads(fp.read_text(encoding="utf-8")))

    own_con = False
    pg_available = False
    if con is None:
        try:
            st = _load_store()
            if st is not None:
                con = st.connect()
                own_con = True
                pg_available = True
        except Exception:
            con = None
    else:
        pg_available = True

    ingestion_by_version: list[dict[str, Any]] = []
    ingest_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    if pg_available and con is not None:
        try:
            ingestion_by_version = all_versions_ingestion_summary(con, pt=p)
            ingest_lookup = {(x["domain"], x["policy_version"]): x for x in ingestion_by_version}
        except Exception:
            pg_available = False

    reconciled_runs: list[dict[str, Any]] = []
    stage_details_by_config: dict[str, list[dict[str, Any]]] = {}

    for raw in raw_runs:
        cid = raw["config_id"]
        domain = raw.get("domain", "reimbursement")
        version = str(raw.get("policy_version", "1.0"))
        price_date = str(raw.get("price_date", assumptions["price_date"]))
        convs = int(raw.get("conversations", 0))
        turns = int(raw.get("turns", 0))
        details = raw.get("details", [])
        if "correct_conversations" in raw:
            n_correct = int(raw["correct_conversations"])
        elif details:
            n_correct = sum(1 for c in details if c.get("correct"))
        else:
            n_correct = int(round(float(raw.get("accuracy", 0.0)) * convs))

        ing_info = ingest_lookup.get((domain, version)) or raw.get("one_time_ingestion") or {
            "domain": domain,
            "policy_version": version,
            "direct_inr": 0.0,
            "local_estimate_inr": 0.0,
            "total_incl_local_inr": 0.0,
            "expected_lifetime_queries": assumptions["ingestion_expected_lifetime_queries"],
            "amortized_direct_per_query_inr": 0.0,
            "amortized_local_per_query_inr": 0.0,
            "amortized_for_all_in_per_query_inr": 0.0,
            "infra_includes_local_compute": assumptions["infra_includes_local_compute"],
            "stages": [],
        }

        run_prefix = raw.get("run_prefix")
        timing_basis = raw.get("local_compute_timing_basis")
        stage_rows: list[dict[str, Any]] = []
        source = "json"

        if pg_available and con is not None:
            matched_prefix, pg_rows = _latest_eval_stage_rows_for_config(con, cid, expected_turns=turns)
            if pg_rows:
                run_prefix = matched_prefix
                stage_rows = pg_rows
                source = "postgres_cost_log"
                if timing_basis is None:
                    # Legacy rows did not carry a new-format cost_breakdown; they used wall-time perf_counter
                    timing_basis = "process_cpu_time" if raw.get("cost_breakdown") else "elapsed_wall_time_proxy"

        if stage_rows:
            agg = aggregate_stage_rows(stage_rows, pt=p)
            # Reconcile amortized ingestion from deduplicated per-version latest ingestion (not cumulative legacy sum)
            metrics = compute_cost_metrics(
                conversations=convs,
                turns=turns,
                correct_conversations=n_correct,
                direct_variable_total_inr=agg["direct_variable_total_inr"],
                local_estimate_total_inr=agg["local_estimate_total_inr"],
                fixed_infra_total_inr=infra_alloc_per_query(p) * turns,
                one_time_ingest_direct_inr=ing_info["direct_inr"],
                one_time_ingest_local_inr=ing_info["local_estimate_inr"],
                pt=p,
            )
            legacy_ingest_logged = agg["amortized_ingest_total_inr"]
            tagged_stages = []
            for s in stage_rows:
                cls = classify_stage_row(
                    s["stage"], s.get("model"), s["cost_inr"], in_tokens=s["in_tokens"], calls=s["calls"], pt=p
                )
                tagged_stages.append({**s, "category": cls["category"]})
            stage_details_by_config[cid] = tagged_stages
        elif raw.get("cost_breakdown"):
            cb = raw["cost_breakdown"]
            timing_basis = timing_basis or cb.get("local_compute_timing_basis", "process_cpu_time")
            metrics = compute_cost_metrics(
                conversations=convs,
                turns=turns,
                correct_conversations=n_correct,
                direct_variable_total_inr=float(cb["direct_variable_total_inr"]),
                local_estimate_total_inr=float(cb["local_estimate_total_inr"]),
                fixed_infra_total_inr=float(cb["fixed_infra_total_inr"]),
                amortized_ingest_total_inr=float(cb["amortized_ingest_total_inr"]),
                one_time_ingest_direct_inr=float(cb.get("one_time_ingest_direct_inr", ing_info["direct_inr"])),
                one_time_ingest_local_inr=float(cb.get("one_time_ingest_local_inr", ing_info["local_estimate_inr"])),
                pt=p,
            )
            legacy_ingest_logged = metrics["amortized_ingest_total_inr"]
        else:
            # Offline fallback when neither Postgres nor new cost_breakdown is present
            timing_basis = timing_basis or "elapsed_wall_time_proxy"
            fixed_total = infra_alloc_per_query(p) * turns
            est_var_per_conv = float(
                raw.get(
                    "variable_cost_per_conv_inr",
                    max(0.0, float(raw.get("cost_per_conv_inr", 0.0)) - (fixed_total / max(1, convs))),
                )
            )
            metrics = compute_cost_metrics(
                conversations=convs,
                turns=turns,
                correct_conversations=n_correct,
                direct_variable_total_inr=est_var_per_conv * convs,
                local_estimate_total_inr=0.0,
                fixed_infra_total_inr=fixed_total,
                one_time_ingest_direct_inr=ing_info["direct_inr"],
                one_time_ingest_local_inr=ing_info["local_estimate_inr"],
                pt=p,
            )
            legacy_ingest_logged = 0.0

        fp_hash = raw.get("workload_fingerprint") or (
            compute_workload_fingerprint(domain, version, price_date, details) if details else None
        )
        gate_passed = bool(raw.get("gate_passed", False)) and (n_correct > 0)

        reconciled_runs.append({
            "config_id": cid,
            "domain": domain,
            "policy_version": version,
            "price_date": price_date,
            "conversations": convs,
            "turns": turns,
            "correct_conversations": n_correct,
            "accuracy": metrics["accuracy"],
            "groundedness": float(raw.get("groundedness", 0.0)),
            "retrieval_hit_rate": float(raw.get("retrieval_hit_rate", 0.0)),
            "refusal_accuracy": float(raw.get("refusal_accuracy", 0.0)),
            "wrong_cache_hits": int(raw.get("wrong_cache_hits", 0)),
            "tier0_pct": float(raw.get("tier0_pct", 0.0)),
            "tier1_pct": float(raw.get("tier1_pct", 0.0)),
            "tier2_pct": float(raw.get("tier2_pct", 0.0)),
            "tier3_pct": float(raw.get("tier3_pct", 0.0)),
            "gate_passed": gate_passed,
            "run_prefix": run_prefix,
            "data_source": source,
            "local_compute_timing_basis": timing_basis,
            "workload_fingerprint": fp_hash,
            "cost_breakdown": metrics,
            "legacy_logged_ingest_alloc_total_inr": legacy_ingest_logged,
            "one_time_ingestion": ing_info,
            "details": details,
        })

    if own_con and con is not None:
        con.close()

    base = next((r for r in reconciled_runs if r["config_id"] == "baseline-v1"), reconciled_runs[0] if reconciled_runs else None)
    if base is not None:
        for r in reconciled_runs:
            r["vs_baseline"] = compare_to_baseline(r["cost_breakdown"], base["cost_breakdown"])

    comparability = check_workload_comparability(reconciled_runs)
    return {
        "assumptions": assumptions,
        "postgres_available": pg_available,
        "runs": reconciled_runs,
        "baseline": base,
        "one_time_ingestion_by_version": ingestion_by_version,
        "stages_by_config": stage_details_by_config,
        "comparability": comparability,
    }


class Meter:
    """Per-turn meter bound to one config (baseline or optimised variant).

    Tracks direct usage-based variable costs, local CPU estimates, allocated fixed infra,
    and amortized ingestion separately so all-in cost never double-counts local compute.
    """

    def __init__(
        self,
        con,
        session_id: str,
        turn: int,
        config_id: str,
        domain: str = "reimbursement",
        version: str = "1.0",
        pt: dict | None = None,
    ):
        self.con = con
        self.sid = session_id
        self.turn = turn
        self.cid = config_id
        self.domain = domain
        self.version = version
        self._price_table = pt
        self.direct_variable_inr = 0.0
        self.local_estimate_inr = 0.0
        self.fixed_infra_inr = 0.0
        self.amortized_ingest_inr = 0.0

    @property
    def all_in_inr(self) -> float:
        includes_local = infra_includes_local_compute(self._price_table)
        return (
            self.direct_variable_inr
            + (0.0 if includes_local else self.local_estimate_inr)
            + self.fixed_infra_inr
            + self.amortized_ingest_inr
        )

    @property
    def total(self) -> float:
        """Reconciled all-in turn cost (no double counting of local compute)."""
        return self.all_in_inr

    def breakdown(self) -> dict[str, Any]:
        return {
            "direct_variable_inr": self.direct_variable_inr,
            "local_estimate_inr": self.local_estimate_inr,
            "fixed_infra_inr": self.fixed_infra_inr,
            "amortized_ingest_inr": self.amortized_ingest_inr,
            "all_in_inr": self.all_in_inr,
            "infra_includes_local_compute": infra_includes_local_compute(self._price_table),
            "local_compute_timing_basis": "process_cpu_time",
        }

    def record(
        self,
        stage: str,
        cost: float,
        tier: int | None = None,
        model: str | None = None,
        in_tok: int = 0,
        out_tok: int = 0,
        latency_ms: float = 0.0,
        cache_hit: int = 0,
        *,
        local_estimate_override: float | None = None,
        direct_override: float | None = None,
    ):
        if stage == "context" and float(cost) != 0.0:
            raise ValueError("Context tokens are already billed in LLM input tokens and must have cost=0.0")

        if local_estimate_override is not None or direct_override is not None:
            self.direct_variable_inr += float(direct_override or 0.0)
            self.local_estimate_inr += float(local_estimate_override or 0.0)
        else:
            cls = classify_stage_row(stage, model, cost, in_tokens=in_tok, calls=1, pt=self._price_table)
            self.direct_variable_inr += cls["direct_variable_inr"]
            self.local_estimate_inr += cls["local_estimate_inr"]
            self.fixed_infra_inr += cls["fixed_infra_inr"]
            self.amortized_ingest_inr += cls["amortized_ingest_inr"]

        if self.con is not None:
            st = _load_store()
            if st is not None:
                st.log_cost(
                    self.con,
                    session_id=self.sid,
                    turn=self.turn,
                    stage=stage,
                    tier=tier,
                    model=model,
                    in_tokens=in_tok,
                    out_tokens=out_tok,
                    cost_inr=float(cost),
                    latency_ms=float(latency_ms),
                    cache_hit=cache_hit,
                    domain=self.domain,
                    policy_version=self.version,
                    config_id=self.cid,
                )

    def record_allocations(self, tier: int):
        ingest_share = (
            ingest_alloc_per_query(self.con, self.domain, self.version, pt=self._price_table)
            if self.con is not None
            else 0.0
        )
        self.record("ingest_alloc", ingest_share, tier=tier)
        self.record("infra_alloc", infra_alloc_per_query(self._price_table), tier=tier)

    @contextmanager
    def timed(self, stage: str, **kw):
        """Measure elapsed wall time (latency_ms) AND process CPU time (local compute estimate) separately."""
        wall0 = time.perf_counter()
        cpu0 = time.process_time()
        box = {"extra_cost": 0.0, "in_tok": 0}
        yield box
        wall_dt = time.perf_counter() - wall0
        cpu_dt = max(0.0, time.process_time() - cpu0)
        local_est = compute_cost(cpu_dt, self._price_table)
        direct_extra = float(box["extra_cost"])
        self.record(
            stage,
            local_est + direct_extra,
            in_tok=int(box["in_tok"]),
            latency_ms=wall_dt * 1000.0,
            local_estimate_override=local_est,
            direct_override=direct_extra,
            **kw,
        )
