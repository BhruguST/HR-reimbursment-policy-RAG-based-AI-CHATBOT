"""Step 10 (W5): Modeled 10,000-query Zipf-skewed load simulator (Gate 04 scalability projection).

Uses measured per-call direct LLM costs from saved evaluation runs / Postgres cost_log alongside
explicitly labeled modeling assumptions (Zipf alpha=1.25, 200 query templates, fixed monthly
infra allocation, and policy lifetime query count) to output:
  - reports/load_sim_10k.json
  - reports/cost_vs_volume.png (modeled direct variable cost per query over 10,000 queries)
  - reports/breakeven.png (modeled all-in cost per query vs monthly volume 1k -> 100k, no double counting).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config, meter

REPORTS_DIR = config.ROOT / "reports"


def _derive_measured_direct_unit_costs(reconciled: dict) -> dict:
    """Derive per-turn direct LLM unit costs from reconciled eval runs & stage breakdowns."""
    runs_by_id = {r["config_id"]: r for r in reconciled["runs"]}
    stages_by_cfg = reconciled.get("stages_by_config", {})

    # Baseline direct variable LLM cost per turn
    base_direct_per_turn = 0.019990  # fallback if no saved baseline report
    base = runs_by_id.get("baseline-v1")
    if base and base["turns"] > 0:
        base_direct_per_turn = base["cost_breakdown"]["direct_variable_total_inr"] / base["turns"]

    # Tier 2 (small LLM) direct cost per LLM call: derived from opt-7-final / opt-6-full / opt-5-router LLM stage
    t2_direct = 0.005677
    t2_source = "modeled_default"
    for cid in ("opt-7-final", "opt-6-full", "opt-5-router"):
        llm_rows = [s for s in stages_by_cfg.get(cid, []) if s["stage"] == "llm" and s["calls"] > 0]
        if llm_rows:
            tot_cost = sum(float(s["cost_inr"]) for s in llm_rows)
            tot_calls = sum(int(s["calls"]) for s in llm_rows)
            t2_direct = tot_cost / tot_calls
            t2_source = f"measured_{cid}_llm_avg"
            break

    # Tier 3 (large LLM with compressed top-3 context) direct cost per LLM call: derived from opt-2-retrieval
    t3_direct = 0.011957
    t3_source = "modeled_default"
    r2_llm = [s for s in stages_by_cfg.get("opt-2-retrieval", []) if s["stage"] == "llm" and s["calls"] > 0]
    if r2_llm:
        tot_cost = sum(float(s["cost_inr"]) for s in r2_llm)
        tot_calls = sum(int(s["calls"]) for s in r2_llm)
        t3_direct = tot_cost / tot_calls
        t3_source = "measured_opt-2-retrieval_llm_avg"

    # Local compute memo per turn (reported separately, NOT added on top of fixed infra)
    opt_final = runs_by_id.get("opt-7-final") or runs_by_id.get("opt-6-full")
    opt_local_per_turn = (
        opt_final["cost_breakdown"]["local_estimate_total_inr"] / opt_final["turns"]
        if opt_final and opt_final["turns"] > 0
        else 0.000179
    )
    base_local_per_turn = (
        base["cost_breakdown"]["local_estimate_total_inr"] / base["turns"]
        if base and base["turns"] > 0
        else 0.000078
    )

    # One-time direct LLM ingestion cost: prefer measured live PDF upload (e.g., reimbursement v1.1)
    # so break-even honestly reflects LLM rule compilation + FAQ generation when onboarding a new PDF.
    ing_direct = 0.0
    ing_source = "reimbursement_v1.0_seeded (₹0 direct LLM ingestion)"
    for ing in reconciled.get("one_time_ingestion_by_version", []):
        if ing["domain"] == "reimbursement" and float(ing["direct_inr"]) > 0:
            ing_direct = float(ing["direct_inr"])
            ing_source = f"measured_{ing['domain']}_v{ing['policy_version']}_pdf_upload"

    measured_opt_direct_per_conv = (
        opt_final["cost_breakdown"]["direct_variable_per_conv_inr"] if opt_final else None
    )

    return {
        "base_direct_per_turn": base_direct_per_turn,
        "t0_direct": 0.0,   # deterministic rules: ₹0 direct API cost
        "t1_direct": 0.0,   # entity-aware cache hit: ₹0 direct API cost
        "t2_direct": t2_direct,
        "t2_source": t2_source,
        "t3_direct": t3_direct,
        "t3_source": t3_source,
        "base_local_memo_per_turn": base_local_per_turn,
        "opt_local_memo_per_turn": opt_local_per_turn,
        "ingest_one_time_direct_inr": ing_direct,
        "ingest_source": ing_source,
        "measured_opt_direct_per_conv": measured_opt_direct_per_conv,
    }


def run_load_simulation(n_queries: int = 10000, seed: int = 42, reports_dir: Path | None = None, con=None) -> dict:
    """Modeled Zipf(1.25) 10,000-query scalability projection grounded in measured direct LLM costs.

    Avoids double counting local compute when infra.includes_local_compute is true.
    """
    rdir = reports_dir or REPORTS_DIR
    rng = np.random.default_rng(seed)
    pt = config.price_table()
    assump = meter.accounting_assumptions(pt)
    price_date = assump["price_date"]
    includes_local = assump["infra_includes_local_compute"]

    reconciled = meter.reconcile_saved_eval_runs(reports_dir=rdir, con=con, pt=pt)
    u = _derive_measured_direct_unit_costs(reconciled)

    base_var_per_turn = u["base_direct_per_turn"]
    t0_cost, t1_cost, t2_cost, t3_cost = u["t0_direct"], u["t1_direct"], u["t2_direct"], u["t3_direct"]

    # 200 distinct employee query templates following Zipf(1.25) popularity (modeling assumption)
    n_templates = 200
    ranks = np.arange(1, n_templates + 1, dtype=np.float64)
    probs = 1.0 / np.power(ranks, 1.25)
    probs /= probs.sum()

    template_kind = []
    for i in range(n_templates):
        if i % 10 in (0, 1, 2, 3, 4, 5):
            template_kind.append("rule")      # 60% rule-eligible
        elif i % 10 in (6, 7, 8):
            template_kind.append("faq")       # 30% repeatable policy FAQ (cacheable after 1st miss)
        else:
            template_kind.append("complex")   # 10% novel / complex (20% escalate to Tier 3)

    # Pre-warmed top FAQs already in cache at query #0
    warmed_cache = {i for i, k in enumerate(template_kind) if k == "faq" and i < 35}

    draws = rng.choice(n_templates, size=n_queries, p=probs)
    cum_opt_direct = 0.0
    cum_base_direct = 0.0
    tier_counts = {0: 0, 1: 0, 2: 0, 3: 0}

    checkpoints = [50, 100, 250, 500, 1000, 2000, 4000, 6000, 8000, 10000]
    curve = []

    for step, tid in enumerate(draws, 1):
        kind = template_kind[int(tid)]
        if kind == "rule":
            tier, cost = 0, t0_cost
        elif kind == "faq":
            if int(tid) in warmed_cache:
                tier, cost = 1, t1_cost
            else:
                tier, cost = 2, t2_cost
                warmed_cache.add(int(tid))
        else:
            if rng.random() < 0.20:
                tier, cost = 3, t3_cost
            else:
                tier, cost = 2, t2_cost

        tier_counts[tier] += 1
        cum_opt_direct += cost
        cum_base_direct += base_var_per_turn

        if step in checkpoints:
            curve.append({
                "queries": step,
                "baseline_var_per_query": cum_base_direct / step,
                "optimised_var_per_query": cum_opt_direct / step,
                "tier0_plus_tier1_pct": (tier_counts[0] + tier_counts[1]) / step,
            })

    infra_monthly_inr = assump["infra_monthly_inr"]
    lifetime_q = assump["ingestion_expected_lifetime_queries"]
    ingest_one_time_direct = u["ingest_one_time_direct_inr"]
    amort_ingest_per_query = ingest_one_time_direct / lifetime_q
    opt_direct_steady = cum_opt_direct / n_queries
    local_add_base = 0.0 if includes_local else u["base_local_memo_per_turn"]
    local_add_opt = 0.0 if includes_local else u["opt_local_memo_per_turn"]

    volumes = [1000, 2500, 5000, 10000, 25000, 50000, 100000]
    breakeven = []
    for vol in volumes:
        infra_alloc = infra_monthly_inr / vol
        base_all_in = base_var_per_turn + local_add_base + infra_alloc
        opt_all_in = opt_direct_steady + local_add_opt + infra_alloc + amort_ingest_per_query
        breakeven.append({
            "monthly_queries": vol,
            "fixed_infra_per_query_inr": infra_alloc,
            "amortized_ingest_per_query_inr": amort_ingest_per_query,
            "baseline_var_inr": base_var_per_turn,
            "optimised_var_inr": opt_direct_steady,
            "baseline_all_in_inr": base_all_in,
            "optimised_all_in_inr": opt_all_in,
            "monthly_var_savings_inr": (base_var_per_turn - opt_direct_steady) * vol,
        })

    var_sav_pct = ((base_var_per_turn - opt_direct_steady) / base_var_per_turn * 100.0) if base_var_per_turn > 0 else 0.0

    rdir.mkdir(parents=True, exist_ok=True)
    result = {
        "price_date": price_date,
        "modeled_projection": True,
        "n_queries": n_queries,
        "measured_opt_var_from_eval": u["measured_opt_direct_per_conv"],
        "baseline_var_per_query_inr": base_var_per_turn,
        "optimised_var_per_query_inr": opt_direct_steady,
        "variable_savings_pct": var_sav_pct,
        "local_estimate_memo_per_query_inr": {
            "baseline": u["base_local_memo_per_turn"],
            "optimised": u["opt_local_memo_per_turn"],
            "excluded_from_all_in": includes_local,
        },
        "modeled_assumptions": {
            "zipf_alpha": 1.25,
            "n_templates": n_templates,
            "template_split": "60% rule-eligible / 30% cacheable FAQ / 10% complex (20% Tier 3 escalation)",
            "unit_direct_costs_inr": {
                "baseline_turn": base_var_per_turn,
                "tier0_rule": t0_cost,
                "tier1_cache": t1_cost,
                "tier2_small_llm": t2_cost,
                "tier2_source": u["t2_source"],
                "tier3_large_llm": t3_cost,
                "tier3_source": u["t3_source"],
            },
            "infra_monthly_inr": infra_monthly_inr,
            "infra_includes_local_compute": includes_local,
            "ingest_one_time_direct_inr": ingest_one_time_direct,
            "ingest_source": u["ingest_source"],
            "expected_lifetime_queries": lifetime_q,
        },
        "tier_distribution_pct": {f"tier{t}": round(c / n_queries * 100, 2) for t, c in tier_counts.items()},
        "curve": curve,
        "breakeven": breakeven,
    }
    (rdir / "load_sim_10k.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    # Chart 1: Modeled Direct Variable Cost per Query over 10,000 Zipf Queries
    fig, ax = plt.subplots(figsize=(8, 4.5))
    xs = [c["queries"] for c in curve]
    ax.plot(xs, [c["baseline_var_per_query"] for c in curve], "--o", color="#c0392b", label="Baseline Direct API Cost (Large LLM)")
    ax.plot(xs, [c["optimised_var_per_query"] for c in curve], "-o", color="#1e8449", linewidth=2, label="Optimised Direct API Cost (Modeled Ladder)")
    ax.set_title(f"Modeled 10,000-Query Zipf Simulation — Direct API Cost (price date: {price_date})")
    ax.set_xlabel("Cumulative Simulated Queries (Zipf alpha=1.25)")
    ax.set_ylabel("Average Direct Variable Cost / Query (INR)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(rdir / "cost_vs_volume.png", dpi=150)
    plt.close(fig)

    # Chart 2: Modeled All-in Cost per Query vs Monthly Volume (no double counting of local compute)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    vs = [b["monthly_queries"] for b in breakeven]
    ax.plot(vs, [b["baseline_all_in_inr"] for b in breakeven], "--s", color="#c0392b", label="Baseline All-in (Direct API + Assumed Infra)")
    ax.plot(vs, [b["optimised_all_in_inr"] for b in breakeven], "-s", color="#1e8449", linewidth=2, label="Optimised All-in (Direct API + Amort. Ingest + Assumed Infra)")
    ax.set_xscale("log")
    ax.set_title(f"Modeled All-in Cost / Query vs Monthly Volume (price date: {price_date})")
    ax.set_xlabel("Assumed Monthly Queries (log scale)")
    ax.set_ylabel("All-in Cost / Query (INR)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(rdir / "breakeven.png", dpi=150)
    plt.close(fig)

    print(
        f"Modeled 10k load sim done: direct var Rs {base_var_per_turn:.6f} -> Rs {opt_direct_steady:.6f} "
        f"({var_sav_pct:.2f}% modeled direct savings)"
    )
    print(f"Tiers: {result['tier_distribution_pct']}")
    return result


if __name__ == "__main__":
    run_load_simulation()
