"""Generate the Pareto chart (Direct Variable Cost vs Accuracy) and reconciled savings Markdown report
from reports/*.json + Postgres cost_log via meter.reconcile_saved_eval_runs().
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config, meter

REPORTS_DIR = config.ROOT / "reports"


def build_pareto_and_summary(reports_dir: Path | None = None, con=None):
    rdir = reports_dir or REPORTS_DIR
    reconciled = meter.reconcile_saved_eval_runs(reports_dir=rdir, con=con)
    runs = reconciled["runs"]
    if not runs:
        print("No eval reports found in reports/.")
        return

    base = reconciled["baseline"]
    a = reconciled["assumptions"]
    comp = reconciled["comparability"]
    includes_local = a["infra_includes_local_compute"]

    # Pareto chart: x = direct, usage-based variable cost per conversation (INR), y = accuracy (%)
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    # Staggered offsets so clustered high-accuracy / low-cost points never overlap or cross lines
    label_offsets = {
        "opt-7-final": (-10, 26),
        "opt-5-router": (32, 34),
        "opt-6-full": (6, -38),
        "opt-4-cache": (16, -18),
        "opt-3-rules": (14, 14),
        "opt-2-retrieval": (8, 8),
        "baseline-v1": (-58, -18),
        "opt-1-memory": (-58, 10),
    }
    for r in runs:
        cb = r["cost_breakdown"]
        x = cb["direct_variable_per_conv_inr"]
        y = r["accuracy"] * 100.0
        cid = r["config_id"]
        is_final = cid == "opt-7-final"
        if cid == "baseline-v1":
            color, marker, size, z = "#c0392b", "o", 115, 4
        elif is_final:
            color, marker, size, z = "#0d9488", "*", 230, 6
        elif r["gate_passed"]:
            color, marker, size, z = "#1e8449", "o", 95, 4
        else:
            color, marker, size, z = "#7f8c8d", "X", 110, 4
        ax.scatter([x], [y], s=size, color=color, marker=marker, zorder=z, edgecolors="#ffffff" if is_final else "none", linewidths=0.8)
        ox, oy = label_offsets.get(cid, (6, 6))
        ax.annotate(
            cid,
            (x, y),
            textcoords="offset points",
            xytext=(ox, oy),
            fontsize=9.5 if is_final else 8.5,
            fontweight="bold" if is_final else "normal",
            color="#0f766e" if is_final else "#1f2937",
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.75, "shrinkA": 0, "shrinkB": 5},
        )

    ax.axhline((base["accuracy"] - 0.01) * 100.0, linestyle=":", color="#e67e22", label="Accuracy Gate (-1 pp floor)")
    ax.set_title(
        f"Pareto Frontier: Direct Variable Cost vs Accuracy "
        f"(price date: {base['price_date']}, {base['domain']} v{base['policy_version']})"
    )
    ax.set_xlabel("Direct, Usage-Based Variable Cost / Conversation (INR) — lower is better")
    ax.set_ylabel("Accuracy (%) — higher is better")
    ax.set_ylim(max(0, min(r["accuracy"] * 100 for r in runs) - 5), 102.5)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(rdir / "pareto.png", dpi=150)
    plt.close(fig)

    # Markdown reconciled savings + quality table
    lines = [
        f"# Reconciled Evaluation & Cost Summary (price date: `{base['price_date']}`, `{base['domain']} v{base['policy_version']}`)",
        "",
        f"- **Workload:** `{base['conversations']}` golden conversations (`{base['turns']}` turns), fingerprint `{comp.get('workload_fingerprint') or 'N/A'}`.",
        f"- **All-in formula (no double counting):** `All-in/Conv = Direct Variable + {'Fixed Infra (Assumed)' if includes_local else 'Local Est. + Fixed Infra (Assumed)'} + Amortized Direct Ingestion`.",
        f"- **Assumptions:** Fixed infra `₹{a['infra_monthly_inr']:,.2f}/mo ÷ {a['infra_expected_monthly_queries']:,} queries/mo = ₹{a['infra_alloc_per_turn_inr']:.4f}/turn` "
        f"(`includes_local_compute={str(includes_local).lower()}`); ingestion amortized over `{a['ingestion_expected_lifetime_queries']:,}` lifetime queries.",
        "",
        "| Config | Acc (Δ vs Base) | Grounded | Wrong Cache | T0+T1 % | Direct Var/Conv (₹) | Direct Sav | Local Est/Conv (₹, Memo) | Fixed Infra/Conv (₹) | Amort. Ingest/Conv (₹) | All-in/Conv (₹) | Cost/Correct (₹) | All-in Sav | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in runs:
        cb = r["cost_breakdown"]
        vs = r.get("vs_baseline", {})
        t01 = (r["tier0_pct"] + r["tier1_pct"]) * 100.0
        gate = "PASS" if r["gate_passed"] else "FAIL"
        acc_cell = (
            f"{r['accuracy']*100:.1f}% (base)"
            if r["config_id"] == base["config_id"]
            else f"{r['accuracy']*100:.1f}% ({vs.get('accuracy_diff_pp', 0.0):+.1f} pp)"
        )
        dsav = f"{vs['direct_variable_savings_pct']:.1f}%" if vs.get("direct_variable_savings_pct") is not None else "N/A"
        asav = f"{vs['all_in_savings_pct']:.1f}%" if vs.get("all_in_savings_pct") is not None else "N/A"
        lines.append(
            f"| `{r['config_id']}` | {acc_cell} | {r['groundedness']*100:.1f}% | "
            f"{r['wrong_cache_hits']} | {t01:.1f}% | "
            f"{cb['direct_variable_per_conv_inr']:.6f} | {dsav} | "
            f"{cb['local_estimate_per_conv_inr']:.6f} | {cb['fixed_infra_per_conv_inr']:.6f} | "
            f"{cb['amortized_ingest_per_conv_inr']:.6f} | {cb['all_in_per_conv_inr']:.6f} | "
            f"{meter.format_inr(cb['cost_per_correct_inr'], 6)} | {asav} | **{gate}** |"
        )

    if comp["limitations"]:
        lines += ["", "**Comparability notes:**"]
        for lim in comp["limitations"]:
            lines.append(f"- {lim}")

    out = rdir / "summary.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {rdir / 'pareto.png'} and {out}")


if __name__ == "__main__":
    build_pareto_and_summary()
