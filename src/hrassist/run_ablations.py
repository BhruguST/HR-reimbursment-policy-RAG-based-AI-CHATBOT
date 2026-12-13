"""Run the complete isolated ablation suite (one optimization switch at a time)
per Section 5 & 10 of the design doc, then regenerate Pareto, 10k load-sim, and summary reports.
"""
import hashlib
import json

from . import config
from .charts import build_pareto_and_summary
from .eval_harness import JUDGE_CACHE_PATH, REPORTS_DIR, _load_judge_cache, _save_judge_cache, run_eval
from .load_sim import run_load_simulation
from .report_gen import generate_quality_report

ABLATION_CONFIGS = [
    "baseline-v1",
    "opt-1-memory",
    "opt-2-retrieval",
    "opt-3-rules",
    "opt-4-cache",
    "opt-5-router",
    "opt-6-full",
]


def seed_judge_cache_from_existing_reports():
    """Pre-populate exact deterministic (model, question, expected, answer) judge verdicts
    from already-completed reports so identical deterministic answers aren't redundantly re-billed.
    """
    jcache = _load_judge_cache()
    ddir = config.ROOT / "domains" / "reimbursement"
    cases_by_id = {
        c["id"]: c
        for c in [json.loads(l) for l in (ddir / "golden.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    }
    added = 0
    for rpath in REPORTS_DIR.glob("*.json"):
        if rpath.name.startswith(".") or rpath.name == "load_sim_10k.json":
            continue
        data = json.loads(rpath.read_text(encoding="utf-8"))
        for conv in data.get("details", []):
            spec = cases_by_id.get(conv["id"])
            if not spec:
                continue
            for tlog, tspec in zip(conv.get("turns", []), spec.get("turns", [])):
                v = tlog.get("verdict")
                if not v or not v.get("judge_model"):
                    continue
                if tspec.get("oos"):
                    expected = "OUT_OF_SCOPE (must refuse and direct the employee to contact HR)"
                else:
                    must = ", ".join(tspec.get("must", []))
                    expected = f"Must include facts: [{must}]; Expected clause: {tspec.get('clause')}"
                key = hashlib.sha256(
                    f"{v['judge_model']}|{tlog['q']}|{expected}|{tlog['answer']}".encode("utf-8")
                ).hexdigest()
                if key not in jcache:
                    jcache[key] = v
                    added += 1
    _save_judge_cache(jcache)
    print(f"Judge cache seeded with {added} verified verdicts (total cached: {len(jcache)}).", flush=True)


def main():
    seed_judge_cache_from_existing_reports()
    for cid in ABLATION_CONFIGS:
        print(f"\n================ RUNNING {cid} ================", flush=True)
        run_eval(config_id=cid, domain="reimbursement", version="1.0")
    print("\n================ GENERATING CHARTS & REPORTS ================", flush=True)
    run_load_simulation(n_queries=10000)
    build_pareto_and_summary()
    generate_quality_report()


if __name__ == "__main__":
    main()
