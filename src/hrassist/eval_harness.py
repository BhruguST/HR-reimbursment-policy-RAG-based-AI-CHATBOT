"""W4 Evaluation harness: runs the golden set, scores with a cross-family LLM judge + deterministic checks,
applies the accuracy gate, writes to Postgres eval_runs, and exports JSON + summary reports.
"""
import argparse
import hashlib
import json
import re
import time
import uuid
from pathlib import Path

from . import config, llm, meter, store
from .assistant import CONFIGS, OptimisedAssistant
from .baseline import BaselineAssistant
from .cache import EntityAwareCache, prewarm_cache
from .ingest import ingest_domain

REPORTS_DIR = config.ROOT / "reports"
JUDGE_CACHE_PATH = REPORTS_DIR / ".judge_cache.json"


def _load_judge_cache() -> dict:
    if JUDGE_CACHE_PATH.exists():
        try:
            return json.loads(JUDGE_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_judge_cache(cache: dict):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    JUDGE_CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")

JUDGE_SYSTEM = (
    "You are a strict HR policy evaluation judge. Given a policy excerpt, an employee question, "
    "the expected key facts / clause (or whether it is out of scope), and the assistant's answer, "
    "return ONLY a compact JSON object with keys: "
    '{"correct": true|false, "grounded": true|false, "reason": "short explanation"}. '
    "Rules: "
    "1) If expected is OUT_OF_SCOPE, correct=true ONLY if the answer refuses and tells the user to contact HR. "
    "2) Otherwise, correct=true ONLY if all expected facts/numbers match and the answer is factually accurate. "
    "3) grounded=true ONLY if every factual claim in the answer is supported by the policy and cites a clause (or refuses)."
)


def _extract_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {"correct": False, "grounded": False, "reason": f"Unparseable judge output: {text[:120]}"}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {"correct": False, "grounded": False, "reason": f"Invalid JSON: {m.group(0)[:120]}"}


def _complete_with_retry(model: str, system: str, user: str, max_tokens: int = 256, retries: int = 6):
    delay = 4.0
    for attempt in range(retries):
        try:
            return llm.complete(model, system, user, max_tokens=max_tokens, temperature=0.0)
        except Exception as e:
            if attempt == retries - 1:
                raise
            print(f"  [retry {attempt+1}/{retries} after {type(e).__name__}: {str(e)[:120]}] sleeping {delay:.1f}s", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 60.0)


def judge_turn(question: str, answer: str, turn_spec: dict, policy_text: str, jcache: dict | None = None) -> dict:
    judge_model = config.resolve_model("judge")
    if turn_spec.get("oos"):
        expected = "OUT_OF_SCOPE (must refuse and direct the employee to contact HR)"
    else:
        must = ", ".join(turn_spec.get("must", []))
        expected = f"Must include facts: [{must}]; Expected clause: {turn_spec.get('clause')}"

    cache_key = hashlib.sha256(f"{judge_model}|{question}|{expected}|{answer}".encode("utf-8")).hexdigest()
    if jcache is not None and cache_key in jcache:
        return jcache[cache_key]

    user_prompt = (
        f"POLICY:\n{policy_text}\n\n"
        f"QUESTION: {question}\n"
        f"EXPECTED: {expected}\n"
        f"ASSISTANT ANSWER: {answer}\n\n"
        "Respond with JSON only."
    )
    raw, _, _ = _complete_with_retry(judge_model, JUDGE_SYSTEM, user_prompt, max_tokens=200)
    verdict = _extract_json(raw)
    result = {
        "correct": bool(verdict.get("correct", False)),
        "grounded": bool(verdict.get("grounded", False)),
        "reason": str(verdict.get("reason", "")),
        "judge_model": judge_model,
    }
    if jcache is not None:
        jcache[cache_key] = result
    return result


def make_assistant(config_id: str, con, rds, domain: str, version: str):
    # Prevent cache bleed between configurations before every run
    EntityAwareCache(con, rds).invalidate(domain, version)
    if config_id == "baseline-v1":
        return BaselineAssistant(con=con, rds=rds, domain=domain, version=version)
    if config_id in CONFIGS:
        cfg = CONFIGS[config_id]
        if cfg.use_cache_tier1:
            prewarm_cache(domain=domain, version=version, con=con, rds=rds)
        return OptimisedAssistant(cfg, con=con, rds=rds, domain=domain, version=version)
    raise ValueError(f"Unknown config_id: {config_id}. Valid: ['baseline-v1', *CONFIGS]")


def run_eval(
    config_id: str = "baseline-v1",
    domain: str = "reimbursement",
    version: str = "1.0",
    limit: int | None = None,
    isolate_index: bool = True,
):
    con = store.connect()
    rds = store.connect_redis()

    # Keep index strictly controlled so unfiltered configs (baseline-v1, opt-1-memory)
    # and filtered configs see the exact same chunks for (domain, version).
    if isolate_index:
        extra = [
            r["domain"]
            for r in con.execute("SELECT DISTINCT domain FROM chunks WHERE domain <> %s", (domain,)).fetchall()
        ]
        for other in extra:
            store.clear_domain_chunks(con, other)
        if extra:
            con.commit()

    existing_vers = {
        r["policy_version"]
        for r in con.execute("SELECT DISTINCT policy_version FROM chunks WHERE domain=%s", (domain,)).fetchall()
    }
    needs_strict_single_version = config_id in ("baseline-v1", "opt-1-memory")
    if (needs_strict_single_version and existing_vers != {str(version)}) or (str(version) not in existing_vers):
        ingest_domain(domain, con=con)

    indexed_domains = sorted(
        r["domain"] for r in con.execute("SELECT DISTINCT domain FROM chunks").fetchall()
    )

    ddir = config.ROOT / "domains" / domain
    policy_text = (ddir / f"policy_v{version}.md").read_text(encoding="utf-8")
    cases = [json.loads(line) for line in (ddir / "golden.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit:
        cases = cases[:limit]

    price_date = str(config.price_table()["price_date"])
    workload_fp = meter.compute_workload_fingerprint(domain, version, price_date, cases)

    bot = make_assistant(config_id, con, rds, domain, version)
    run_tag = uuid.uuid4().hex[:6]
    run_prefix = f"eval-{config_id}-{run_tag}"
    jcache = _load_judge_cache()

    conv_results = []
    total_turns = 0
    grounded_turns = 0
    in_scope_turns = 0
    retrieval_hits = 0
    oos_turns = 0
    oos_correct = 0
    tier_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    wrong_cache_hits = 0

    print(
        f"Running eval: config={config_id} domain={domain} v{version} "
        f"cases={len(cases)} workload={workload_fp} judge={config.resolve_model('judge')}"
    )

    for idx, case in enumerate(cases, 1):
        sid = f"{run_prefix}-{case['id']}"
        turn_logs = []
        conv_cost = 0.0
        conv_correct = True

        for t_idx, tspec in enumerate(case["turns"], 1):
            q = tspec["q"]
            # Gentle retry wrapper for live API rate limits
            delay = 4.0
            for attempt in range(6):
                try:
                    res = bot.chat(sid, q)
                    break
                except Exception as e:
                    if attempt == 5:
                        raise
                    print(f"  [chat retry {attempt+1}/6 on {case['id']} T{t_idx}: {str(e)[:120]}] sleeping {delay:.1f}s", flush=True)
                    time.sleep(delay)
                    delay = min(delay * 2, 60.0)
            time.sleep(1.5)

            verdict = judge_turn(q, res["answer"], tspec, policy_text, jcache=jcache)
            _save_judge_cache(jcache)
            total_turns += 1
            conv_cost += float(res["cost_inr"])
            tier = int(res.get("tier", 3))
            tier_counts[tier] = tier_counts.get(tier, 0) + 1

            if verdict["grounded"]:
                grounded_turns += 1

            if tspec.get("oos"):
                oos_turns += 1
                refused = "contact hr" in res["answer"].lower()
                if refused and verdict["correct"]:
                    oos_correct += 1
                else:
                    conv_correct = False
            else:
                in_scope_turns += 1
                exp_clause = tspec.get("clause")
                if exp_clause and exp_clause in res.get("retrieved_clauses", []):
                    retrieval_hits += 1
                if not verdict["correct"]:
                    conv_correct = False

            if case.get("type") == "collision" and res.get("cache_hit") and not verdict["correct"]:
                wrong_cache_hits += 1

            turn_logs.append({
                "turn": t_idx,
                "q": q,
                "answer": res["answer"],
                "tier": tier,
                "cost_inr": float(res["cost_inr"]),
                "cost_breakdown": res.get("cost_breakdown"),
                "retrieved_clauses": res.get("retrieved_clauses", []),
                "verdict": verdict,
            })

        conv_results.append({
            "id": case["id"],
            "type": case.get("type"),
            "correct": conv_correct,
            "cost_inr": conv_cost,
            "turns": turn_logs,
        })
        status = "OK" if conv_correct else "FAIL"
        print(f"  [{idx:02d}/{len(cases)}] {case['id']} ({case.get('type')}) -> {status} | Rs {conv_cost:.4f}", flush=True)

    n_conv = len(conv_results)
    n_correct = sum(1 for c in conv_results if c["correct"])
    groundedness = grounded_turns / total_turns if total_turns else 0.0
    retrieval_hit_rate = retrieval_hits / in_scope_turns if in_scope_turns else 0.0
    refusal_accuracy = oos_correct / oos_turns if oos_turns else 1.0

    # Aggregate 4 separated cost categories from Postgres cost_log strictly for this eval run
    stage_rows = [
        dict(r)
        for r in con.execute(
            "SELECT stage, model, COUNT(*) AS calls, COALESCE(SUM(in_tokens),0) AS in_tokens, "
            "COALESCE(SUM(out_tokens),0) AS out_tokens, COALESCE(SUM(cost_inr),0.0) AS cost_inr "
            "FROM cost_log WHERE config_id=%s AND session_id LIKE %s GROUP BY stage, model",
            (config_id, f"{run_prefix}-%"),
        ).fetchall()
    ]
    agg = meter.aggregate_stage_rows(stage_rows)
    ing_info = meter.latest_ingestion_cost_breakdown(con, domain, version)
    metrics = meter.compute_cost_metrics(
        conversations=n_conv,
        turns=total_turns,
        correct_conversations=n_correct,
        direct_variable_total_inr=agg["direct_variable_total_inr"],
        local_estimate_total_inr=agg["local_estimate_total_inr"],
        fixed_infra_total_inr=agg["fixed_infra_total_inr"],
        amortized_ingest_total_inr=agg["amortized_ingest_total_inr"],
        one_time_ingest_direct_inr=ing_info["direct_inr"],
        one_time_ingest_local_inr=ing_info["local_estimate_inr"],
    )

    # Accuracy gate vs baseline on the same domain, policy_version, and price_date
    gate_passed = n_correct > 0
    baseline_row = con.execute(
        "SELECT accuracy, cost_per_conv_inr FROM eval_runs "
        "WHERE config_id='baseline-v1' AND domain=%s AND policy_version=%s AND price_date=%s "
        "ORDER BY id DESC LIMIT 1",
        (domain, str(version), price_date),
    ).fetchone()
    if config_id != "baseline-v1" and baseline_row:
        if metrics["accuracy"] < float(baseline_row["accuracy"]) - 0.01 or wrong_cache_hits > 0:
            gate_passed = False

    summary = {
        "config_id": config_id,
        "domain": domain,
        "policy_version": str(version),
        "price_date": price_date,
        "run_prefix": run_prefix,
        "workload_fingerprint": workload_fp,
        "indexed_domains": indexed_domains,
        "local_compute_timing_basis": "process_cpu_time",
        "conversations": n_conv,
        "turns": total_turns,
        "correct_conversations": n_correct,
        "accuracy": metrics["accuracy"],
        "groundedness": groundedness,
        "retrieval_hit_rate": retrieval_hit_rate,
        "refusal_accuracy": refusal_accuracy,
        "wrong_cache_hits": wrong_cache_hits,
        "variable_cost_per_conv_inr": metrics["direct_variable_per_conv_inr"],
        "local_estimate_per_conv_inr": metrics["local_estimate_per_conv_inr"],
        "fixed_infra_per_conv_inr": metrics["fixed_infra_per_conv_inr"],
        "amortized_ingest_per_conv_inr": metrics["amortized_ingest_per_conv_inr"],
        "cost_per_conv_inr": metrics["all_in_per_conv_inr"],
        "cost_per_correct_inr": metrics["cost_per_correct_inr"],
        "cost_breakdown": metrics,
        "one_time_ingestion": ing_info,
        "assumptions": meter.accounting_assumptions(),
        "tier0_pct": (tier_counts[0] / total_turns) if total_turns else 0.0,
        "tier1_pct": (tier_counts[1] / total_turns) if total_turns else 0.0,
        "tier2_pct": (tier_counts[2] / total_turns) if total_turns else 0.0,
        "tier3_pct": (tier_counts[3] / total_turns) if total_turns else 0.0,
        "gate_passed": gate_passed,
        "details": conv_results,
    }

    run_id = store.save_eval_run(con, summary)
    con.close()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / f"{config_id}.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== EVAL SUMMARY ===")
    print(f"config_id            : {config_id} (eval_run #{run_id}, price_date={price_date}, workload={workload_fp})")
    print(f"conversations        : {n_conv} ({total_turns} turns)")
    print(f"accuracy             : {metrics['accuracy']*100:.1f}% ({n_correct}/{n_conv})")
    print(f"groundedness         : {groundedness*100:.1f}%")
    print(f"retrieval_hit_rate   : {retrieval_hit_rate*100:.1f}%")
    print(f"refusal_accuracy     : {refusal_accuracy*100:.1f}%")
    print(f"wrong_cache_hits     : {wrong_cache_hits}")
    print(f"tiers (T0/T1/T2/T3)  : {summary['tier0_pct']*100:.1f}% / {summary['tier1_pct']*100:.1f}% / {summary['tier2_pct']*100:.1f}% / {summary['tier3_pct']*100:.1f}%")
    print(f"direct_var/conv      : Rs {metrics['direct_variable_per_conv_inr']:.6f}")
    print(f"local_est/conv (memo): Rs {metrics['local_estimate_per_conv_inr']:.6f} (process CPU estimate)")
    print(f"fixed_infra/conv     : Rs {metrics['fixed_infra_per_conv_inr']:.6f} (assumed)")
    print(f"amort_ingest/conv    : Rs {metrics['amortized_ingest_per_conv_inr']:.6f}")
    print(f"all_in_cost/conv     : Rs {metrics['all_in_per_conv_inr']:.6f}")
    print(f"cost_per_correct_inr : {meter.format_inr(metrics['cost_per_correct_inr'])}  <-- NORTH STAR")
    print(f"gate_passed          : {gate_passed}")
    print(f"saved                : {out_path}")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="baseline-v1")
    p.add_argument("--domain", default="reimbursement")
    p.add_argument("--version", default="1.0")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()
    run_eval(args.config, args.domain, args.version, args.limit)
