"""FastAPI service (Core Service + Galent Web App host).
Serves the Galent-branded UI at http://localhost:8000/ and exposes all metered API endpoints
for the UI and n8n workflows W1–W7.
"""
import json
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, meter, qa_sim, store
from .assistant import CONFIGS, OptimisedAssistant
from .baseline import BaselineAssistant
from .cache import EntityAwareCache, prewarm_cache
from .ingest import digest_policy_upload, ingest_domain
from .rules import ReimbursementRuleSet

WEB_DIR = Path(__file__).resolve().parent / "web"
REPORTS_DIR = config.ROOT / "reports"
_bots: dict[str, object] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure DB schema exists and seed v1.0 ONLY when chunks table is empty
    try:
        con = store.connect()
        cnt = con.execute("SELECT COUNT(*) AS c FROM chunks WHERE domain='reimbursement'").fetchone()["c"]
        if cnt == 0:
            rds = store.connect_redis()
            ingest_domain("reimbursement", con=con)
            prewarm_cache("reimbursement", "1.0", con=con, rds=rds)
        con.close()
        print("Galent HR Assistant ready -> open http://localhost:8000", flush=True)
    except Exception as exc:
        print(
            f"[WARN] Postgres not reachable at startup ({exc}). "
            "Ensure Docker Desktop is running and run 'make up-all'.",
            flush=True,
        )
    yield


app = FastAPI(title="Galent HR Assistant (CODERED'26 — PS-01)", lifespan=lifespan)


@app.exception_handler(psycopg.OperationalError)
def handle_pg_error(_request: Request, exc: psycopg.OperationalError):
    return JSONResponse(
        status_code=503,
        content={
            "detail": (
                "Database is starting up or offline. "
                "Please ensure Docker Desktop is running and run `make up-all`, then retry."
            )
        },
    )

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/reports", StaticFiles(directory=str(REPORTS_DIR)), name="reports")


def get_bot(config_id: str = "opt-7-final"):
    if config_id not in _bots:
        if config_id == "baseline-v1":
            _bots[config_id] = BaselineAssistant(version="auto")
        elif config_id in CONFIGS:
            _bots[config_id] = OptimisedAssistant(CONFIGS[config_id], version="auto")
        else:
            raise HTTPException(status_code=400, detail=f"Unknown config_id: {config_id}")
    return _bots[config_id]


class ChatIn(BaseModel):
    session_id: str
    message: str
    config_id: str = "opt-7-final"


class IngestIn(BaseModel):
    domain: str = "reimbursement"
    version: str = "1.0"
    prewarm: bool = True


class RulesSaveIn(BaseModel):
    raw_json: str


class CostLogIn(BaseModel):
    session_id: str
    turn: int = 1
    stage: str
    tier: int | None = None
    model: str | None = None
    in_tokens: int = 0
    out_tokens: int = 0
    cost_inr: float = 0.0
    latency_ms: float = 0.0
    cache_hit: int = 0
    domain: str = "reimbursement"
    policy_version: str = "1.0"
    config_id: str = "opt-7-final"


class EvalIn(BaseModel):
    config_id: str = "opt-7-final"
    domain: str = "reimbursement"
    version: str = "1.0"
    limit: int | None = 5


class QaNextIn(BaseModel):
    scenario: str = "mixed"
    session_index: int = 0
    history: list[dict] = []
    prior_questions: list[str] = []
    domain: str = "reimbursement"


class QaEvalIn(BaseModel):
    user_msg: str
    bot_res: dict
    scenario: str = "normal_typos"
    intent: str = ""
    expect_guardrail: bool = False
    history: list[dict] = []
    domain: str = "reimbursement"


class QaLogBugIn(BaseModel):
    title: str
    category: str = "Typos & Normal Query Understanding"
    severity: str = "Medium"
    user_complaint: str
    root_cause: str


@app.get("/")
def serve_index():
    idx = WEB_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(status_code=404, detail="Web UI not built yet.")
    return FileResponse(idx, headers={"Cache-Control": "no-store"})


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/health")
def health():
    con = store.connect()
    active_ver = store.get_active_version(con, "reimbursement")
    con.close()
    return {"status": "ok", "active_version": active_ver, "configs": ["baseline-v1", *CONFIGS.keys()]}


@app.post("/chat")
def chat(body: ChatIn):
    bot = get_bot(body.config_id)
    res = bot.chat(body.session_id, body.message)
    con = store.connect()
    res["policy_version"] = store.get_active_version(con, "reimbursement", default="1.0")
    cb = res.get("cost_breakdown")
    if cb is not None:
        res["variable_cost_inr"] = float(cb["direct_variable_inr"])
        res["local_estimate_inr"] = float(cb["local_estimate_inr"])
        res["fixed_infra_inr"] = float(cb["fixed_infra_inr"])
        res["amortized_ingest_inr"] = float(cb["amortized_ingest_inr"])
    else:
        res["variable_cost_inr"] = max(0.0, float(res["cost_inr"]) - meter.infra_alloc_per_query())
    con.close()
    return res


@app.get("/cost/{session_id}")
def cost(session_id: str):
    con = store.connect()
    rows = con.execute(
        "SELECT stage, model, COUNT(*) AS calls, SUM(cost_inr) AS cost_inr, "
        "SUM(in_tokens) AS in_tokens, SUM(out_tokens) AS out_tokens "
        "FROM cost_log WHERE session_id=%s GROUP BY stage, model ORDER BY stage, model",
        (session_id,),
    ).fetchall()
    con.close()
    items = []
    for r in rows:
        d = dict(r)
        cls = meter.classify_stage_row(
            d["stage"], d.get("model"), d["cost_inr"], in_tokens=d["in_tokens"], calls=d["calls"]
        )
        d["category"] = cls["category"]
        items.append(d)
    by_category = meter.aggregate_stage_rows(items)
    return {
        "session_id": session_id,
        "by_stage": items,
        "by_category": by_category,
        "total_inr": by_category["all_in_total_inr"],
    }


@app.get("/admin/status")
def admin_status():
    con = store.connect()
    versions = [dict(r) for r in con.execute("SELECT * FROM domain_versions ORDER BY domain").fetchall()]
    for v in versions:
        if v.get("updated_at"):
            v["updated_at"] = v["updated_at"].isoformat()
    chunks = [
        dict(r)
        for r in con.execute(
            "SELECT domain, policy_version, COUNT(*) AS chunks FROM chunks GROUP BY domain, policy_version"
        ).fetchall()
    ]
    cache_rows = [
        dict(r)
        for r in con.execute(
            "SELECT domain, policy_version, COUNT(*) AS entries FROM cache GROUP BY domain, policy_version"
        ).fetchall()
    ]
    active_ver = store.get_active_version(con, "reimbursement", default="1.0")
    con.close()
    return {
        "active_version": active_ver,
        "active_domains": versions,
        "chunks_in_db": chunks,
        "cache_in_db": cache_rows,
    }


@app.get("/admin/rules/{domain}/{version}")
def get_rules(domain: str, version: str):
    p = config.ROOT / "domains" / domain / f"rules_v{version}.json"
    if not p.exists():
        return {"exists": False, "path": str(p), "raw_json": ""}
    return {"exists": True, "path": str(p), "raw_json": p.read_text(encoding="utf-8")}


@app.put("/admin/rules/{domain}/{version}")
def save_rules(domain: str, version: str, body: RulesSaveIn):
    try:
        parsed = ReimbursementRuleSet.model_validate_json(body.raw_json)
        parsed.reviewed_by = "admin (approved in Galent UI)"
        p = config.ROOT / "domains" / domain / f"rules_v{version}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(parsed.model_dump_json(indent=2), encoding="utf-8")
        return {"saved": True, "reviewed_by": parsed.reviewed_by, "path": str(p)}
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Rule schema validation failed: {e}")


@app.get("/admin/analytics")
def admin_analytics():
    con = store.connect()
    reconciled = meter.reconcile_saved_eval_runs(reports_dir=REPORTS_DIR, con=con)

    reconciled_runs = []
    for r in reconciled["runs"]:
        cb = r["cost_breakdown"]
        reconciled_runs.append({
            "config_id": r["config_id"],
            "domain": r["domain"],
            "policy_version": r["policy_version"],
            "price_date": r["price_date"],
            "conversations": r["conversations"],
            "turns": r["turns"],
            "correct_conversations": r["correct_conversations"],
            "accuracy": r["accuracy"],
            "groundedness": r["groundedness"],
            "retrieval_hit_rate": r["retrieval_hit_rate"],
            "refusal_accuracy": r["refusal_accuracy"],
            "wrong_cache_hits": r["wrong_cache_hits"],
            "variable_cost_per_conv_inr": cb["direct_variable_per_conv_inr"],
            "local_estimate_per_conv_inr": cb["local_estimate_per_conv_inr"],
            "fixed_infra_per_conv_inr": cb["fixed_infra_per_conv_inr"],
            "amortized_ingest_per_conv_inr": cb["amortized_ingest_per_conv_inr"],
            "cost_per_conv_inr": cb["all_in_per_conv_inr"],
            "cost_per_correct_inr": cb["cost_per_correct_inr"],
            "cost_breakdown": cb,
            "vs_baseline": r.get("vs_baseline"),
            "tier0_pct": r["tier0_pct"],
            "tier1_pct": r["tier1_pct"],
            "tier2_pct": r["tier2_pct"],
            "tier3_pct": r["tier3_pct"],
            "gate_passed": r["gate_passed"],
            "local_compute_timing_basis": r.get("local_compute_timing_basis"),
        })

    stage_rows = []
    for cid in ("baseline-v1", "opt-7-final"):
        for s in reconciled.get("stages_by_config", {}).get(cid, []):
            stage_rows.append({
                "config_id": cid,
                "stage": s["stage"],
                "model": s.get("model"),
                "category": s.get("category"),
                "calls": s["calls"],
                "in_tokens": s["in_tokens"],
                "out_tokens": s["out_tokens"],
                "total_inr": s["cost_inr"],
            })

    if not stage_rows:
        raw_stages = con.execute(
            "SELECT config_id, stage, model, COUNT(*) AS calls, COALESCE(SUM(in_tokens),0) AS in_tokens, "
            "COALESCE(SUM(out_tokens),0) AS out_tokens, COALESCE(SUM(cost_inr),0) AS total_inr "
            "FROM cost_log GROUP BY config_id, stage, model ORDER BY config_id, total_inr DESC"
        ).fetchall()
        for r in raw_stages:
            d = dict(r)
            cls = meter.classify_stage_row(
                d["stage"], d.get("model"), d["total_inr"], in_tokens=d["in_tokens"], calls=d["calls"]
            )
            d["category"] = cls["category"]
            stage_rows.append(d)

    # Live Web Chat Sessions (session_id LIKE 'web-%'), separated strictly from benchmark evals
    live_raw = con.execute(
        "SELECT session_id, stage, model, COUNT(*) AS calls, "
        "COALESCE(SUM(in_tokens),0) AS in_tokens, COALESCE(SUM(out_tokens),0) AS out_tokens, "
        "COALESCE(SUM(cost_inr),0.0) AS cost_inr, MAX(ts) AS last_ts, "
        "COUNT(*) FILTER (WHERE stage='infra_alloc') AS turn_allocs "
        "FROM cost_log WHERE session_id LIKE 'web-%%' "
        "GROUP BY session_id, stage, model"
    ).fetchall()
    by_sess: dict[str, list[dict]] = {}
    sess_meta: dict[str, dict] = {}
    for r in live_raw:
        d = dict(r)
        sid = d["session_id"]
        by_sess.setdefault(sid, []).append(d)
        m_entry = sess_meta.setdefault(sid, {"turns": 0, "last_ts": None})
        m_entry["turns"] += int(d.get("turn_allocs") or 0)
        ts_val = d.get("last_ts")
        if ts_val is not None and (m_entry["last_ts"] is None or ts_val > m_entry["last_ts"]):
            m_entry["last_ts"] = ts_val

    live_sessions = []
    for sid, srows in by_sess.items():
        agg = meter.aggregate_stage_rows(srows)
        meta = sess_meta[sid]
        live_sessions.append({
            "session_id": sid,
            "turns": meta["turns"],
            "llm_in_tokens": agg["llm_in_tokens"],
            "llm_out_tokens": agg["llm_out_tokens"],
            "direct_variable_inr": agg["direct_variable_total_inr"],
            "local_estimate_inr": agg["local_estimate_total_inr"],
            "fixed_infra_inr": agg["fixed_infra_total_inr"],
            "amortized_ingest_inr": agg["amortized_ingest_total_inr"],
            "all_in_inr": agg["all_in_total_inr"],
            "last_ts": meta["last_ts"].isoformat() if hasattr(meta["last_ts"], "isoformat") else meta["last_ts"],
        })
    live_sessions.sort(key=lambda x: x["last_ts"] or "", reverse=True)
    live_totals = meter.aggregate_stage_rows([dict(r) for r in live_raw]) if live_raw else None
    live_chat = {
        "sessions_count": len(live_sessions),
        "total_turns": sum(s["turns"] for s in live_sessions),
        "totals": {
            "direct_variable_inr": live_totals["direct_variable_total_inr"] if live_totals else 0.0,
            "local_estimate_inr": live_totals["local_estimate_total_inr"] if live_totals else 0.0,
            "fixed_infra_inr": live_totals["fixed_infra_total_inr"] if live_totals else 0.0,
            "amortized_ingest_inr": live_totals["amortized_ingest_total_inr"] if live_totals else 0.0,
            "all_in_inr": live_totals["all_in_total_inr"] if live_totals else 0.0,
            "llm_in_tokens": live_totals["llm_in_tokens"] if live_totals else 0,
            "llm_out_tokens": live_totals["llm_out_tokens"] if live_totals else 0,
        },
        "sessions": live_sessions[:15],
    }

    con.close()

    load_sim = None
    ls_path = REPORTS_DIR / "load_sim_10k.json"
    if ls_path.exists():
        load_sim = json.loads(ls_path.read_text(encoding="utf-8"))

    charts = {
        name: (REPORTS_DIR / name).exists()
        for name in ("pareto.png", "cost_vs_volume.png", "breakeven.png")
    }
    return {
        "price_date": reconciled["assumptions"]["price_date"],
        "assumptions": reconciled["assumptions"],
        "comparability": reconciled["comparability"],
        "one_time_ingestion": reconciled["one_time_ingestion_by_version"],
        "eval_runs": reconciled_runs,
        "by_stage": stage_rows,
        "live_chat": live_chat,
        "load_sim": load_sim,
        "charts": charts,
    }


@app.post("/admin/ingest")
def admin_ingest(body: IngestIn):
    """Restore/re-ingest seeded domain policy (v1.0) and replace DB chunks & cache cleanly."""
    con = store.connect()
    rds = store.connect_redis()
    EntityAwareCache(con, rds).invalidate(body.domain)
    store.clear_session_caches(rds)
    info = ingest_domain(body.domain, con=con)
    cache_info = None
    if body.prewarm:
        faq_path = config.ROOT / "domains" / body.domain / f"faq_v{info['version']}.json"
        if faq_path.exists():
            cache_info = prewarm_cache(body.domain, info["version"], con=con, rds=rds)
    con.close()
    _bots.clear()
    return {"ingest": info, "cache": cache_info}


@app.post("/admin/upload")
async def admin_upload(
    file: UploadFile = File(...),
    domain: str = Form("reimbursement"),
    version: str = Form("1.1"),
    compile_rules: bool = Form(True),
    prewarm_faqs: bool = Form(True),
):
    """W6 Policy update / Admin upload endpoint:
    Accepts ANY .pdf or .md (supports repeated re-uploads), replaces Postgres `chunks` & `cache`
    so the DB holds ONLY the current version, auto-compiles Tier 0 rules + pre-warms Tier 1 FAQs,
    switches active_version immediately, and logs every rupee of one-time ingestion cost.
    """
    ext = Path(file.filename or "policy.pdf").suffix.lower()
    if ext not in (".pdf", ".md"):
        raise HTTPException(status_code=400, detail="Only .pdf and .md policy files are supported.")

    ddir = config.ROOT / "domains" / domain
    ddir.mkdir(parents=True, exist_ok=True)
    dest = ddir / f"policy_v{version}{ext}"
    dest.write_bytes(await file.read())

    con = store.connect()
    rds = store.connect_redis()
    result = digest_policy_upload(
        dest,
        domain=domain,
        version=version,
        compile_rules=compile_rules,
        prewarm_faqs=prewarm_faqs,
        con=con,
        rds=rds,
    )
    con.close()
    _bots.clear()
    result["saved_to"] = str(dest)
    return result


@app.post("/cost/log")
def cost_log_write(body: CostLogIn):
    """Used by n8n W3 Cost Logger sub-workflow to append a metered stage row into Postgres cost_log."""
    con = store.connect()
    store.log_cost(con, **body.model_dump())
    con.close()
    return {"logged": True, "stage": body.stage, "cost_inr": body.cost_inr}


@app.post("/admin/eval")
def admin_eval(body: EvalIn):
    """Used by n8n W4 Evaluation workflow."""
    from .eval_harness import run_eval
    summary = run_eval(config_id=body.config_id, domain=body.domain, version=body.version, limit=body.limit)
    summary.pop("details", None)
    return summary


@app.post("/admin/load-sim")
def admin_load_sim(n_queries: int = 10000):
    """Used by n8n W5 Load Simulator workflow."""
    from .load_sim import run_load_simulation
    from .charts import build_pareto_and_summary
    from .report_gen import generate_quality_report
    res = run_load_simulation(n_queries=n_queries)
    build_pareto_and_summary()
    generate_quality_report()
    return res


@app.get("/metrics/alerts")
def metrics_alerts():
    """Used by n8n W7 Alerts (scheduled check for cost, escalation rate, or accuracy threshold breaches)."""
    con = store.connect()
    eval_row = con.execute("SELECT * FROM eval_runs ORDER BY id DESC LIMIT 1").fetchone()
    tier_rows = con.execute(
        "SELECT tier, COUNT(*) AS cnt FROM cost_log WHERE stage IN ('llm','cache_hit','retrieve') "
        "AND ts > now() - interval '1 hour' GROUP BY tier"
    ).fetchall()
    con.close()

    alerts = []
    if eval_row:
        if float(eval_row["accuracy"]) < 0.95:
            alerts.append(f"Accuracy dropped to {eval_row['accuracy']*100:.1f}% on {eval_row['config_id']}")
        if int(eval_row["wrong_cache_hits"]) > 0:
            alerts.append(f"Wrong cache hits detected: {eval_row['wrong_cache_hits']}")
        if float(eval_row["tier3_pct"]) > 0.25 and eval_row["config_id"] != "baseline-v1":
            alerts.append(f"High Tier 3 escalation rate: {eval_row['tier3_pct']*100:.1f}%")

    return {
        "alert_triggered": bool(alerts),
        "alerts": alerts,
        "latest_eval": dict(eval_row) if eval_row else None,
        "recent_tiers": [dict(r) for r in tier_rows],
    }


@app.get("/qa/scenarios")
def qa_scenarios():
    """Return available Auto-QA Watch-Mode test scenarios."""
    return {
        "scenarios": [
            {"id": "mixed", "label": "All Scenarios (Mixed)"},
            *[{"id": k, "label": v["label"]} for k, v in qa_sim.SCENARIOS.items()],
        ]
    }


@app.post("/qa/next-question")
def qa_next_question(body: QaNextIn):
    """Generate the next dynamic Auto-QA simulated user message (zero hardcoded scripts)."""
    con = store.connect()
    ver = store.get_active_version(con, body.domain, default="1.0")
    con.close()
    sc = qa_sim.resolve_scenario(body.scenario, body.session_index)
    return qa_sim.generate_qa_turn(
        scenario=sc,
        history=body.history,
        prior_questions=body.prior_questions,
        domain=body.domain,
        version=ver,
    )


@app.post("/qa/evaluate")
def qa_evaluate(body: QaEvalIn):
    """Evaluate one live chat reply with deterministic checks + Cross-Family Judge."""
    con = store.connect()
    ver = store.get_active_version(con, body.domain, default="1.0")
    con.close()
    return qa_sim.evaluate_qa_turn(
        user_msg=body.user_msg,
        bot_res=body.bot_res,
        scenario=body.scenario,
        intent=body.intent,
        expect_guardrail=body.expect_guardrail,
        history=body.history,
        domain=body.domain,
        version=ver,
    )


@app.post("/qa/log-bug")
def qa_log_bug(body: QaLogBugIn):
    """Append a confirmed Auto-QA bug to reports/quality_issues.json and rebuild QUALITY_ISSUES_LOG.pdf."""
    return qa_sim.append_bug_to_quality_log(
        title=body.title,
        category=body.category,
        severity=body.severity,
        user_complaint=body.user_complaint,
        root_cause=body.root_cause,
    )
