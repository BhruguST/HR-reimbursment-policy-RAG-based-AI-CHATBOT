"""Step 10 Experience Layer: Streamlit Chat UI (with per-turn cost badge & baseline ghost comparison),
Admin / Policy Upload (accepts ANY .pdf or .md across repeated re-uploads, keeps DB strictly on
current version, auto-compiles Tier 0 rules & pre-warms Tier 1 FAQs), and Live Cost Dashboard.
Run: make ui
"""
import json
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

from hrassist import config, store
from hrassist.assistant import CONFIGS, OptimisedAssistant
from hrassist.baseline import BaselineAssistant
from hrassist.cache import EntityAwareCache, prewarm_cache
from hrassist.ingest import digest_policy_upload, ingest_domain
from hrassist.rules import ReimbursementRuleSet

st.set_page_config(page_title="HR Assistant — Cost-Efficient RAG", page_icon="💼", layout="wide")


@st.cache_resource
def get_connections():
    con = store.connect()
    rds = store.connect_redis()
    # Seed v1.0 ONLY if chunks table is completely empty (preserves any uploaded newer PDF across reloads!)
    cnt = con.execute("SELECT COUNT(*) AS c FROM chunks WHERE domain='reimbursement'").fetchone()["c"]
    if cnt == 0:
        ingest_domain("reimbursement", con=con)
        prewarm_cache("reimbursement", "1.0", con=con, rds=rds)
    return con, rds


@st.cache_resource
def get_bots():
    con, rds = get_connections()
    return {
        "opt-7-final": OptimisedAssistant(CONFIGS["opt-7-final"], con=con, rds=rds, version="auto"),
        "baseline-v1": BaselineAssistant(con=con, rds=rds, version="auto"),
    }


con, rds = get_connections()
active_ver = store.get_active_version(con, "reimbursement", default="1.0")

st.title("Cost-Efficient AI-Powered HR Assistant")
st.caption(
    f"CODERED'26 | Galent PS-01 — Active Reimbursement Policy: **v{active_ver}** · "
    "Answer Ladder: Tier 0 Rules → Tier 1 Entity-Aware Cache → Tier 2 Small LLM → Tier 3 Large LLM"
)

tab_chat, tab_admin, tab_dash = st.tabs(["Employee Chat", "Admin / Policy Upload", "Live Cost & Eval Dashboard"])

# ---------------- TAB 1: CHAT UI + PER-TURN COST BADGE + BASELINE GHOST ----------------
with tab_chat:
    if "sid" not in st.session_state:
        st.session_state.sid = f"ui-{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.session_state.opt_total = 0.0
        st.session_state.base_total = 0.0

    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 2, 1])
    with col_ctrl1:
        replay_baseline = st.toggle("Show Baseline ghost comparison (replays each turn on baseline-v1)", value=False)
    with col_ctrl2:
        st.metric(
            "Session Optimised Total",
            f"₹{st.session_state.opt_total:.4f}",
            delta=(
                f"Saved ₹{st.session_state.base_total - st.session_state.opt_total:.4f} vs baseline"
                if replay_baseline and st.session_state.base_total > 0
                else None
            ),
        )
    with col_ctrl3:
        if st.button("New Session"):
            st.session_state.sid = f"ui-{uuid.uuid4().hex[:8]}"
            st.session_state.messages = []
            st.session_state.opt_total = 0.0
            st.session_state.base_total = 0.0
            st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("badge"):
                st.caption(msg["badge"])

    prompt = st.chat_input("Ask an HR reimbursement question (e.g., 'Hotel limit for L3 in Mumbai for 2 nights?')")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        bots = get_bots()
        with st.chat_message("assistant"):
            with st.spinner("Walking Answer Ladder..."):
                res = bots["opt-7-final"].chat(st.session_state.sid, prompt)
                st.session_state.opt_total += res["cost_inr"]
                cur_ver = store.get_active_version(con, "reimbursement", default="1.0")

                tier = res["tier"]
                extra = (
                    f" · rule {res['rule_id']}"
                    if res.get("rule_id")
                    else (" · CACHE HIT" if res.get("cache_hit") else (" · BLOCKED" if res.get("blocked") else ""))
                )
                badge = (
                    f"**Policy v{cur_ver}** · **Tier {tier}** · `{res['model']}`{extra} · "
                    f"Turn all-in ₹{res['cost_inr']:.4f} · Tokens {res['in_tokens']}/{res['out_tokens']} · "
                    f"State: `{res.get('state_summary', '')}`"
                )

                if replay_baseline:
                    bres = bots["baseline-v1"].chat(st.session_state.sid + "-base", prompt)
                    st.session_state.base_total += bres["cost_inr"]
                    badge += f"  \n*Baseline ghost (`baseline-v1`): ₹{bres['cost_inr']:.4f} · Tokens {bres['in_tokens']}/{bres['out_tokens']}*"

                st.markdown(res["answer"])
                st.caption(badge)
                st.session_state.messages.append({"role": "assistant", "content": res["answer"], "badge": badge})

# ---------------- TAB 2: ADMIN / POLICY UPLOAD (W6 — STRICT SINGLE CURRENT VERSION IN DB) ----------------
with tab_admin:
    st.subheader("Upload New or Updated Policy Document (.pdf or .md)")
    st.info(
        "You can upload or re-upload as many times as needed. Each upload replaces all previous chunks & cache "
        "in Postgres + Redis so the databases contain **only the current active policy version** (while preserving "
        "`cost_log` audit history), auto-compiles Tier 0 JSON rules, and pre-warms Tier 1 FAQs."
    )

    c1, c2 = st.columns(2)
    domain = c1.text_input("HR Domain", value="reimbursement")
    version = c2.text_input("Policy Version Label (e.g., 1.1, 1.2, 2.0)", value="1.1")

    c3, c4 = st.columns(2)
    opt_compile_rules = c3.checkbox("Auto-compile Tier 0 JSON rules from uploaded file (1-time LLM call)", value=True)
    opt_prewarm_faqs = c4.checkbox("Auto-generate & pre-warm Tier 1 FAQ cache (1-time LLM call)", value=True)

    uploaded = st.file_uploader("Upload policy PDF or Markdown", type=["pdf", "md"])

    col_btn1, col_btn2 = st.columns([2, 1])
    if col_btn1.button("Digest & Activate New Policy", type="primary", disabled=uploaded is None):
        ddir = config.ROOT / "domains" / domain
        ddir.mkdir(parents=True, exist_ok=True)
        ext = Path(uploaded.name).suffix.lower()
        dest = ddir / f"policy_v{version}{ext}"
        dest.write_bytes(uploaded.getvalue())

        with st.spinner("Digesting policy (replacing DB chunks & cache, compiling rules, pre-warming FAQs)..."):
            result = digest_policy_upload(
                dest,
                domain=domain,
                version=version,
                compile_rules=opt_compile_rules,
                prewarm_faqs=opt_prewarm_faqs,
                con=con,
                rds=rds,
            )
        st.session_state.messages = []
        st.session_state.sid = f"ui-{uuid.uuid4().hex[:8]}"
        st.success(
            f"Activated **{domain} v{version}** from `{uploaded.name}`! "
            f"Chunks in DB: {result['embed']['chunks']} · "
            f"Rules compiled: {result['rules'].get('rules_count', 0)} · "
            f"FAQs pre-warmed: {result['faqs'].get('prewarmed', 0)} · "
            f"One-time ingestion cost: **₹{result['total_ingestion_cost_inr']:.5f}**"
        )
        with st.expander("Full Digestion Output"):
            st.json(result)

    if col_btn2.button("Restore Seeded Policy v1.0"):
        EntityAwareCache(con, rds).invalidate("reimbursement")
        store.clear_session_caches(rds)
        info = ingest_domain("reimbursement", con=con)
        prewarm_cache("reimbursement", info["version"], con=con, rds=rds)
        st.session_state.messages = []
        st.success("Restored seeded reimbursement policy v1.0 (chunks + cache reset).")
        st.rerun()

    st.divider()
    st.subheader("Current Active Policy in Databases (strictly single version per domain)")
    col_db1, col_db2 = st.columns(2)
    chunk_rows = con.execute(
        "SELECT domain, policy_version, COUNT(*) AS chunks FROM chunks GROUP BY domain, policy_version ORDER BY domain"
    ).fetchall()
    cache_rows = con.execute(
        "SELECT domain, policy_version, COUNT(*) AS cached_entries FROM cache GROUP BY domain, policy_version ORDER BY domain"
    ).fetchall()
    with col_db1:
        st.caption("Postgres `chunks` table")
        st.dataframe(pd.DataFrame(chunk_rows) if chunk_rows else pd.DataFrame(), use_container_width=True)
    with col_db2:
        st.caption("Postgres `cache` table")
        st.dataframe(pd.DataFrame(cache_rows) if cache_rows else pd.DataFrame(), use_container_width=True)

    # Human review & approve editor for active compiled rules
    cur_ver = store.get_active_version(con, domain, default="1.0")
    rules_path = config.ROOT / "domains" / domain / f"rules_v{cur_ver}.json"
    st.divider()
    st.subheader(f"Tier 0 Compiled Rules Review (`rules_v{cur_ver}.json`)")
    if rules_path.exists():
        raw_rules = st.text_area("Review / edit JSON rules before marking human-approved:", value=rules_path.read_text(encoding="utf-8"), height=280)
        if st.button("Validate & Save Reviewed Rules"):
            try:
                parsed = ReimbursementRuleSet.model_validate_json(raw_rules)
                parsed.reviewed_by = "admin (approved in UI)"
                rules_path.write_text(parsed.model_dump_json(indent=2), encoding="utf-8")
                st.success(f"Validated and saved `rules_v{cur_ver}.json` — Tier 0 hot-reloads automatically on the next turn!")
            except Exception as e:
                st.error(f"Schema validation failed: {e}")
    else:
        st.warning(f"No compiled rules file for `v{cur_ver}` — queries are safely served via Tier 1 Cache + Tier 2/3 RAG.")

# ---------------- TAB 3: LIVE COST & EVAL DASHBOARD ----------------
with tab_dash:
    st.subheader("Live Cost & Accuracy (reads Postgres `cost_log` & `eval_runs` — also in Grafana at :3000)")
    eval_rows = con.execute(
        "SELECT id, config_id, domain, policy_version, price_date, conversations, turns, "
        "ROUND((accuracy*100)::numeric, 1) AS acc_pct, "
        "ROUND((groundedness*100)::numeric, 1) AS grounded_pct, "
        "wrong_cache_hits, "
        "ROUND(((tier0_pct + tier1_pct)*100)::numeric, 1) AS t0_t1_pct, "
        "ROUND(cost_per_conv_inr::numeric, 4) AS all_in_conv_inr, "
        "ROUND(cost_per_correct_inr::numeric, 4) AS cost_per_correct_inr, gate_passed "
        "FROM eval_runs ORDER BY id DESC LIMIT 15"
    ).fetchall()
    if eval_rows:
        st.dataframe(pd.DataFrame(eval_rows), use_container_width=True)

    stage_rows = con.execute(
        "SELECT config_id, stage, COUNT(*) AS calls, SUM(in_tokens) AS in_tok, SUM(out_tokens) AS out_tok, "
        "ROUND(SUM(cost_inr)::numeric, 5) AS total_inr "
        "FROM cost_log GROUP BY config_id, stage ORDER BY config_id, total_inr DESC"
    ).fetchall()
    if stage_rows:
        st.subheader("All-in Cost Breakdown by Config & Stage")
        st.dataframe(pd.DataFrame(stage_rows), use_container_width=True)

    c_img1, c_img2, c_img3 = st.columns(3)
    for col, fname, title in [
        (c_img1, "pareto.png", "Pareto: Cost vs Accuracy"),
        (c_img2, "cost_vs_volume.png", "10k Load Simulation"),
        (c_img3, "breakeven.png", "Break-even Scale Curve"),
    ]:
        p = config.ROOT / "reports" / fname
        if p.exists():
            col.image(str(p), caption=title, use_container_width=True)
