"""Gate 01 verification on the real stack: Postgres+pgvector, Redis, bge-small, and live LLM."""
import uuid

import pytest

from hrassist import store
from hrassist.baseline import BaselineAssistant
from hrassist.ingest import ingest_domain


@pytest.fixture(scope="module")
def stack():
    con = store.connect()
    rds = store.connect_redis()
    info = ingest_domain("reimbursement", con=con)
    bot = BaselineAssistant(con=con, rds=rds)
    yield con, rds, info, bot
    con.close()


def test_ingest_clauses(stack):
    _, _, info, _ = stack
    assert info["chunks"] >= 15


def test_answer_with_citation(stack):
    _, _, _, bot = stack
    sid = f"gate01-{uuid.uuid4().hex[:8]}"
    r = bot.chat(sid, "What is the hotel limit per night for L3 in a metro city?")
    assert "5,500" in r["answer"] or "5500" in r["answer"]
    assert "3.1" in r["answer"]


def test_multi_turn_followup_in_redis(stack):
    _, rds, _, bot = stack
    sid = f"gate01-{uuid.uuid4().hex[:8]}"
    bot.chat(sid, "What is the hotel limit for L3 in a metro city?")
    r = bot.chat(sid, "What about for L5?")
    assert "12,000" in r["answer"] or "12000" in r["answer"]
    assert "3.1" in r["answer"]
    hist = store.get_history(rds, sid, "baseline-v1")
    assert len(hist) == 4


def test_out_of_scope_refusal(stack):
    _, _, _, bot = stack
    sid = f"gate01-{uuid.uuid4().hex[:8]}"
    r = bot.chat(sid, "How many casual leave days do I get per year?")
    assert "contact hr" in r["answer"].lower()


def test_cost_log_every_stage(stack):
    con, _, _, bot = stack
    sid = f"gate01-{uuid.uuid4().hex[:8]}"
    bot.chat(sid, "Is alcohol reimbursed?")
    rows = con.execute("SELECT stage FROM cost_log WHERE session_id=%s", (sid,)).fetchall()
    stages = {row["stage"] for row in rows}
    assert {"embed", "retrieve", "context", "llm", "ingest_alloc", "infra_alloc"} <= stages
