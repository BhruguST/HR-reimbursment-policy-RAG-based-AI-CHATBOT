"""Live integration tests for Steps 4–8 (Answer Ladder):
- Tier 0 rules engine with top-1 pgvector clause verification
- Tier 1 entity-aware semantic cache + ZERO wrong hits on the collision set (L3 vs L5, tier2 vs other)
- Policy version invalidation
- Tier 2/3 routing and out-of-scope refusal.
"""
import uuid

import pytest

from hrassist import store
from hrassist.assistant import CONFIGS, OptimisedAssistant
from hrassist.cache import EntityAwareCache, prewarm_cache
from hrassist.embed import get_embedder
from hrassist.ingest import ingest_domain
from hrassist.state import SessionState


@pytest.fixture(scope="module")
def ladder_stack():
    con = store.connect()
    rds = store.connect_redis()
    ingest_domain("reimbursement", con=con)
    prewarm_cache("reimbursement", "1.0", con=con, rds=rds)
    bot = OptimisedAssistant(CONFIGS["opt-5-router"], con=con, rds=rds)
    yield con, rds, bot
    con.close()


def test_tier0_rules_with_clause_verification(ladder_stack):
    _, _, bot = ladder_stack
    sid = f"lad-{uuid.uuid4().hex[:8]}"
    r = bot.chat(sid, "What is the hotel limit per night for an L3 in a metro city?")
    assert r["tier"] == 0
    assert "5,500" in r["answer"]
    assert "3.1" in r["answer"]
    assert r["in_tokens"] == 0


def test_tier1_prewarmed_cache_hit(ladder_stack):
    _, _, bot = ladder_stack
    sid = f"lad-{uuid.uuid4().hex[:8]}"
    r = bot.chat(sid, "Is alcohol reimbursed?")
    assert r["tier"] == 1
    assert r["cache_hit"] is True
    assert "never" in r["answer"].lower()
    assert "4.1" in r["answer"]


def test_cache_collision_zero_wrong_hits(ladder_stack):
    """Critical Gate 03 test: near-identical text with different slots MUST NOT collide."""
    con, rds, _ = ladder_stack
    emb = get_embedder()
    cache = EntityAwareCache(con, rds)

    # Seed an L3 metro entry directly in cache
    q_l3 = "Hotel limit per night for L3 in a metro city?"
    v_l3 = emb.embed([q_l3])[0]
    st_l3 = SessionState(session_id="col", grade="L3", category="hotel", city_tier="metro")
    cache.put(q_l3, v_l3, st_l3, "Rs 5,500 per night (Clause 3.1)", "3.1")

    # Query with L5 (near-identical text!) -> MUST MISS
    q_l5 = "Hotel limit per night for L5 in a metro city?"
    v_l5 = emb.embed([q_l5])[0]
    st_l5 = SessionState(session_id="col", grade="L5", category="hotel", city_tier="metro")
    assert cache.lookup(q_l5, v_l5, st_l5) is None

    # Query with L3 in tier2 -> MUST MISS
    q_t2 = "Hotel limit per night for L3 in a tier-2 city?"
    v_t2 = emb.embed([q_t2])[0]
    st_t2 = SessionState(session_id="col", grade="L3", category="hotel", city_tier="tier2")
    assert cache.lookup(q_t2, v_t2, st_t2) is None

    # Query with L3 in metro on bumped policy_version 1.1 -> MUST MISS
    st_v11 = SessionState(session_id="col", policy_version="1.1", grade="L3", category="hotel", city_tier="metro")
    assert cache.lookup(q_l3, v_l3, st_v11) is None

    # Query with L3 in metro on matching version 1.0 -> MUST HIT
    hit = cache.lookup(q_l3, v_l3, st_l3)
    assert hit is not None and "5,500" in hit["answer"]


def test_multi_turn_followup_state_no_transcript(ladder_stack):
    _, _, bot = ladder_stack
    sid = f"lad-{uuid.uuid4().hex[:8]}"
    r1 = bot.chat(sid, "I am L3 and travelling to Bengaluru for 2 nights. What is my hotel cap?")
    assert "5,500" in r1["answer"] and r1["tier"] == 0

    r2 = bot.chat(sid, "What is the total for the stay?")
    assert "11,000" in r2["answer"] and r2["tier"] == 0

    r3 = bot.chat(sid, "Will I get meals too?")
    assert "1,200" in r3["answer"] and r3["tier"] == 0


def test_oos_refusal_cheap(ladder_stack):
    _, _, bot = ladder_stack
    sid = f"lad-{uuid.uuid4().hex[:8]}"
    r = bot.chat(sid, "What is the relocation allowance when I move to another city?")
    assert "contact hr" in r["answer"].lower()
    assert r["tier"] <= 2
