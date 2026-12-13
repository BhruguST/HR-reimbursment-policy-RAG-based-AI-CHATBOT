"""Focused offline regression tests for multi-city, multi-duration itinerary handling:
- Preserving ordered itinerary segments across turns (including grade-only follow-up "L1")
- Active-policy city alias parsing (e.g. Bombay -> Mumbai)
- Preventing single-city Tier 0 or cache shortcuts when repeating the full itinerary
- Never inventing spend amounts or unsupported reimbursement totals
- Handling long-stay consecutive-night approval rules dynamically from the active policy
- Properly resetting/updating itinerary on city, duration, grade, or topic changes
- Preserving existing single-city queries and follow-ups.
"""
import numpy as np

from hrassist import config
from hrassist.cache import EntityAwareCache, _has_dynamic_numbers
from hrassist.rules import LongStayRule, RulesEngine, extract_long_stay_rule_from_policy
from hrassist.state import (
    SessionState,
    build_contextual_query,
    extract_itinerary_segments,
    extract_slots_regex,
    make_assistant_brief,
)

THREE_CITY_Q = "Bombay 3 nights, then Bengaluru 10 nights, then Chennai 120 nights—is that possible?"


def test_three_city_itinerary_extraction_and_active_policy_aliases():
    segs = extract_itinerary_segments(THREE_CITY_Q, domain="reimbursement", version="1.0")
    assert len(segs) == 3
    assert [(s.city_name, s.city_tier, s.nights, s.raw_city) for s in segs] == [
        ("Mumbai", "metro", 3, "Bombay"),
        ("Bengaluru", "metro", 10, "Bengaluru"),
        ("Chennai", "metro", 120, "Chennai"),
    ]

    # Also supports "<N> nights in <city>" ordering with "and"
    alt = extract_itinerary_segments(
        "3 nights in Bombay, 10 nights in Bangalore and 120 nights in Madras",
        domain="reimbursement",
        version="1.0",
    )
    assert [(s.city_name, s.city_tier, s.nights) for s in alt] == [
        ("Mumbai", "metro", 3),
        ("Bengaluru", "metro", 10),
        ("Chennai", "metro", 120),
    ]


def test_three_city_question_then_l1_followup_then_repeat_v1_0():
    eng = RulesEngine("reimbursement", "1.0")
    s0 = SessionState(session_id="mc-1", domain="reimbursement", policy_version="1.0")

    # Turn 1: Three-city, three-duration question (no grade yet)
    s1, ok1 = extract_slots_regex(THREE_CITY_Q, s0)
    assert ok1 is True
    assert s1.category == "hotel"
    assert s1.is_multi_segment is True
    assert [(seg.city_name, seg.nights) for seg in s1.itinerary] == [
        ("Mumbai", 3),
        ("Bengaluru", 10),
        ("Chennai", 120),
    ]
    # Single-city shortcut slots must NOT be populated on multi-segment itinerary
    assert s1.city_name is None and s1.city_tier is None and s1.nights is None
    assert s1.amount is None

    m1 = eng.evaluate(THREE_CITY_Q, s1)
    assert m1 is not None and m1.rule_id == "R-MULTI-HOTEL"
    assert m1.source_clause == "3.1"
    for city in ("Mumbai", "Bombay", "Bengaluru", "Chennai"):
        assert city in m1.answer
    assert "3 nights" in m1.answer and "10 nights" in m1.answer and "120 nights" in m1.answer
    # Must apply long-stay approval rule and ask about consecutive nights + grade
    assert "10 consecutive nights" in m1.answer.lower()
    assert "department head approval" in m1.answer.lower()
    assert "consecutive" in m1.answer.lower()
    assert "grade" in m1.answer.lower()
    # Must NOT invent any spend amount or rupee figures before grade is known
    assert "Rs " not in m1.answer
    assert "you will be reimbursed" not in m1.answer.lower()
    assert "you bear" not in m1.answer.lower()

    # Turn 2: Follow-up containing ONLY "L1" -> must preserve ALL 3 segments!
    s2, ok2 = extract_slots_regex("L1", s1)
    assert ok2 is True
    assert s2.grade == "L1"
    assert s2.category == "hotel"
    assert s2.is_multi_segment is True
    assert [(seg.city_name, seg.nights) for seg in s2.itinerary] == [
        ("Mumbai", 3),
        ("Bengaluru", 10),
        ("Chennai", 120),
    ]
    assert s2.amount is None

    rq2 = build_contextual_query("L1", s2)
    assert "Mumbai" in rq2 and "Bengaluru" in rq2 and "Chennai" in rq2 and "L1" in rq2

    m2 = eng.evaluate("L1", s2)
    assert m2 is not None and m2.rule_id == "R-MULTI-HOTEL"
    for expected in ("Mumbai", "Bengaluru", "Chennai", "3,500", "10,500", "35,000", "420,000", "465,500", "Clause 3.1", "Clause 1.2"):
        assert expected in m2.answer
    assert "no hotel spend amount was provided" in m2.answer.lower()
    assert "you will be reimbursed" not in m2.answer.lower()
    assert "you bear" not in m2.answer.lower()

    # Turn 3: Repeating the complete question after "L1" -> NO single-city shortcut!
    s3, ok3 = extract_slots_regex(THREE_CITY_Q, s2)
    assert ok3 is True
    assert s3.grade == "L1"
    assert s3.is_multi_segment is True
    assert [(seg.city_name, seg.nights) for seg in s3.itinerary] == [
        ("Mumbai", 3),
        ("Bengaluru", 10),
        ("Chennai", 120),
    ]
    assert s3.amount is None

    m3 = eng.evaluate(THREE_CITY_Q, s3)
    assert m3 is not None and m3.rule_id == "R-MULTI-HOTEL"
    assert "Mumbai" in m3.answer and "Bengaluru" in m3.answer and "Chennai" in m3.answer
    assert "120 nights" in m3.answer and "3,500" in m3.answer
    assert "you will be reimbursed" not in m3.answer.lower()


def test_stale_amount_never_leaks_into_itinerary():
    eng = RulesEngine("reimbursement", "1.0")
    # Prior turn had an explicit Rs 40,000 approval amount
    s0 = SessionState(session_id="mc-amt", domain="reimbursement", policy_version="1.0")
    s1, _ = extract_slots_regex("Who approves a claim of Rs 40,000?", s0)
    assert s1.amount == 40000.0

    # User starts a 3-city itinerary with NO spend amount -> stale Rs 40,000 MUST be cleared
    s2, _ = extract_slots_regex(THREE_CITY_Q, s1)
    assert s2.amount is None
    assert s2.is_multi_segment is True

    s3, _ = extract_slots_regex("L1", s2)
    assert s3.amount is None
    m3 = eng.evaluate("L1", s3)
    assert m3 is not None
    assert "40,000" not in m3.answer
    assert "you will be reimbursed" not in m3.answer.lower()


def test_long_stay_approval_uses_active_policy_not_hardcoded():
    # Active v1.0 policy: "Hotel stays longer than 10 consecutive nights need department head approval."
    ls_v10 = extract_long_stay_rule_from_policy("reimbursement", "1.0")
    assert ls_v10 is not None
    assert ls_v10.max_consecutive_nights_without_approval == 10
    assert ls_v10.approver.lower() == "department head"
    assert ls_v10.prior_approval is False
    assert ls_v10.source_clause == "3.1"

    # Active v1.1 policy (if present): L1 Metro is Rs 4,500 (NOT hardcoded 3,500) and requires PRIOR department head approval
    if (config.ROOT / "domains" / "reimbursement" / "rules_v1.1.json").exists():
        ls_v11 = extract_long_stay_rule_from_policy("reimbursement", "1.1")
        assert ls_v11 is not None and ls_v11.prior_approval is True
        eng11 = RulesEngine("reimbursement", "1.1")
        s0 = SessionState(session_id="mc-v11", domain="reimbursement", policy_version="1.1")
        s1, _ = extract_slots_regex(THREE_CITY_Q, s0)
        s2, _ = extract_slots_regex("L1", s1)
        m2 = eng11.evaluate("L1", s2)
        assert m2 is not None
        assert "Rs 4,500/night" in m2.answer and "Rs 3,500" not in m2.answer
        assert "Rs 13,500" in m2.answer and "Rs 598,500" in m2.answer
        assert "prior department head approval" in m2.answer.lower()

    # Custom long-stay threshold on engine (e.g. > 14 consecutive nights, prior VP Finance approval)
    eng_custom = RulesEngine("reimbursement", "1.0")
    eng_custom._long_stay = LongStayRule(
        max_consecutive_nights_without_approval=14,
        approver="VP Finance",
        prior_approval=True,
        source_clause="3.4",
    )
    s0 = SessionState(session_id="mc-custom", domain="reimbursement", policy_version="1.0")
    s1, _ = extract_slots_regex(THREE_CITY_Q, s0)
    s2, _ = extract_slots_regex("L1", s1)
    m = eng_custom.evaluate("L1", s2)
    assert m is not None
    assert "14 consecutive nights" in m.answer
    assert "prior VP Finance approval" in m.answer
    assert "Clause 3.4" in m.answer

    # Consecutive vs non-consecutive clarification follow-ups preserve itinerary and update conclusion
    s_cons, _ = extract_slots_regex("Yes, they are consecutive", s2)
    assert s_cons.consecutive_stays is True
    assert len(s_cons.itinerary) == 3
    m_cons = eng_custom.evaluate("Yes, they are consecutive", s_cons)
    assert m_cons is not None and "133 consecutive nights" in m_cons.answer

    s_sep, _ = extract_slots_regex("No, separate trips", s2)
    assert s_sep.consecutive_stays is False
    assert len(s_sep.itinerary) == 3
    m_sep = eng_custom.evaluate("No, separate trips", s_sep)
    assert m_sep is not None and "separate non-consecutive trips" in m_sep.answer.lower()


def test_itinerary_update_reset_and_cache_safety():
    eng = RulesEngine("reimbursement", "1.0")
    s0 = SessionState(session_id="mc-rst", domain="reimbursement", policy_version="1.0")
    s1, _ = extract_slots_regex(THREE_CITY_Q, s0)
    s2, _ = extract_slots_regex("L1", s1)

    # 1. Updating one stop's duration keeps the other stops intact
    s_mod, _ = extract_slots_regex("What if Chennai is only 8 nights?", s2)
    assert [(seg.city_name, seg.nights) for seg in s_mod.itinerary] == [
        ("Mumbai", 3),
        ("Bengaluru", 10),
        ("Chennai", 8),
    ]

    # 2. Switching to a single city replaces the multi-city itinerary cleanly
    s_single, _ = extract_slots_regex("What is the hotel limit for Pune for 2 nights?", s2)
    assert s_single.itinerary == []
    assert s_single.city_name == "Pune" and s_single.city_tier == "tier2" and s_single.nights == 2
    m_single = eng.evaluate("What is the hotel limit for Pune for 2 nights?", s_single)
    assert m_single is not None and "Pune" in m_single.answer and "2,500" in m_single.answer

    # 3. Switching topic clears itinerary
    s_topic, _ = extract_slots_regex("What is the claim submission deadline?", s2)
    assert s_topic.itinerary == [] and s_topic.category == "deadline"

    # 4. Cache MUST refuse both lookup and put for multi-segment states (no single-city reuse)
    assert _has_dynamic_numbers(s2) is True
    cache = EntityAwareCache(con=None, rds=None)  # must short-circuit before touching DB/Redis
    dummy_vec = np.zeros(384, dtype=np.float32)
    assert cache.lookup(THREE_CITY_Q, dummy_vec, s2) is None
    assert cache.put(THREE_CITY_Q, dummy_vec, s2, "Mumbai only Rs 3,500", "3.1") is False


def test_unrecognized_or_international_stop_not_duplicated_and_escalates():
    """Regression test: 'chennai 2 nights and 2 nights USA' must NOT duplicate Chennai onto USA."""
    eng = RulesEngine("reimbursement", "1.0")
    s0 = SessionState(session_id="mc-usa", domain="reimbursement", policy_version="1.0")

    q = "chennai 2 nights and 2 nights USA"
    s1, ok1 = extract_slots_regex(q, s0)
    assert ok1 is True
    assert s1.is_multi_segment is True
    assert len(s1.itinerary) == 2
    assert (s1.itinerary[0].city_name, s1.itinerary[0].city_tier, s1.itinerary[0].nights) == ("Chennai", "metro", 2)
    assert (s1.itinerary[1].city_name, s1.itinerary[1].city_tier, s1.itinerary[1].nights, s1.itinerary[1].raw_city) == (
        None,
        None,
        2,
        "USA",
    )
    assert "USA (unclassified location): 2 nights" in s1.summary
    # Tier 0 must escalate to RAG LLM rather than guessing a domestic tier for USA
    assert eng.evaluate(q, s1) is None

    # Reverse ordering also preserves left-to-right stop order
    segs_rev = extract_itinerary_segments("2 nights London and 3 nights Mumbai", domain="reimbursement", version="1.0")
    assert len(segs_rev) == 2
    assert (segs_rev[0].raw_city, segs_rev[0].city_tier, segs_rev[0].nights) == ("London", None, 2)
    assert (segs_rev[1].city_name, segs_rev[1].city_tier, segs_rev[1].nights) == ("Mumbai", "metro", 3)

    # Same single known city with multiple durations (no unknown place) still stays on that city
    segs_same = extract_itinerary_segments("Mumbai: 3 nights, then 8 nights", domain="reimbursement", version="1.0")
    assert [(s.city_name, s.nights) for s in segs_same] == [("Mumbai", 3), ("Mumbai", 8)]

    # Short domestic multi-city stay (<= 10 total nights) renders clean numbered list without redundant clarification
    s_dom, _ = extract_slots_regex("chennai 2 nights and pune 2 nights", s0)
    m_dom = eng.evaluate("chennai 2 nights and pune 2 nights", s_dom)
    assert m_dom is not None
    assert "- 1." not in m_dom.answer
    assert "1. **Chennai**" in m_dom.answer and "2. **Pune**" in m_dom.answer
    assert "clarification needed" not in m_dom.answer.lower()
    assert "within the 10-consecutive-night limit" in m_dom.answer.lower()


def test_plus_separator_days_and_either_or_multiturn_preservation():
    """Regression test for '10 day chennai + 10 day mumbai for l5' -> 'so i can chose either bw chennai or mumbai right?'"""
    eng = RulesEngine("reimbursement", "1.0")
    s0 = SessionState(session_id="mc-either", domain="reimbursement", policy_version="1.0")

    s1, ok1 = extract_slots_regex("10 day chennai + 10 day mumbai for l5", s0)
    assert ok1 is True
    assert s1.grade == "L5"
    assert [(seg.city_name, seg.nights, seg.duration_unit) for seg in s1.itinerary] == [
        ("Chennai", 10, "days"),
        ("Mumbai", 10, "days"),
    ]
    # Multi-day trips escalate to RAG so both hotel & meal allowances are covered
    assert eng.evaluate("10 day chennai + 10 day mumbai for l5", s1) is None

    # Turn 2 refers back to Chennai/Mumbai without repeating 10 days or L5 -> must preserve BOTH!
    s2, ok2 = extract_slots_regex("so i can chose either bw chennai or mumbai right .... ?", s1)
    assert ok2 is True
    assert s2.grade == "L5"
    assert [(seg.city_name, seg.nights, seg.duration_unit) for seg in s2.itinerary] == [
        ("Chennai", 10, "days"),
        ("Mumbai", 10, "days"),
    ]
    assert eng.evaluate("so i can chose either bw chennai or mumbai right .... ?", s2) is None

    # Single unrecognized/international destination ("okay usa 10 days") also flags unclassified location
    s_usa, ok_usa = extract_slots_regex("okay usa 10 days", s0)
    assert ok_usa is True
    assert s_usa.city_name == "Usa" or (s_usa.city_name and s_usa.city_name.upper() == "USA")
    assert s_usa.city_tier is None and s_usa.days == 10
    assert "unclassified" in s_usa.summary.lower()
    assert eng.evaluate("okay usa 10 days", s_usa) is None

    # Compact 1-turn brief strips markdown tables cleanly without transcript bloat
    brief = make_assistant_brief("| Item | Cap |\n|---|---|\n| **Hotel** | ₹14,000 |\nConsecutive-night rule >10 nights.")
    assert "---" not in brief and "**" not in brief and "14,000" in brief and len(brief) <= 240
