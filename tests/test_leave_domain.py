"""Step 12 Regression Test: Adding the plug-in `leave` domain pack requires zero engine changes
and leaves existing `reimbursement` accuracy, retrieval, and marginal cost completely unchanged.
"""
import uuid

from hrassist import store
from hrassist.assistant import CONFIGS, OptimisedAssistant
from hrassist.domain_router import DomainClassifier
from hrassist.ingest import ingest_domain


def test_leave_domain_pack_and_reimbursement_regression():
    con = store.connect()
    rds = store.connect_redis()
    try:
        # Ingest both domain packs (each isolated by `domain` metadata filter in Postgres)
        reimb_info = ingest_domain("reimbursement", con=con)
        leave_info = ingest_domain("leave", con=con)
        assert reimb_info["chunks"] >= 15
        assert leave_info["chunks"] >= 6

        # 1. Domain classifier accurately separates reimbursement, leave, and cross-domain queries
        clf = DomainClassifier()
        r1 = clf.classify("What is the hotel limit for L3 in Mumbai?")
        assert r1.domain == "reimbursement" and not r1.multi_domain

        r2 = clf.classify("How many casual leave days do I get per year?")
        assert r2.domain == "leave" and not r2.multi_domain

        r3 = clf.classify("I travelled for work during my approved casual leave, can I claim the hotel?")
        assert r3.multi_domain is True and set(r3.candidate_domains) == {"reimbursement", "leave"}

        # 2. Existing reimbursement query stays identical (Tier 0, Rs 5,500, Clause 3.1, 0 LLM tokens)
        bot_reimb = OptimisedAssistant(CONFIGS["opt-6-full"], con=con, rds=rds, domain="reimbursement", version="1.0")
        ans_reimb = bot_reimb.chat(f"reg-{uuid.uuid4().hex[:6]}", "What is the hotel limit for L3 in a metro city?")
        assert ans_reimb["tier"] == 0
        assert "5,500" in ans_reimb["answer"] and "3.1" in ans_reimb["answer"]
        assert ans_reimb["in_tokens"] == 0

        # 3. Leave domain answers grounded in leave policy v1.0 with zero engine changes!
        bot_leave = OptimisedAssistant(CONFIGS["opt-6-full"], con=con, rds=rds, domain="leave", version="1.0")
        ans_leave = bot_leave.chat(f"lv-{uuid.uuid4().hex[:6]}", "How many days of casual leave do employees get per year?")
        assert "8" in ans_leave["answer"] and "2.1" in ans_leave["answer"]
    finally:
        store.clear_domain_chunks(con, "leave")
        con.execute("DELETE FROM domain_versions WHERE domain='leave'")
        con.commit()
        con.close()
