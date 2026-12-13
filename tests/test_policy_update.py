"""End-to-end live test for W6 Policy Update (arbitrary PDF upload + repeated re-upload):
1. Creates a real v1.1 PDF with changed limits (L3 Metro Rs 5,500 -> 7,200; deadline 30 -> 45 days)
   and a brand-new Clause 10.1 (WFH broadband Rs 1,500/month).
2. Digests the PDF via digest_policy_upload().
3. Verifies Postgres `chunks` and `cache` contain ONLY v1.1 (no stale v1.0 entries).
4. Verifies an already-running OptimisedAssistant(version='auto') hot-reloads to v1.1 and returns
   Rs 7,200 (Tier 0), 45 days (Tier 0), and Rs 1,500 (Clause 10.1 via RAG/Cache).
5. Re-uploads a second PDF under the SAME version '1.1' (changing L3 Metro to Rs 8,400) and verifies
   zero duplicate chunks + instant mtime hot-reload to Rs 8,400.
6. Restores seeded v1.0 cleanly in teardown.
"""
import uuid
from pathlib import Path

import pymupdf
import pytest

from hrassist import config, store
from hrassist.assistant import CONFIGS, OptimisedAssistant
from hrassist.cache import EntityAwareCache, prewarm_cache
from hrassist.ingest import digest_policy_upload, ingest_domain


def _make_pdf(path: Path, text: str):
    doc = pymupdf.open()
    page = doc.new_page()
    rect = pymupdf.Rect(50, 50, 545, 790)
    page.insert_textbox(rect, text, fontsize=10)
    doc.save(path)
    doc.close()


POLICY_V11_TEXT = """Employee Expense Reimbursement Policy (Version 1.1)

1.1 Purpose and scope
This policy covers permanent employees L1 to L5 for travel, hotel, meals, and work from home broadband.

3.1 Hotel stay limits
Hotel reimbursement is capped per night including taxes:
- L1 and L2: Metro Rs 4,500; Tier-2 Rs 3,000; Other Rs 2,500.
- L3: Metro Rs 7,200; Tier-2 Rs 5,000; Other Rs 3,800.
- L4: Metro Rs 10,000; Tier-2 Rs 7,500; Other Rs 5,500.
- L5: Metro Rs 15,000; Tier-2 Rs 11,000; Other Rs 8,000.

4.1 Meals
Daily meal allowance in Metro cities: L1 and L2 Rs 1,000; L3 Rs 1,500; L4 Rs 2,200; L5 Rs 3,000.
In Tier-2 and Other cities the allowance is 80 percent of the Metro amount. Alcohol is never reimbursed.

7.1 Claim submission deadline
All claims must be submitted within 45 calendar days of the trip end date.
Claims submitted after 45 days and up to 90 days need department head approval with a reason.
Claims submitted after 90 days are not reimbursed.

10.1 Work from home broadband
Permanent employees may claim up to Rs 1,500 per month for home broadband internet with a valid ISP bill.
"""


def test_pdf_upload_and_reupload_replaces_db_and_hot_reloads(tmp_path):
    con = store.connect()
    rds = store.connect_redis()
    ddir = config.ROOT / "domains" / "reimbursement"
    artifacts = [ddir / "rules_v1.1.json", ddir / "faq_v1.1.json"]

    try:
        # Start on seeded v1.0 and create a live bot BEFORE uploading v1.1
        ingest_domain("reimbursement", con=con)
        prewarm_cache("reimbursement", "1.0", con=con, rds=rds)
        bot = OptimisedAssistant(CONFIGS["opt-6-full"], con=con, rds=rds, version="auto")

        r0 = bot.chat(f"upd-{uuid.uuid4().hex[:6]}", "What is the hotel limit for L3 in a metro city?")
        assert "5,500" in r0["answer"]

        # Upload v1.1 PDF
        pdf1 = tmp_path / "policy_v1.1.pdf"
        _make_pdf(pdf1, POLICY_V11_TEXT)
        res1 = digest_policy_upload(pdf1, domain="reimbursement", version="1.1", compile_rules=True, prewarm_faqs=True, con=con, rds=rds)

        assert res1["active_version"] == "1.1"
        assert res1["embed"]["chunks"] >= 5
        assert res1["rules"]["compiled"] is True

        # Database must contain ONLY version 1.1 in chunks AND cache!
        chunk_vers = {r["policy_version"] for r in con.execute("SELECT DISTINCT policy_version FROM chunks WHERE domain='reimbursement'")}
        cache_vers = {r["policy_version"] for r in con.execute("SELECT DISTINCT policy_version FROM cache WHERE domain='reimbursement'")}
        assert chunk_vers == {"1.1"}
        assert cache_vers <= {"1.1"}

        # Existing bot instance hot-reloads to v1.1 automatically
        r_hotel = bot.chat(f"upd-{uuid.uuid4().hex[:6]}", "What is the hotel limit for L3 in a metro city?")
        assert "7,200" in r_hotel["answer"] and "5,500" not in r_hotel["answer"]
        assert r_hotel["tier"] == 0

        r_dead = bot.chat(f"upd-{uuid.uuid4().hex[:6]}", "What is the claim submission deadline?")
        assert "45" in r_dead["answer"]
        assert r_dead["tier"] == 0

        r_new = bot.chat(f"upd-{uuid.uuid4().hex[:6]}", "Can I claim work from home broadband expenses?")
        assert "1,500" in r_new["answer"]
        assert "10.1" in r_new["answer"]

        # Re-upload SAME version '1.1' with L3 Metro updated to Rs 8,400
        pdf2 = tmp_path / "policy_v1.1_rev2.pdf"
        _make_pdf(pdf2, POLICY_V11_TEXT.replace("Rs 7,200", "Rs 8,400"))
        res2 = digest_policy_upload(pdf2, domain="reimbursement", version="1.1", compile_rules=True, prewarm_faqs=False, con=con, rds=rds)
        assert res2["rules"]["compiled"] is True, res2["rules"]

        # No duplicate chunks on re-upload
        chunk_count = con.execute("SELECT COUNT(*) AS c FROM chunks WHERE domain='reimbursement'").fetchone()["c"]
        assert chunk_count == res2["embed"]["chunks"]

        # Hot-reloads via mtime and answers Rs 8,400 (NOT 7,200!)
        r_reup = bot.chat(f"upd-{uuid.uuid4().hex[:6]}", "What is the hotel limit for L3 in a metro city?")
        assert "8,400" in r_reup["answer"] and "7,200" not in r_reup["answer"]
        assert r_reup["tier"] == 0

    finally:
        # Cleanly restore seeded v1.0 & remove temporary v1.1 artifacts
        for p in artifacts:
            if p.exists():
                p.unlink()
        EntityAwareCache(con, rds).invalidate("reimbursement")
        store.clear_session_caches(rds)
        ingest_domain("reimbursement", con=con)
        prewarm_cache("reimbursement", "1.0", con=con, rds=rds)
        con.close()
