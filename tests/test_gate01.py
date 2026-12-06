import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ["LLM_MODE"] = "mock"
os.environ["DB_PATH"] = str(Path(tempfile.mkdtemp()) / "t.db")

from hrassist import store  # noqa: E402
from hrassist.baseline import BaselineAssistant  # noqa: E402
from hrassist.ingest import ingest_domain, parse_policy  # noqa: E402


class Gate01(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.con = store.connect()
        cls.info = ingest_domain(con=cls.con)
        cls.bot = BaselineAssistant(cls.con)

    def test_ingest_clauses(self):
        self.assertGreaterEqual(self.info["chunks"], 15)

    def test_answer_with_citation(self):
        r = self.bot.chat("a", "What is the hotel limit per night for L3 in a metro city?")
        self.assertIn("5,500", r["answer"])
        self.assertIn("Clause 3.1", r["answer"])

    def test_multi_turn_followup(self):
        self.bot.chat("b", "What is the claim submission deadline?")
        r = self.bot.chat("b", "What about claims after 60 days?")
        self.assertIn("Clause 7.1", r["answer"])

    def test_out_of_scope(self):
        r = self.bot.chat("c", "How many casual leave days do I get?")
        self.assertIn("contact HR", r["answer"])

    def test_cost_rows_every_stage(self):
        self.bot.chat("d", "Is alcohol reimbursed?")
        stages = {r["stage"] for r in self.con.execute("SELECT stage FROM cost_log WHERE session_id='d'")}
        self.assertTrue({"embed", "retrieve", "context", "llm"} <= stages)


if __name__ == "__main__":
    unittest.main()
