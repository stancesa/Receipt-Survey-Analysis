import tempfile
import unittest
from pathlib import Path

from app.knowledge_base import add_merchant_rule, add_survey_fact, lookup_context


class TestKnowledgeBase(unittest.TestCase):
    def test_returns_relevant_merchant_facts_only(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "knowledge.sqlite3"
            add_merchant_rule("Fortinos", "PCO", "PC Optimum", "Loyalty program", db_path)
            add_survey_fact("Fortinos", "cleanliness", "Store was renovated recently", db_path)
            add_survey_fact("Other", "cleanliness", "Must not leak across merchants", db_path)

            facts = lookup_context("Fortinos", ["Was the store clean?"], path=db_path)

            self.assertTrue(any("renovated" in fact for fact in facts))
            self.assertFalse(any("leak" in fact for fact in facts))

