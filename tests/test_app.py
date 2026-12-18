import unittest
from pathlib import Path

from app import compare_texts, extract_pdf_text, find_skills, SKILL_BANK


ROOT = Path(__file__).resolve().parents[1]


class MatcherTests(unittest.TestCase):
    def test_pdf_extraction_reads_sample(self):
        text = extract_pdf_text((ROOT / "sample_resume.pdf").read_bytes())
        self.assertIn("Python", text)
        self.assertIn("Data Analyst", text)

    def test_skill_detection_uses_phrases(self):
        found = find_skills("Built models with Python and scikit-learn.", SKILL_BANK)
        self.assertIn("Python", found)
        self.assertIn("Scikit-learn", found)

    def test_comparison_reports_overlap_and_missing(self):
        score, matched, missing, resume_skills = compare_texts(
            "Python SQL Pandas", "Python SQL Pandas Tableau", SKILL_BANK
        )
        self.assertGreater(score, 0)
        self.assertIn("Python", matched)
        self.assertIn("Tableau", missing)
        self.assertIn("Pandas", resume_skills)

    def test_empty_texts_have_zero_similarity(self):
        score, matched, missing, skills = compare_texts(" ", " ", SKILL_BANK)
        self.assertEqual(score, 0)
        self.assertEqual(matched, [])
        self.assertEqual(missing, [])
        self.assertEqual(skills, [])


if __name__ == "__main__":
    unittest.main()
