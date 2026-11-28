import ast
import json
import unittest
from pathlib import Path


NOTEBOOK_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "AI_Squat_Analysis.ipynb"


class TestProjectNotebook(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        cls.code = "\n".join(
            "".join(cell.get("source", []))
            for cell in cls.notebook["cells"]
            if cell.get("cell_type") == "code"
        )

    def test_code_cells_parse(self):
        for index, cell in enumerate(self.notebook["cells"]):
            if cell.get("cell_type") == "code":
                ast.parse("".join(cell.get("source", [])), filename=f"notebook_cell_{index}")

    def test_notebook_uses_project_assessment_rules(self):
        self.assertIn(
            "from AI_Squat_Analysis.skill.assessment_rules import assess_repetition, load_standards",
            self.code,
        )
        self.assertNotIn("def assess_repetition(", self.code)
        self.assertNotIn("depth_min_drop_px", self.code)
        self.assertIn(
            "from AI_Squat_Analysis.app import CRITERIA_UI, aggregate_criteria, result_badge",
            self.code,
        )


if __name__ == "__main__":
    unittest.main()
