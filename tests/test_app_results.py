import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from AI_Squat_Analysis.app import CRITERIA_UI, aggregate_criteria


class TestCriteriaAggregation(unittest.TestCase):

    def test_report_produces_all_eight_criteria(self):
        findings = [
            {"criterion": "Squat Depth (Hip Crease vs. Top of Patella)", "result": "Meets standard"},
            {"criterion": "Barbell Balance Over Midfoot", "result": "Does not meet standard"},
            {"criterion": "Torso / Back Angle Inclination", "result": "Meets standard"},
            {"criterion": "Hip Drive Initiation", "result": "Meets standard"},
            {"criterion": "Head and Eye Gaze Direction", "result": "Cannot assess"},
            {"criterion": "Stance Width and Toe Angle", "result": "Cannot assess"},
            {"criterion": "Knee Lateral Tracking (Knees Shoved Out)", "result": "Cannot assess"},
        ]

        aggregated = aggregate_criteria({"repetitions": [{"findings": findings}]})

        self.assertEqual(set(aggregated), {key for key, _ in CRITERIA_UI})
        self.assertEqual(aggregated["squat_depth"]["result"], "Meets standard")
        self.assertEqual(aggregated["bar_over_midfoot"]["result"], "Does not meet standard")
        self.assertEqual(aggregated["stance_width"]["result"], "Cannot assess")
        self.assertEqual(aggregated["toe_angle"]["result"], "Cannot assess")
        self.assertEqual(aggregated["knee_lateral_tracking"]["result"], "Cannot assess")

    def test_any_failed_repetition_fails_aggregated_criterion(self):
        report = {
            "repetitions": [
                {"findings": [
                    {"criterion": "Squat Depth", "result": "Meets standard"},
                ]},
                {"findings": [
                    {"criterion": "Squat Depth", "result": "Does not meet standard"},
                ]},
            ],
        }

        aggregated = aggregate_criteria(report)

        self.assertEqual(aggregated["squat_depth"]["result"], "Does not meet standard")

    def test_no_repetitions_returns_cannot_assess_for_every_criterion(self):
        aggregated = aggregate_criteria({"repetitions": []})

        self.assertEqual(len(aggregated), 8)
        self.assertTrue(
            all(item["result"] == "Cannot assess" for item in aggregated.values())
        )


if __name__ == "__main__":
    unittest.main()
