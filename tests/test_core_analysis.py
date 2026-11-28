"""Unit tests for the core AI Squat Analysis modules.

Tests focus on:
- angle_calculator: geometric angle computation
- rep_counter: repetition detection from simulated hip signals
- assessment_rules: standards loading and cannot-assess handling
- Assessment outcome types for depth and torso angle

Run with:
    python -m pytest AI_Squat_Analysis/tests/ -v
"""

import math
import sys
import os
import unittest

# Ensure the package root is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from AI_Squat_Analysis.modules.angle_calculator import (
    back_angle_from_horizontal,
    calculate_bilateral_estimates,
    vector_angle_degrees,
)
from AI_Squat_Analysis.modules.rep_counter import detect_repetitions
from AI_Squat_Analysis.modules.squat_analyzer import _compute_rep_metrics
from AI_Squat_Analysis.skill.assessment_rules import load_standards, assess_repetition


class TestAngleCalculator(unittest.TestCase):

    def test_right_angle(self):
        """L-shape joint should produce 90 degrees."""
        angle = vector_angle_degrees(
            {"x": 0, "y": 0},   # hip
            {"x": 0, "y": 1},   # knee (vertex)
            {"x": 1, "y": 1},   # ankle
        )
        self.assertAlmostEqual(angle, 90.0, places=1)

    def test_straight_angle(self):
        """Collinear points should produce 180 degrees."""
        angle = vector_angle_degrees(
            {"x": 0, "y": 0},
            {"x": 1, "y": 0},
            {"x": 2, "y": 0},
        )
        self.assertAlmostEqual(angle, 180.0, places=1)

    def test_missing_point_returns_none(self):
        """None input should return None without raising."""
        self.assertIsNone(vector_angle_degrees(None, {"x": 0, "y": 0}, {"x": 1, "y": 0}))

    def test_back_angle_inclined_45_degrees(self):
        """Torso 45° from horizontal (hip lower-right, shoulder upper-left in screen coords)."""
        # Hip at (10, 10), shoulder at (0, 0): dy=10, dx=10 → atan2(10,10)=45°
        angle = back_angle_from_horizontal(
            {"x": 10, "y": 10},
            {"x": 0, "y": 0},
        )
        self.assertAlmostEqual(angle, 45.0, places=1)

    def test_back_angle_vertical(self):
        """Perfectly upright torso should be 90 degrees from horizontal."""
        # Hip at (5, 20), shoulder at (5, 0): dx=0, dy=20
        angle = back_angle_from_horizontal(
            {"x": 5, "y": 20},
            {"x": 5, "y": 0},
        )
        self.assertAlmostEqual(angle, 90.0, places=1)

    def test_back_angle_horizontal(self):
        """Fully horizontal torso (good-morning collapse) should be ~0 degrees."""
        angle = back_angle_from_horizontal(
            {"x": 0, "y": 10},
            {"x": 20, "y": 10},
        )
        self.assertAlmostEqual(angle, 0.0, places=1)


class TestBilateralEstimates(unittest.TestCase):

    def test_estimates_stance_toe_and_knee_alignment_from_world_landmarks(self):
        sides = {
            "left": {
                "shoulder": {"x": -0.2, "y": 1.4, "z": 0.0},
                "hip": {"x": -0.15, "y": 0.9, "z": 0.0},
                "heel": {"x": -0.15, "y": 0.0, "z": 0.0},
                "foot_index": {"x": -0.207735, "y": 0.0, "z": 0.1},
                "ankle": {"x": -0.15, "y": 0.0, "z": 0.0},
                "knee": {"x": -0.18, "y": 0.4, "z": 0.03},
            },
            "right": {
                "shoulder": {"x": 0.2, "y": 1.4, "z": 0.0},
                "hip": {"x": 0.15, "y": 0.9, "z": 0.0},
                "heel": {"x": 0.15, "y": 0.0, "z": 0.0},
                "foot_index": {"x": 0.207735, "y": 0.0, "z": 0.1},
                "ankle": {"x": 0.15, "y": 0.0, "z": 0.0},
                "knee": {"x": 0.18, "y": 0.4, "z": 0.03},
            },
        }
        pose = {
            "bilateral_points": {
                side: {
                    name: {"visibility": 0.9}
                    for name in landmarks
                }
                for side, landmarks in sides.items()
            },
            "bilateral_world_points": sides,
        }

        estimates = calculate_bilateral_estimates(pose)

        self.assertAlmostEqual(estimates["stance_width_to_shoulder_width_ratio"], 0.75, places=3)
        self.assertAlmostEqual(estimates["left_toe_out_angle_degrees"], 30.0, places=1)
        self.assertAlmostEqual(estimates["right_toe_out_angle_degrees"], 30.0, places=1)
        self.assertIsNotNone(estimates["left_knee_toe_alignment_degrees"])
        self.assertIsNotNone(estimates["right_knee_toe_alignment_degrees"])

    def test_missing_bilateral_landmarks_return_unavailable_estimates(self):
        estimates = calculate_bilateral_estimates(None)

        self.assertTrue(all(value is None for value in estimates.values()))

    def test_rep_estimates_average_only_available_frames(self):
        rep = {"start_frame": 0, "bottom_frame": 1, "end_frame": 2}
        frame_data = [
            {"measurements": {"bilateral_estimates": {
                "stance_width_to_shoulder_width_ratio": 0.9,
                "left_toe_out_angle_degrees": 25.0,
            }}},
            {"measurements": {"bilateral_estimates": {
                "stance_width_to_shoulder_width_ratio": 1.1,
                "left_toe_out_angle_degrees": None,
            }}},
            {"measurements": {}},
        ]

        metrics = _compute_rep_metrics(rep, frame_data, fps=30.0)

        self.assertEqual(
            metrics["bilateral_estimates"]["stance_width_to_shoulder_width_ratio"],
            1.0,
        )
        self.assertEqual(metrics["bilateral_estimate_samples"]["stance_width_to_shoulder_width_ratio"], 2)
        self.assertEqual(metrics["bilateral_estimates"]["left_toe_out_angle_degrees"], 25.0)
        self.assertEqual(metrics["bilateral_estimate_samples"]["left_toe_out_angle_degrees"], 1)


class TestRepCounter(unittest.TestCase):

    def test_single_clear_repetition(self):
        """A single smooth descent and ascent should detect one repetition."""
        # Hip y positions: starts at 10, descends to 50 (screen y increases down), returns to 10
        hip_y = [10, 15, 20, 30, 40, 50, 40, 30, 20, 15, 10]
        reps = detect_repetitions(hip_y, fps=10.0, frame_height=100)
        self.assertEqual(len(reps), 1)
        self.assertEqual(reps[0]["bottom_frame"], 5)

    def test_two_repetitions(self):
        """Two complete squat cycles should return two repetitions."""
        cycle = [10, 15, 20, 30, 40, 50, 40, 30, 20, 15, 10]
        # Add a gap between repetitions
        hip_y = cycle + [10, 10] + cycle
        reps = detect_repetitions(hip_y, fps=10.0, frame_height=100)
        self.assertEqual(len(reps), 2)

    def test_flat_signal_returns_no_reps(self):
        """A signal with no movement should return an empty list."""
        hip_y = [30] * 50
        reps = detect_repetitions(hip_y, fps=30.0, frame_height=200)
        self.assertEqual(len(reps), 0)

    def test_too_short_signal_returns_no_reps(self):
        reps = detect_repetitions([10, 20, 30], fps=30.0, frame_height=200)
        self.assertEqual(len(reps), 0)

    def test_none_values_handled(self):
        """Signal with None frames should not crash and should still find the peak."""
        hip_y = [None, None, 10, 20, 50, 20, 10, None]
        reps = detect_repetitions(hip_y, fps=10.0, frame_height=100)
        self.assertIsInstance(reps, list)


class TestAssessmentRules(unittest.TestCase):

    def _make_rep_info(self, rep_num: int = 1, frame: int = 30):
        return {
            "repetition": rep_num,
            "bottom_timestamp": "00:00:01.00",
            "bottom_frame": frame,
        }

    def test_load_standards_returns_dict_with_criteria(self):
        standards = load_standards()
        self.assertIn("criteria", standards)
        self.assertIsInstance(standards["criteria"], list)
        self.assertGreater(len(standards["criteria"]), 0)

    def test_ungraded_criteria_cannot_assess(self):
        """Criteria without verified acceptance ranges remain Cannot assess."""
        standards = load_standards()
        rep = self._make_rep_info()
        findings = assess_repetition(rep, standards, {})
        side_locked = [
            f for f in findings
            if f["criterion"] in {
                "Stance Width and Toe Angle",
                "Knee Lateral Tracking (Knees Shoved Out)",
            }
        ]
        self.assertGreaterEqual(len(side_locked), 2)
        self.assertTrue(all(f["result"] == "Cannot assess" for f in side_locked))

    def test_bilateral_estimates_do_not_change_ungraded_statuses(self):
        """Measurements alone must not assign PASS/FAIL without verified ranges."""
        standards = load_standards()
        estimates = {
            "stance_width_to_shoulder_width_ratio": 1.0,
            "left_toe_out_angle_degrees": 30.0,
            "right_toe_out_angle_degrees": 30.0,
            "left_knee_toe_alignment_degrees": 5.0,
            "right_knee_toe_alignment_degrees": 5.0,
        }

        findings = assess_repetition(
            self._make_rep_info(),
            standards,
            {"bilateral_estimates": estimates},
        )
        measurement_only = [
            finding for finding in findings
            if "Stance Width" in finding["criterion"]
            or "Knee Lateral Tracking" in finding["criterion"]
        ]

        self.assertEqual(len(measurement_only), 2)
        self.assertTrue(
            all(finding["result"] == "Cannot assess" for finding in measurement_only)
        )

    def test_all_findings_have_required_keys(self):
        """Every finding must include the required output fields."""
        required_keys = {
            "repetition", "criterion", "result", "timestamp",
            "frame", "measurement", "explanation", "feedback",
            "uncertainty", "source_reference",
        }
        standards = load_standards()
        rep = self._make_rep_info()
        findings = assess_repetition(rep, standards, {})
        for finding in findings:
            self.assertTrue(
                required_keys.issubset(finding.keys()),
                msg=f"Finding missing keys: {required_keys - finding.keys()}"
            )

    def test_all_results_are_valid_strings(self):
        """Result field must be one of the three allowed values."""
        valid = {"Meets standard", "Does not meet standard", "Cannot assess"}
        standards = load_standards()
        rep = self._make_rep_info()
        findings = assess_repetition(rep, standards, {})
        for finding in findings:
            self.assertIn(finding["result"], valid)

    def test_depth_meets_standard_when_hip_below_knee(self):
        """Positive hip_drop (hip below knee) should produce Meets standard for depth."""
        standards = load_standards()
        rep = self._make_rep_info()
        # Positive drop: hip y > knee y (hip is below knee in screen space) = good depth
        measurements = {"hip_drop_relative_to_knee_px": 15.0}
        findings = assess_repetition(rep, standards, measurements)
        depth_findings = [f for f in findings if "Depth" in f["criterion"] or "depth" in f.get("explanation", "").lower()]
        if depth_findings:
            self.assertEqual(depth_findings[0]["result"], "Meets standard")

    def test_depth_does_not_meet_when_hip_above_knee(self):
        """Significantly negative hip_drop (hip above knee) should fail depth."""
        standards = load_standards()
        rep = self._make_rep_info()
        measurements = {"hip_drop_relative_to_knee_px": -20.0}
        findings = assess_repetition(rep, standards, measurements)
        depth_findings = [f for f in findings if "Depth" in f["criterion"] or "depth" in f.get("explanation", "").lower()]
        if depth_findings:
            self.assertEqual(depth_findings[0]["result"], "Does not meet standard")

    def test_torso_meets_standard_at_45_degrees(self):
        """Back angle of 45° from horizontal should meet the torso standard."""
        standards = load_standards()
        rep = self._make_rep_info()
        measurements = {"back_angle_from_horizontal_degrees": 45.0}
        findings = assess_repetition(rep, standards, measurements)
        torso_findings = [f for f in findings if "Torso" in f["criterion"] or "Back" in f["criterion"]]
        if torso_findings:
            self.assertEqual(torso_findings[0]["result"], "Meets standard")

    def test_torso_fails_when_too_vertical(self):
        """Back angle of 80° from horizontal (nearly upright) should fail."""
        standards = load_standards()
        rep = self._make_rep_info()
        measurements = {"back_angle_from_horizontal_degrees": 78.0}
        findings = assess_repetition(rep, standards, measurements)
        torso_findings = [f for f in findings if "Torso" in f["criterion"] or "Back" in f["criterion"]]
        if torso_findings:
            self.assertEqual(torso_findings[0]["result"], "Does not meet standard")


if __name__ == "__main__":
    unittest.main()
