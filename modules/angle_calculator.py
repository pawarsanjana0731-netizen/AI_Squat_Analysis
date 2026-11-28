"""Geometric angle and spatial measurement calculations for squat analysis.

Calculates 2D image-plane angles and distance ratios:
- Knee Angle (Hip - Knee - Ankle)
- Hip Angle (Shoulder - Hip - Knee)
- Back / Torso Angle from Horizontal (Hip to Shoulder vector vs. horizontal floor)
- Hip drop relative to Knee (vertical drop in pixels; positive = below knee)
- Barbell horizontal offset relative to Midfoot
- Head tilt angle relative to Torso
"""

import math
from typing import Any, Dict, Optional


def vector_angle_degrees(p1: Dict[str, float], vertex: Dict[str, float], p2: Dict[str, float]) -> Optional[float]:
    """Calculate the 2D angle at vertex formed by rays to p1 and p2 in degrees."""
    if not p1 or not vertex or not p2:
        return None

    v1_x = p1["x"] - vertex["x"]
    v1_y = p1["y"] - vertex["y"]
    v2_x = p2["x"] - vertex["x"]
    v2_y = p2["y"] - vertex["y"]

    mag1 = math.hypot(v1_x, v1_y)
    mag2 = math.hypot(v2_x, v2_y)
    if mag1 == 0 or mag2 == 0:
        return None

    dot = (v1_x * v2_x + v1_y * v2_y) / (mag1 * mag2)
    dot = max(-1.0, min(1.0, dot))
    return round(math.degrees(math.acos(dot)), 1)


def back_angle_from_horizontal(hip: Dict[str, float], shoulder: Dict[str, float]) -> Optional[float]:
    """Calculate the torso angle relative to horizontal ground.
    
    0° = completely horizontal (parallel to floor)
    90° = completely vertical (upright)
    Starting Strength low-bar back squat standard targets ~45° at bottom.
    """
    if not hip or not shoulder:
        return None

    # Vector from hip to shoulder
    dx = shoulder["x"] - hip["x"]
    # In screen coordinates, shoulder is higher (smaller y), so dy is negative
    dy = hip["y"] - shoulder["y"]
    if dx == 0 and dy == 0:
        return None

    angle = math.degrees(math.atan2(abs(dy), abs(dx)))
    return round(angle, 1)


def calculate_measurements(points: Dict[str, Any], barbell_center: Optional[tuple] = None) -> Dict[str, Any]:
    """Compute all geometric measurements from detected landmarks."""
    hip = points.get("hip")
    knee = points.get("knee")
    ankle = points.get("ankle")
    shoulder = points.get("shoulder")
    heel = points.get("heel")
    toe = points.get("foot_index")
    midfoot = points.get("midfoot")
    ear = points.get("ear")

    knee_angle = vector_angle_degrees(hip, knee, ankle)
    hip_angle = vector_angle_degrees(shoulder, hip, knee)
    back_angle_horiz = back_angle_from_horizontal(hip, shoulder)

    # Hip drop relative to knee:
    # In screen coords, y increases downwards.
    # Therefore, if hip["y"] > knee["y"], the hip is below the top of the knee.
    hip_drop_px = None
    if hip and knee:
        hip_drop_px = round(float(hip["y"] - knee["y"]), 1)

    # Head tilt relative to torso:
    head_tilt = None
    if ear and shoulder and hip:
        torso_angle = math.atan2(hip["y"] - shoulder["y"], hip["x"] - shoulder["x"])
        head_angle = math.atan2(shoulder["y"] - ear["y"], shoulder["x"] - ear["x"])
        diff = abs(math.degrees(head_angle - torso_angle))
        if diff > 180:
            diff = 360 - diff
        head_tilt = round(diff, 1)

    # Barbell offset from midfoot:
    bar_offset_ratio = None
    if barbell_center and midfoot:
        bar_x = barbell_center[0]
        mf_x = midfoot["x"]
        foot_len = None
        if heel and toe:
            foot_len = abs(toe["x"] - heel["x"])
        if not foot_len or foot_len < 10:
            # Fallback based on lower leg length if foot length not fully measurable
            if knee and ankle:
                foot_len = abs(knee["y"] - ankle["y"]) * 0.5
            else:
                foot_len = 100.0
        bar_offset_ratio = round(float((bar_x - mf_x) / foot_len), 3)

    return {
        "knee_angle_degrees": knee_angle,
        "hip_angle_degrees": hip_angle,
        "back_angle_from_horizontal_degrees": back_angle_horiz,
        "torso_angle_from_vertical_degrees": round(90.0 - back_angle_horiz, 1) if back_angle_horiz is not None else None,
        "hip_drop_relative_to_knee_px": hip_drop_px,
        "head_tilt_degrees": head_tilt,
        "bar_midfoot_offset_ratio": bar_offset_ratio,
        "midfoot_point": midfoot,
    }


def _visible_world_point(
    pose: Dict[str, Any],
    side: str,
    landmark: str,
) -> Optional[Dict[str, float]]:
    image_point = pose.get("bilateral_points", {}).get(side, {}).get(landmark)
    world_point = pose.get("bilateral_world_points", {}).get(side, {}).get(landmark)
    if not image_point or image_point.get("visibility", 0) < 0.5 or not world_point:
        return None

    try:
        coordinates = {axis: float(world_point[axis]) for axis in ("x", "y", "z")}
    except (KeyError, TypeError, ValueError):
        return None
    return coordinates if all(math.isfinite(value) for value in coordinates.values()) else None


def _distance_3d(first: Dict[str, float], second: Dict[str, float]) -> float:
    return math.sqrt(sum((first[axis] - second[axis]) ** 2 for axis in ("x", "y", "z")))


def _horizontal_vector(
    start: Dict[str, float],
    end: Dict[str, float],
) -> tuple[float, float]:
    return end["x"] - start["x"], end["z"] - start["z"]


def _vector_length(vector: tuple[float, float]) -> float:
    return math.hypot(vector[0], vector[1])


def calculate_bilateral_estimates(pose: Optional[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    """Estimate stance, toe, and knee-to-foot geometry from visible 3D landmarks.

    These measurements are informational only; no pass/fail thresholds are applied.
    """
    empty_estimates = {
        "stance_width_to_shoulder_width_ratio": None,
        "left_toe_out_angle_degrees": None,
        "right_toe_out_angle_degrees": None,
        "left_knee_toe_alignment_degrees": None,
        "right_knee_toe_alignment_degrees": None,
    }
    if not pose:
        return empty_estimates

    points = {}
    for side in ("left", "right"):
        points[side] = {
            name: _visible_world_point(pose, side, name)
            for name in ("shoulder", "hip", "heel", "foot_index", "knee", "ankle")
        }

    left, right = points["left"], points["right"]
    estimates = dict(empty_estimates)
    if left["heel"] and right["heel"] and left["shoulder"] and right["shoulder"]:
        shoulder_width = _distance_3d(left["shoulder"], right["shoulder"])
        if shoulder_width > 0:
            estimates["stance_width_to_shoulder_width_ratio"] = round(
                _distance_3d(left["heel"], right["heel"]) / shoulder_width,
                3,
            )

    if left["hip"] and right["hip"]:
        lateral = _horizontal_vector(left["hip"], right["hip"])
        lateral_length = _vector_length(lateral)
        if lateral_length > 0:
            lateral_unit = (lateral[0] / lateral_length, lateral[1] / lateral_length)
            forward_unit = (-lateral_unit[1], lateral_unit[0])

            for side in ("left", "right"):
                foot_heel = points[side]["heel"]
                foot_toe = points[side]["foot_index"]
                if foot_heel and foot_toe:
                    foot_vector = _horizontal_vector(foot_heel, foot_toe)
                    foot_length = _vector_length(foot_vector)
                    if foot_length > 0:
                        lateral_component = abs(
                            foot_vector[0] * lateral_unit[0]
                            + foot_vector[1] * lateral_unit[1]
                        )
                        forward_component = abs(
                            foot_vector[0] * forward_unit[0]
                            + foot_vector[1] * forward_unit[1]
                        )
                        estimates[f"{side}_toe_out_angle_degrees"] = round(
                            math.degrees(math.atan2(lateral_component, forward_component)),
                            1,
                        )

                knee = points[side]["knee"]
                ankle = points[side]["ankle"]
                if foot_heel and foot_toe and knee and ankle:
                    foot_vector = _horizontal_vector(foot_heel, foot_toe)
                    knee_vector = _horizontal_vector(ankle, knee)
                    foot_length = _vector_length(foot_vector)
                    knee_length = _vector_length(knee_vector)
                    if foot_length > 0 and knee_length > 0:
                        cosine = (
                            foot_vector[0] * knee_vector[0]
                            + foot_vector[1] * knee_vector[1]
                        ) / (foot_length * knee_length)
                        cosine = max(-1.0, min(1.0, cosine))
                        estimates[f"{side}_knee_toe_alignment_degrees"] = round(
                            math.degrees(math.acos(cosine)),
                            1,
                        )

    return estimates
