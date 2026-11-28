"""Squat analyzer module.

Integrates repetition data, frame-level measurements, and per-rep barbell
path statistics to build structured repetition analysis objects, then
forwards each repetition to the assessment engine.
"""

from typing import Any, Dict, List, Optional
from AI_Squat_Analysis.skill.assessment_rules import assess_repetition


def _timestamp(frame_index: int, fps: float) -> str:
    """Format frame index to HH:MM:SS.ff timestamp string."""
    secs = frame_index / fps if fps > 0 else 0.0
    h = int(secs // 3600)
    m = int((secs % 3600) // 60)
    s = secs % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def _compute_rep_metrics(
    rep: Dict[str, Any],
    frame_data: List[Dict[str, Any]],
    fps: float,
) -> Dict[str, Any]:
    """Derive per-repetition higher-level metrics from frame data.

    Currently computes:
    - bar_midfoot_max_offset_ratio: Worst-case bar-over-midfoot offset during rep
    - hip_drive_ascent_ratio: Whether hips led the ascent over the chest
    """
    start = rep["start_frame"]
    bottom = rep["bottom_frame"]
    end = rep["end_frame"]

    # --- Bar-over-midfoot across whole rep ---
    bar_offsets = []
    for fi in range(start, end + 1):
        if fi < len(frame_data):
            m = frame_data[fi].get("measurements", {})
            offset = m.get("bar_midfoot_offset_ratio")
            if offset is not None:
                bar_offsets.append(abs(offset))

    max_offset = max(bar_offsets) if bar_offsets else None
    # For sign: pick the offset at bottom frame
    bottom_offset = None
    if bottom < len(frame_data):
        bottom_offset = frame_data[bottom].get("measurements", {}).get("bar_midfoot_offset_ratio")

    bilateral_values = {
        "stance_width_to_shoulder_width_ratio": [],
        "left_toe_out_angle_degrees": [],
        "right_toe_out_angle_degrees": [],
        "left_knee_toe_alignment_degrees": [],
        "right_knee_toe_alignment_degrees": [],
    }
    for fi in range(start, min(end + 1, len(frame_data))):
        estimates = frame_data[fi].get("measurements", {}).get("bilateral_estimates", {})
        for name, values in bilateral_values.items():
            value = estimates.get(name)
            if value is not None:
                values.append(value)

    bilateral_estimates = {
        name: round(sum(values) / len(values), 3) if values else None
        for name, values in bilateral_values.items()
    }
    bilateral_estimate_samples = {
        name: len(values)
        for name, values in bilateral_values.items()
    }

    # --- Hip Drive: compare hip and shoulder velocities in first 15 frames of ascent ---
    hip_drive_ratio = None
    ascent_start = bottom + 1
    ascent_end = min(bottom + 15, end)
    if ascent_end > ascent_start:
        hip_velocities = []
        shoulder_velocities = []
        for fi in range(ascent_start, ascent_end):
            if fi < len(frame_data) and fi - 1 >= 0:
                curr = frame_data[fi].get("pose", {}).get("points", {}) or {}
                prev = frame_data[fi - 1].get("pose", {}).get("points", {}) or {}
                hip_curr = curr.get("hip")
                hip_prev = prev.get("hip")
                sho_curr = curr.get("shoulder")
                sho_prev = prev.get("shoulder")
                if hip_curr and hip_prev:
                    # Upward velocity = negative dy (y decreases when moving up)
                    hip_velocities.append(hip_prev["y"] - hip_curr["y"])
                if sho_curr and sho_prev:
                    shoulder_velocities.append(sho_prev["y"] - sho_curr["y"])
        if hip_velocities and shoulder_velocities:
            avg_hip = sum(hip_velocities) / len(hip_velocities)
            avg_sho = sum(shoulder_velocities) / len(shoulder_velocities)
            if avg_sho != 0:
                hip_drive_ratio = round(avg_hip / max(abs(avg_sho), 0.001), 2)

    return {
        "bar_midfoot_max_offset_ratio": round(float(max_offset), 3) if max_offset is not None else None,
        "bar_midfoot_bottom_offset_ratio": round(float(bottom_offset), 3) if bottom_offset is not None else None,
        "hip_drive_ascent_ratio": hip_drive_ratio,
        "bilateral_estimates": bilateral_estimates,
        "bilateral_estimate_samples": bilateral_estimate_samples,
    }


def analyze_repetitions(
    reps: List[Dict[str, Any]],
    frame_data: List[Dict[str, Any]],
    fps: float,
    standards: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Build analysis output for each detected repetition.

    Returns one analysis object per repetition with measurements, landmark info,
    barbell state at bottom, and assessment findings.
    """
    analyses = []
    for rep in reps:
        bottom_frame = rep["bottom_frame"]
        bottom_frame = min(bottom_frame, len(frame_data) - 1)
        obs = frame_data[bottom_frame]
        pose = obs.get("pose") or {}
        points = pose.get("points", {})
        measurements = obs.get("measurements", {})
        barbell = obs.get("barbell")

        rep_metrics = _compute_rep_metrics(rep, frame_data, fps)
        measurements = dict(measurements)
        measurements["bilateral_estimates"] = rep_metrics["bilateral_estimates"]
        measurements["bilateral_estimate_samples"] = rep_metrics["bilateral_estimate_samples"]

        rep_info = {
            "repetition": rep["repetition"],
            "start_frame": rep["start_frame"],
            "bottom_frame": bottom_frame,
            "end_frame": rep["end_frame"],
            "bottom_timestamp": _timestamp(bottom_frame, fps),
        }

        analysis = {
            **rep_info,
            "measurements": measurements,
            "rep_metrics": rep_metrics,
            "landmark_side": pose.get("side"),
            "landmark_confidence": pose.get("confidence"),
            "landmark_visibility": {
                name: pt.get("visibility")
                for name, pt in points.items()
            },
            "barbell_at_bottom": barbell,
            "findings": assess_repetition(rep_info, standards, measurements, rep_metrics),
        }
        analyses.append(analysis)

    return analyses
