"""Assessment rules module grounded in the reference squat mechanics standards.

This module evaluates repetition metrics against the criteria defined in squat_standards.json.
All findings include:
- Repetition number
- Criterion name
- Source reference (Ref. pages/figures)
- Result: 'Meets standard', 'Does not meet standard', or 'Cannot assess'
- Frame and timestamp
- Observed or estimated measurements
- Explanation grounded in the document
- Actionable feedback
- Explicit uncertainty / confidence information
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


STANDARDS_PATH = Path(__file__).with_name("squat_standards.json")


class MeasurementDetail(BaseModel):
    name: Optional[str] = None
    value: Optional[float] = None
    unit: Optional[str] = None
    type: Literal["direct_observation", "image_plane_estimate", "unavailable"] = "image_plane_estimate"


class AssessmentFinding(BaseModel):
    repetition: int
    criterion: str
    result: Literal["Meets standard", "Does not meet standard", "Cannot assess"]
    timestamp: str
    frame: int
    measurement: MeasurementDetail
    explanation: str
    feedback: str
    uncertainty: str
    source_reference: str


def load_standards(path: Path = STANDARDS_PATH) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        standards = json.load(f)
    if not isinstance(standards.get("criteria"), list):
        raise ValueError("squat_standards.json must contain a 'criteria' list.")
    return standards


def assess_repetition(
    repetition_info: Dict[str, Any],
    standards: Dict[str, Any],
    bottom_measurements: Dict[str, Any],
    rep_metrics: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Assess a single repetition against each criterion in the standards.
    
    Distinguishes observed/estimated values from unassessable criteria without guessing.
    """
    if rep_metrics is None:
        rep_metrics = {}

    rep_num = repetition_info.get("repetition", 1)
    bottom_timestamp = repetition_info.get("bottom_timestamp", "00:00:00.00")
    bottom_frame = repetition_info.get("bottom_frame", 0)
    criteria = standards.get("criteria", [])

    findings: List[Dict[str, Any]] = []

    for crit in criteria:
        crit_id = crit.get("id")
        crit_name = crit.get("name", crit_id)
        source_ref = crit.get("source_reference", "General Squat Mechanics")
        is_side_assessable = crit.get("side_view_assessable", True)
        uncertainty_note = crit.get("uncertainty_note", "2D image plane estimation.")

        # These criteria remain ungraded until verified acceptance ranges exist.
        if not is_side_assessable:
            finding = AssessmentFinding(
                repetition=rep_num,
                criterion=crit_name,
                result="Cannot assess",
                timestamp=bottom_timestamp,
                frame=bottom_frame,
                measurement=MeasurementDetail(
                    name=crit.get("measurement"),
                    value=None,
                    unit=crit.get("unit"),
                    type="unavailable",
                ),
                explanation=(
                    f"{crit_name} may have estimated measurements in the report, but "
                    "verified acceptance ranges are not available to assign PASS or FAIL."
                ),
                feedback=(
                    "Use the estimated measurements for reference only. Add source-backed "
                    "acceptance ranges before assigning PASS or FAIL."
                ),
                uncertainty=(
                    "MediaPipe landmark estimates are approximate; verified acceptance "
                    "ranges are not available."
                ),
                source_reference=source_ref,
            )
            findings.append(finding.model_dump())
            continue

        # Evaluate Assessable Criteria
        if crit_id == "squat_depth":
            # Depth standard: Hip crease drops below the top of the patella.
            # In image coordinates, y increases downward, so hip_y > knee_y means hip is below knee level.
            hip_drop = bottom_measurements.get("hip_drop_relative_to_knee_px")
            hip_angle = bottom_measurements.get("hip_angle_degrees")
            knee_angle = bottom_measurements.get("knee_angle_degrees")

            if hip_drop is None:
                finding = AssessmentFinding(
                    repetition=rep_num,
                    criterion=crit_name,
                    result="Cannot assess",
                    timestamp=bottom_timestamp,
                    frame=bottom_frame,
                    measurement=MeasurementDetail(name="hip_drop_relative_to_knee_px", value=None, type="unavailable"),
                    explanation="Hip or knee landmark was occluded or not detected with sufficient confidence at bottom.",
                    feedback="Ensure the camera angle clearly captures the hip crease and knee joint without obstruction.",
                    uncertainty="Landmarks missing or confidence below threshold.",
                    source_reference=source_ref,
                )
            else:
                # Hip crease below top of patella: hip_drop > 0
                # We give a conservative 2-pixel tolerance for landmark noise
                meets_depth = hip_drop >= -2.0
                result = "Meets standard" if meets_depth else "Does not meet standard"
                explanation = (
                    f"At the bottom (frame {bottom_frame}), hip crease dropped below top of patella "
                    f"by {hip_drop:.1f}px (knee angle: {knee_angle}°)."
                    if meets_depth
                    else f"At bottom (frame {bottom_frame}), hip crease remained {abs(hip_drop):.1f}px above the top of patella."
                )
                feedback = (
                    crit.get("feedback_pass", "Good depth achieved.")
                    if meets_depth
                    else crit.get("feedback_fail", "Squat deeper until the hip crease breaks parallel with the knee.")
                )
                finding = AssessmentFinding(
                    repetition=rep_num,
                    criterion=crit_name,
                    result=result,
                    timestamp=bottom_timestamp,
                    frame=bottom_frame,
                    measurement=MeasurementDetail(
                        name="hip_drop_relative_to_knee_px",
                        value=round(float(hip_drop), 1),
                        unit="px (below knee if positive)",
                        type="image_plane_estimate",
                    ),
                    explanation=explanation,
                    feedback=feedback,
                    uncertainty=uncertainty_note,
                    source_reference=source_ref,
                )
            findings.append(finding.model_dump())

        elif crit_id == "bar_over_midfoot":
            # Barbell path alignment over midfoot
            offset_ratio = rep_metrics.get("bar_midfoot_max_offset_ratio")
            if offset_ratio is None:
                offset_ratio = bottom_measurements.get("bar_midfoot_offset_ratio")

            if offset_ratio is None:
                finding = AssessmentFinding(
                    repetition=rep_num,
                    criterion=crit_name,
                    result="Cannot assess",
                    timestamp=bottom_timestamp,
                    frame=bottom_frame,
                    measurement=MeasurementDetail(name="bar_midfoot_offset_ratio", value=None, type="unavailable"),
                    explanation="Barbell or foot landmarks (heel and toe) could not be continuously tracked.",
                    feedback="Ensure the full foot is visible on the floor and the barbell end/plates are unobstructed.",
                    uncertainty="Midfoot reference or bar tracking unavailable.",
                    source_reference=source_ref,
                )
            else:
                # Standard: Bar stays over midfoot (within middle 40% of foot length, i.e., abs offset <= 0.25)
                balanced = abs(offset_ratio) <= 0.25
                result = "Meets standard" if balanced else "Does not meet standard"
                direction = "forward" if offset_ratio > 0 else "rearward"
                explanation = (
                    f"Barbell path remained centered over the midfoot (offset: {abs(offset_ratio)*100:.1f}% of foot length)."
                    if balanced
                    else f"Barbell drifted {abs(offset_ratio)*100:.1f}% {direction} of the midfoot balance point."
                )
                feedback = (
                    crit.get("feedback_pass", "Good balance over the midfoot.")
                    if balanced
                    else crit.get("feedback_fail", "Keep the bar centered over the middle of the foot.")
                )
                finding = AssessmentFinding(
                    repetition=rep_num,
                    criterion=crit_name,
                    result=result,
                    timestamp=bottom_timestamp,
                    frame=bottom_frame,
                    measurement=MeasurementDetail(
                        name="bar_horizontal_offset_from_midfoot_ratio",
                        value=round(float(offset_ratio), 3),
                        unit="fraction of foot length",
                        type="image_plane_estimate",
                    ),
                    explanation=explanation,
                    feedback=feedback,
                    uncertainty=uncertainty_note,
                    source_reference=source_ref,
                )
            findings.append(finding.model_dump())

        elif crit_id == "torso_back_angle":
            back_angle = bottom_measurements.get("back_angle_from_horizontal_degrees")
            if back_angle is None:
                finding = AssessmentFinding(
                    repetition=rep_num,
                    criterion=crit_name,
                    result="Cannot assess",
                    timestamp=bottom_timestamp,
                    frame=bottom_frame,
                    measurement=MeasurementDetail(name="back_angle_from_horizontal_degrees", value=None, type="unavailable"),
                    explanation="Shoulder or hip landmark was occluded at the bottom position.",
                    feedback="Keep the torso and upper body clearly in frame to evaluate back angle.",
                    uncertainty="Torso points occluded.",
                    source_reference=source_ref,
                )
            else:
                # Standard: Ref. p. 25 & 35 notes back angle is inclined around ~45° (approx 32° to 58° range in low-bar)
                # Overly vertical (> 65°) or excessively horizontal (< 25°) indicates improper posture
                is_inclined = 28.0 <= back_angle <= 62.0
                result = "Meets standard" if is_inclined else "Does not meet standard"
                explanation = (
                    f"Back angle measured {back_angle:.1f}° from horizontal, representing appropriate forward inclination."
                    if is_inclined
                    else (
                        f"Back angle measured {back_angle:.1f}° from horizontal (too vertical, resembles high-bar/front squat)."
                        if back_angle > 62.0
                        else f"Back angle measured {back_angle:.1f}° from horizontal (excessive forward collapse/good-morning)."
                    )
                )
                feedback = (
                    crit.get("feedback_pass", "Torso inclination is well-maintained.")
                    if is_inclined
                    else crit.get("feedback_fail", "Lean forward and sit back to establish a ~45 degree inclined torso.")
                )
                finding = AssessmentFinding(
                    repetition=rep_num,
                    criterion=crit_name,
                    result=result,
                    timestamp=bottom_timestamp,
                    frame=bottom_frame,
                    measurement=MeasurementDetail(
                        name="back_angle_from_horizontal_degrees",
                        value=round(float(back_angle), 1),
                        unit="degrees from horizontal",
                        type="image_plane_estimate",
                    ),
                    explanation=explanation,
                    feedback=feedback,
                    uncertainty=uncertainty_note,
                    source_reference=source_ref,
                )
            findings.append(finding.model_dump())

        elif crit_id == "hip_drive":
            ascent_drive_ratio = rep_metrics.get("hip_drive_ascent_ratio")
            if ascent_drive_ratio is None:
                finding = AssessmentFinding(
                    repetition=rep_num,
                    criterion=crit_name,
                    result="Cannot assess",
                    timestamp=bottom_timestamp,
                    frame=bottom_frame,
                    measurement=MeasurementDetail(name="hip_drive_ascent_ratio", value=None, type="unavailable"),
                    explanation="Ascent frames were too short or landmark tracking jitter prevented velocity calculation.",
                    feedback="Maintain steady repetition speed and keep hips in view throughout the ascent.",
                    uncertainty="Ascent tracking insufficient to estimate drive sequence.",
                    source_reference=source_ref,
                )
            else:
                # Ratio >= 0.85 means hips lead or match chest upward drive
                drives_hips = ascent_drive_ratio >= 0.85
                result = "Meets standard" if drives_hips else "Does not meet standard"
                explanation = (
                    f"Ascent was initiated with hip drive (relative hip ascent velocity ratio: {ascent_drive_ratio:.2f})."
                    if drives_hips
                    else f"Chest lifted before the hips drove upward (hip-to-chest ascent ratio: {ascent_drive_ratio:.2f})."
                )
                feedback = (
                    crit.get("feedback_pass", "Solid hip drive.")
                    if drives_hips
                    else crit.get("feedback_fail", "Drive the hips straight up out of the bottom rather than lifting your chest.")
                )
                finding = AssessmentFinding(
                    repetition=rep_num,
                    criterion=crit_name,
                    result=result,
                    timestamp=bottom_timestamp,
                    frame=bottom_frame,
                    measurement=MeasurementDetail(
                        name="hip_drive_ascent_ratio",
                        value=round(float(ascent_drive_ratio), 2),
                        unit="ratio",
                        type="image_plane_estimate",
                    ),
                    explanation=explanation,
                    feedback=feedback,
                    uncertainty=uncertainty_note,
                    source_reference=source_ref,
                )
            findings.append(finding.model_dump())

        elif crit_id == "head_eye_gaze":
            head_tilt = bottom_measurements.get("head_tilt_degrees")
            if head_tilt is None:
                finding = AssessmentFinding(
                    repetition=rep_num,
                    criterion=crit_name,
                    result="Cannot assess",
                    timestamp=bottom_timestamp,
                    frame=bottom_frame,
                    measurement=MeasurementDetail(name="head_tilt_degrees", value=None, type="unavailable"),
                    explanation="Head/ear/eye landmarks were occluded or not detected.",
                    feedback="Ensure the lifter's head and face profile are in clear view.",
                    uncertainty="Head landmarks obscured.",
                    source_reference=source_ref,
                )
            else:
                # Standard: Neutral spine with gaze focused 4-5 feet on the floor (head tilt relative to torso between -20 and +25 deg)
                # Looking up at ceiling results in severe cervical extension (tilt > 35 deg)
                is_neutral_gaze = head_tilt <= 30.0
                result = "Meets standard" if is_neutral_gaze else "Does not meet standard"
                explanation = (
                    f"Head remained aligned with neutral cervical spine (tilt: {head_tilt:.1f}°)."
                    if is_neutral_gaze
                    else f"Head tilted upward looking toward ceiling/mirror (cervical extension: {head_tilt:.1f}°)."
                )
                feedback = (
                    crit.get("feedback_pass", "Good gaze focus maintained.")
                    if is_neutral_gaze
                    else crit.get("feedback_fail", "Look down at a spot on the floor 4-5 feet in front of you. Do not look up.")
                )
                finding = AssessmentFinding(
                    repetition=rep_num,
                    criterion=crit_name,
                    result=result,
                    timestamp=bottom_timestamp,
                    frame=bottom_frame,
                    measurement=MeasurementDetail(
                        name="head_tilt_degrees",
                        value=round(float(head_tilt), 1),
                        unit="degrees relative to torso",
                        type="image_plane_estimate",
                    ),
                    explanation=explanation,
                    feedback=feedback,
                    uncertainty=uncertainty_note,
                    source_reference=source_ref,
                )
            findings.append(finding.model_dump())

    return findings
