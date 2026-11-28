"""AI Squat Analysis — Streamlit Web Application.

Provides a full user interface for uploading side-view squat videos,
selecting an optional barbell ROI, running the analysis pipeline, and
displaying annotated video output plus structured assessment findings.
"""

import json
import sys
import tempfile
from pathlib import Path

import cv2
import streamlit as st

# Allow the outer workspace launcher to find the package
PROJECT_PARENT = Path(__file__).resolve().parent.parent
if str(PROJECT_PARENT) not in sys.path:
    sys.path.insert(0, str(PROJECT_PARENT))

from AI_Squat_Analysis.modules.video_processor import MAX_VIDEO_SECONDS, process_video


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read_first_frame(video_bytes: bytes, suffix: str):
    """Return the first decoded frame from video bytes, or None on failure."""
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(video_bytes)
        tmp_path = Path(tmp.name)
    cap = cv2.VideoCapture(str(tmp_path))
    try:
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()
        tmp_path.unlink(missing_ok=True)


def result_badge(result: str) -> str:
    """Return a compact status badge for the finding result."""
    return {
        "Meets standard": "✅ PASS",
        "Does not meet standard": "❌ FAIL",
        "Cannot assess": "⚠️ CANNOT ASSESS",
    }.get(result, result)


def _render_finding(finding: dict):
    """Compatibility wrapper retained for focused finding details."""
    _render_criterion_card(finding["criterion"], finding["result"], finding)


CRITERIA_UI = [
    ("squat_depth", "Squat depth"),
    ("bar_over_midfoot", "Barbell balance"),
    ("torso_back_angle", "Back angle"),
    ("hip_drive", "Hip drive"),
    ("head_eye_gaze", "Head and eye gaze"),
    ("stance_width", "Stance width"),
    ("toe_angle", "Toe angle"),
    ("knee_lateral_tracking", "Knee tracking"),
]


CRITERION_ALIASES = {
    "squat depth": "squat_depth",
    "barbell balance": "bar_over_midfoot",
    "torso / back angle inclination": "torso_back_angle",
    "hip drive initiation": "hip_drive",
    "head and eye gaze direction": "head_eye_gaze",
    "stance width and toe angle": None,
    "knee lateral tracking (knees shoved out)": "knee_lateral_tracking",
}


def _criterion_key(name: str) -> str | None:
    lowered = name.lower()
    for alias, key in CRITERION_ALIASES.items():
        if alias in lowered:
            return key
    return None


def aggregate_criteria(report: dict) -> dict[str, dict]:
    """Aggregate repetition findings into one result per UI criterion."""
    grouped = {key: [] for key, _ in CRITERIA_UI}

    for repetition in report.get("repetitions", []):
        for finding in repetition.get("findings", []):
            key = _criterion_key(finding["criterion"])
            if key:
                grouped[key].append(finding)
            elif "stance width" in finding["criterion"].lower():
                grouped["stance_width"].append(finding)
                grouped["toe_angle"].append(finding)

    aggregated = {}
    for key, label in CRITERIA_UI:
        findings = grouped[key]
        if not findings:
            aggregated[key] = {
                "label": label,
                "result": "Cannot assess",
                "finding": {
                    "explanation": "No repetition data was available for this criterion.",
                    "feedback": "Upload a clear, fixed oblique-view squat video and retry the analysis.",
                    "uncertainty": "No detected repetition.",
                    "source_reference": "No measurement available",
                },
            }
            continue

        if any(f["result"] == "Does not meet standard" for f in findings):
            result = "Does not meet standard"
        elif any(f["result"] == "Cannot assess" for f in findings) and not any(
            f["result"] == "Meets standard" for f in findings
        ):
            result = "Cannot assess"
        elif all(f["result"] == "Meets standard" for f in findings):
            result = "Meets standard"
        else:
            result = "Cannot assess"

        representative = next(
            (f for f in findings if f["result"] == result),
            findings[0],
        )
        aggregated[key] = {
            "label": label,
            "result": result,
            "finding": representative,
        }
    return aggregated


def _render_criterion_card(label: str, result: str, finding: dict):
    badge = result_badge(result)
    if result == "Meets standard":
        border = "#198754"
    elif result == "Does not meet standard":
        border = "#dc3545"
    else:
        border = "#ffc107"

    with st.container(border=True):
        st.markdown(
            f"<div style='border-left:5px solid {border}; padding-left:12px;'>"
            f"<strong>{label}</strong><br><span>{badge}</span></div>",
            unsafe_allow_html=True,
        )
        st.write(finding.get("explanation", "No explanation was available."))
        if result == "Does not meet standard":
            st.error(f"**Improvement:** {finding.get('feedback', 'Review your squat technique.')}")
        else:
            st.caption(f"Suggestion: {finding.get('feedback', 'No additional suggestion.')}")

        meas = finding.get("measurement", {})
        if meas and meas.get("value") is not None:
            st.caption(
                f"Measurement: {meas['value']} {meas.get('unit', '')}"
            )
        st.caption(f"Source: {finding.get('source_reference', '—')}")


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="AI Squat Analysis",
        page_icon="🏋️",
        layout="wide",
    )

    st.title("🏋️ AI Squat Analysis")
    st.write(
        "Upload one **fixed 45° oblique-view** video of barbell squats to automatically detect "
        "pose landmarks, estimate angles, track the barbell, count repetitions, "
        "and receive structured technique feedback."
    )

    with st.expander("ℹ️ What this tool assesses and what it cannot", expanded=False):
        st.markdown("""
**Recording setup for one video:**
- Place a fixed camera roughly halfway between a side and front view (about 45°).
- Keep the full body, both feet, and the barbell visible throughout the set.
- The oblique view can reduce the reliability of measurements designed for a side view.

**Existing source-backed assessments:**
- Squat depth (hip crease vs. top of patella)
- Barbell balance over midfoot
- Back / torso angle inclination
- Hip drive initiation
- Head and eye gaze direction

**Measurement-only estimates:**
- Stance width relative to shoulder width
- Left/right toe-out angle
- Left/right knee-to-foot alignment angle

These three measurements do not affect criterion status. Their status remains
**CANNOT ASSESS** until verified acceptance ranges are available.

Joint angles are **2D image-plane estimates**. Bilateral geometry uses MediaPipe
world-landmark estimates. Neither measurement type is a validated 3D assessment.
        """)

    # --- File Upload ---
    st.subheader("1. Upload your video")
    uploaded_file = st.file_uploader(
        f"Choose one oblique-view squat video (MP4, MOV, AVI, MKV — max {MAX_VIDEO_SECONDS}s)",
        type=["mp4", "mov", "avi", "mkv"],
    )
    if not uploaded_file:
        st.stop()

    video_bytes = uploaded_file.getvalue()
    suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"

    first_frame = _read_first_frame(video_bytes, suffix)
    if first_frame is None:
        st.error("Could not read the first frame of the video. Try another file or format.")
        st.stop()

    frame_h, frame_w = first_frame.shape[:2]
    st.video(video_bytes)
    st.caption(f"File: `{uploaded_file.name}` | Resolution: {frame_w}×{frame_h}px")

    # --- Barbell ROI ---
    st.subheader("2. Optional: Track barbell movement")
    st.write(
        "Draw a rectangle around the barbell in the **first frame** (shown below) "
        "to enable bar path tracking. This requires you to know roughly where the "
        "bar is in the opening shot."
    )

    st.image(
        cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB),
        caption="First frame — use the pixel coordinates to set your ROI below",
        width=640,
    )

    enable_tracking = st.checkbox("Enable barbell ROI tracking")
    barbell_roi = None
    if enable_tracking:
        c1, c2, c3, c4 = st.columns(4)
        roi_x = c1.number_input("Left (x)", min_value=0, max_value=frame_w - 2, value=max(0, frame_w // 3))
        roi_y = c2.number_input("Top (y)", min_value=0, max_value=frame_h - 2, value=max(0, frame_h // 4))
        roi_w = c3.number_input("Width", min_value=1, max_value=frame_w, value=max(1, frame_w // 4))
        roi_h = c4.number_input("Height", min_value=1, max_value=frame_h, value=max(1, frame_h // 10))
        barbell_roi = (int(roi_x), int(roi_y), int(roi_w), int(roi_h))

        # Preview the ROI on the first frame
        roi_preview = first_frame.copy()
        cv2.rectangle(roi_preview,
                      (barbell_roi[0], barbell_roi[1]),
                      (barbell_roi[0] + barbell_roi[2], barbell_roi[1] + barbell_roi[3]),
                      (255, 100, 30), 2)
        st.image(cv2.cvtColor(roi_preview, cv2.COLOR_BGR2RGB), caption="Selected ROI preview", width=400)

    # --- Run Analysis ---
    st.subheader("3. Run analysis")
    if not st.button("▶ Analyse video", type="primary"):
        st.stop()

    progress_bar = st.progress(0.0)
    status_text = st.empty()

    def update_progress(current: int, total: int):
        pct = min(1.0, current / max(1, total))
        progress_bar.progress(pct)
        status_text.caption(f"Processing frame {current} of {total} ({int(pct*100)}%)...")

    try:
        with st.spinner("Running pose detection, angle estimation, and repetition analysis…"):
            report = process_video(uploaded_file, barbell_roi, update_progress)
    except (ValueError, RuntimeError, cv2.error) as err:
        st.error(f"Analysis failed: {err}")
        st.stop()

    progress_bar.progress(1.0)
    status_text.success("Analysis complete!")

    # -------------------------------------------------------------------
    # Results
    # -------------------------------------------------------------------
    st.divider()
    st.header("📊 Results")

    # Summary metrics
    aggregated = aggregate_criteria(report)
    passed = sum(1 for item in aggregated.values() if item["result"] == "Meets standard")
    failed = sum(1 for item in aggregated.values() if item["result"] == "Does not meet standard")
    cannot = sum(1 for item in aggregated.values() if item["result"] == "Cannot assess")

    summary_a, summary_b, summary_c, summary_d = st.columns(4)
    summary_a.metric("Repetitions detected", report["repetition_count"])
    summary_b.metric("Criteria passed", f"{passed}/8")
    summary_c.metric("Criteria failed", f"{failed}/8")
    summary_d.metric("Cannot assess", f"{cannot}/8")

    st.info(f"**Overall summary:** {report['overall_summary']}")

    st.subheader("8-criterion checklist")
    if not report["repetitions"]:
        st.warning(
            "No clear squat repetitions were detected. Possible causes:\n"
            "- Video too short or movement range too small.\n"
            "- Hips not visible or landmark detection failed.\n"
            "- Camera not fixed at an oblique angle to the lifter."
        )
    for left_key, right_key in [
        ("squat_depth", "bar_over_midfoot"),
        ("torso_back_angle", "hip_drive"),
        ("head_eye_gaze", "stance_width"),
        ("toe_angle", "knee_lateral_tracking"),
    ]:
        left, right = st.columns(2)
        with left:
            item = aggregated[left_key]
            _render_criterion_card(item["label"], item["result"], item["finding"])
        with right:
            item = aggregated[right_key]
            _render_criterion_card(item["label"], item["result"], item["finding"])

    st.subheader("Repetition measurements")
    st.caption(
        "Stance width, toe angle, and knee-to-foot alignment are estimates only; "
        "they do not change the CANNOT ASSESS status."
    )
    for repetition in report["repetitions"]:
        with st.expander(
            f"Rep {repetition['repetition']} — bottom at {repetition['bottom_timestamp']}",
            expanded=False,
        ):
            measurements = repetition.get("measurements", {})
            rep_metrics = repetition.get("rep_metrics", {})

            def format_measurement(value, unit, precision=1):
                return "—" if value is None else f"{value:.{precision}f}{unit}"

            first_row = st.columns(3)
            first_row[0].metric(
                "Knee angle (2D)",
                format_measurement(measurements.get("knee_angle_degrees"), "°"),
            )
            first_row[1].metric(
                "Back angle (2D)",
                format_measurement(measurements.get("back_angle_from_horizontal_degrees"), "°"),
            )
            first_row[2].metric(
                "Hip below knee",
                format_measurement(measurements.get("hip_drop_relative_to_knee_px"), " px"),
            )

            second_row = st.columns(3)
            second_row[0].metric(
                "Head tilt (2D)",
                format_measurement(measurements.get("head_tilt_degrees"), "°"),
            )
            second_row[1].metric(
                "Bar-midfoot offset",
                format_measurement(
                    rep_metrics.get("bar_midfoot_max_offset_ratio"),
                    " foot lengths",
                    precision=3,
                ),
            )
            second_row[2].metric(
                "Hip-drive ratio",
                format_measurement(rep_metrics.get("hip_drive_ascent_ratio"), "", precision=2),
            )

            bilateral = measurements.get("bilateral_estimates", {})
            estimate_samples = measurements.get("bilateral_estimate_samples", {})

            def format_pair(left_value, right_value, unit, precision=1):
                left_text = format_measurement(left_value, unit, precision)
                right_text = format_measurement(right_value, unit, precision)
                return f"L {left_text} / R {right_text}"

            third_row = st.columns(3)
            third_row[0].metric(
                "Estimated stance width",
                format_measurement(
                    bilateral.get("stance_width_to_shoulder_width_ratio"),
                    "× shoulder width",
                    precision=3,
                ),
            )
            third_row[1].metric(
                "Estimated toe-out angle (L/R)",
                format_pair(
                    bilateral.get("left_toe_out_angle_degrees"),
                    bilateral.get("right_toe_out_angle_degrees"),
                    "°",
                ),
            )
            third_row[2].metric(
                "Estimated knee-to-foot angle (L/R)",
                format_pair(
                    bilateral.get("left_knee_toe_alignment_degrees"),
                    bilateral.get("right_knee_toe_alignment_degrees"),
                    "°",
                ),
            )
            st.caption(
                "Stance ratio compares heel separation with shoulder width. Toe angle is "
                "relative to the hip axis; knee-to-foot alignment is a proxy comparing the horizontal "
                "ankle-to-knee and heel-to-toe directions. Values average available "
                "landmarks across the repetition."
            )
            st.caption(
                "Usable frames — stance: "
                f"{estimate_samples.get('stance_width_to_shoulder_width_ratio', 0)}, "
                "toe L/R: "
                f"{estimate_samples.get('left_toe_out_angle_degrees', 0)}/"
                f"{estimate_samples.get('right_toe_out_angle_degrees', 0)}, "
                "knee L/R: "
                f"{estimate_samples.get('left_knee_toe_alignment_degrees', 0)}/"
                f"{estimate_samples.get('right_knee_toe_alignment_degrees', 0)}."
            )

    with st.expander("Measurement details and known limitations", expanded=False):
        if report["barbell_tracking"]["enabled"]:
            st.caption(f"Barbell status: {report['barbell_tracking']['status']}")
        for lim in report.get("limitations", []):
            st.markdown(f"- {lim}")

    # --- Annotated video ---
    st.subheader("Annotated Video")
    annotated_path = Path(report["output_paths"]["annotated_video"])
    if annotated_path.is_file():
        st.video(str(annotated_path))
        st.download_button(
            "⬇ Download annotated video",
            data=annotated_path.read_bytes(),
            file_name=f"squat_annotated_{Path(uploaded_file.name).stem}.mp4",
            mime="video/mp4",
        )
    else:
        st.warning("Annotated video file was not found. Check disk space and permissions.")

    # --- Report download ---
    st.subheader("Analysis Report")
    report_bytes = json.dumps(report, indent=2).encode("utf-8")
    st.download_button(
        "⬇ Download JSON report",
        data=report_bytes,
        file_name=f"squat_report_{Path(uploaded_file.name).stem}.json",
        mime="application/json",
    )


if __name__ == "__main__":
    main()
