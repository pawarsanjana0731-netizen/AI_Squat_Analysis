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


def _result_badge(result: str) -> str:
    """Return a coloured emoji badge for the finding result."""
    return {
        "Meets standard": "✅ Meets standard",
        "Does not meet standard": "❌ Does not meet standard",
        "Cannot assess": "⚠️ Cannot assess",
    }.get(result, result)


def _render_finding(finding: dict):
    """Render a single assessment finding in an expander."""
    badge = _result_badge(finding["result"])
    with st.expander(f"{badge} — {finding['criterion']}", expanded=(finding["result"] == "Does not meet standard")):
        col1, col2 = st.columns(2)
        col1.metric("Result", finding["result"])
        col2.caption(f"Source: {finding['source_reference']}")

        meas = finding.get("measurement", {})
        if meas.get("value") is not None:
            st.metric(
                f"Measurement — {meas.get('name', '')}",
                f"{meas['value']} {meas.get('unit', '')}",
            )
            st.caption(f"Type: {meas.get('type', 'unknown')}")

        st.write("**Explanation:**", finding.get("explanation", "—"))
        st.info(f"**Feedback:** {finding.get('feedback', '—')}")
        st.caption(f"⚠ Uncertainty: {finding.get('uncertainty', '—')}")
        ts = finding.get("timestamp")
        frame = finding.get("frame")
        if ts or frame is not None:
            st.caption(f"Timestamp: {ts or '—'} | Frame: {frame}")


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
        "Upload a **side-view** video of barbell squats to automatically detect "
        "pose landmarks, estimate angles, track the barbell, count repetitions, "
        "and receive structured technique feedback."
    )

    with st.expander("ℹ️ What this tool assesses and what it cannot", expanded=False):
        st.markdown("""
**Assessable from a side-view camera:**
- Squat depth (hip crease vs. top of patella)
- Barbell balance over midfoot
- Back / torso angle inclination
- Hip drive initiation
- Head and eye gaze direction

**Cannot be assessed from a side-view camera** (require front/rear camera):
- Stance width (shoulder-width heels)
- Toe angle (~30°)
- Lateral knee tracking ("knees shoved out")

All measurements are **2D image-plane estimates**, not 3D measurements.
        """)

    # --- File Upload ---
    st.subheader("1. Upload your video")
    uploaded_file = st.file_uploader(
        f"Choose a side-view squat video (MP4, MOV, AVI — max {MAX_VIDEO_SECONDS}s)",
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
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Repetitions detected", report["repetition_count"])
    col_b.metric("Barbell tracking", "On" if report["barbell_tracking"]["enabled"] else "Off")
    col_c.metric("Bar tracked frames", report["barbell_tracking"]["tracked_points"])

    st.info(f"**Overall summary:** {report['overall_summary']}")

    if report["barbell_tracking"]["enabled"]:
        st.caption(f"Barbell status: {report['barbell_tracking']['status']}")

    # Limitations notice
    with st.expander("Known limitations of this analysis", expanded=False):
        for lim in report.get("limitations", []):
            st.markdown(f"- {lim}")

    # --- Repetition findings ---
    st.subheader("Repetition-by-Repetition Findings")
    if not report["repetitions"]:
        st.warning(
            "No clear squat repetitions were detected. Possible causes:\n"
            "- Video too short or movement range too small.\n"
            "- Hips not visible or landmark detection failed.\n"
            "- Camera not positioned to the side of the lifter."
        )
    else:
        for rep_analysis in report["repetitions"]:
            with st.container():
                st.markdown(
                    f"### Rep {rep_analysis['repetition']} "
                    f"— bottom at {rep_analysis['bottom_timestamp']}"
                )
                # Measurements
                meas = rep_analysis.get("measurements", {})
                mcol1, mcol2, mcol3 = st.columns(3)
                ka = meas.get("knee_angle_degrees")
                ba = meas.get("back_angle_from_horizontal_degrees")
                hd = meas.get("hip_drop_relative_to_knee_px")
                mcol1.metric("Knee angle (2D est.)", f"{ka:.1f}°" if ka else "—")
                mcol2.metric("Back/horiz angle (2D)", f"{ba:.1f}°" if ba else "—")
                mcol3.metric("Hip below knee (2D)", f"{hd:.0f}px" if hd is not None else "—",
                             help="Positive = hip is lower than knee level (at depth)")

                # Findings
                for finding in rep_analysis.get("findings", []):
                    _render_finding(finding)
                st.divider()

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
