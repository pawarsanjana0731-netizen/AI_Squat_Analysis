"""Video processing pipeline orchestrator.

Decodes input video frame-by-frame, runs:
  1. MediaPipe pose landmark detection
  2. Angle/measurement calculation (including midfoot and depth)
  3. Optional barbell ROI tracking
  4. Frame annotation and encoded video output
  5. Repetition detection from hip vertical signal
  6. Per-repetition squat technique assessment
  7. JSON report export

Validation is performed up front with clear user-friendly error messages.
"""

import json
import math
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import cv2

from AI_Squat_Analysis.modules.angle_calculator import (
    calculate_bilateral_estimates,
    calculate_measurements,
)
from AI_Squat_Analysis.modules.barbell_tracker import BarbellRoiTracker
from AI_Squat_Analysis.modules.pose_detector import PoseDetector
from AI_Squat_Analysis.modules.rep_counter import detect_repetitions
from AI_Squat_Analysis.modules.squat_analyzer import analyze_repetitions
from AI_Squat_Analysis.modules.video_annotator import annotate_frame
from AI_Squat_Analysis.skill.assessment_rules import load_standards


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_VIDEO_DIR = PROJECT_ROOT / "outputs" / "annotated_videos"
OUTPUT_REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"

SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
MAX_VIDEO_SECONDS = 120


def validate_video(capture: cv2.VideoCapture, duration: float) -> None:
    """Raise ValueError with a user-friendly message if the video is unacceptable."""
    fps = capture.get(cv2.CAP_PROP_FPS)
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or frames <= 0:
        raise ValueError("Cannot read video timing. File may be corrupted or empty.")
    if width <= 0 or height <= 0:
        raise ValueError("Video has zero frame dimensions. The file may be corrupted.")
    if duration > MAX_VIDEO_SECONDS:
        raise ValueError(
            f"Video is {duration:.1f} s long; the maximum allowed is {MAX_VIDEO_SECONDS} s. "
            "Please trim it and re-upload."
        )


def process_video(
    uploaded_file,
    barbell_roi: Optional[Tuple[int, int, int, int]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, Any]:
    """Main pipeline entry point.

    Args:
        uploaded_file: Streamlit UploadedFile or file-like object with a .getvalue() method.
        barbell_roi:   Optional (x, y, width, height) bounding box in first frame for bar tracking.
        progress_callback: Optional function(frame_index, total_frames) for progress updates.

    Returns:
        Result dict with video metadata, repetitions, findings, and output file paths.

    Raises:
        ValueError: Input validation failure with a user-readable message.
        RuntimeError: Processing failure.
    """
    video_bytes = uploaded_file.getvalue()
    if not video_bytes:
        raise ValueError("The uploaded file is empty.")

    suffix = Path(getattr(uploaded_file, "name", ".mp4")).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Upload an MP4, MOV, AVI, or MKV file."
        )

    OUTPUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output_id = uuid.uuid4().hex

    # Write to temp file for OpenCV
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(video_bytes)
        input_path = Path(tmp.name)

    cap: cv2.VideoCapture = None
    writer: cv2.VideoWriter = None
    detector: PoseDetector = None

    try:
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise ValueError(
                "OpenCV cannot open this video. Try re-encoding it as a standard MP4 (H.264)."
            )

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if fps > 0 else math.inf
        validate_video(cap, duration)

        annotated_path = OUTPUT_VIDEO_DIR / f"{output_id}.mp4"
        report_path = OUTPUT_REPORT_DIR / f"{output_id}.json"

        writer = cv2.VideoWriter(
            str(annotated_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (frame_w, frame_h),
        )
        if not writer.isOpened():
            raise RuntimeError("Could not create output video writer. Check disk space.")

        detector = PoseDetector()
        tracker = BarbellRoiTracker(barbell_roi) if barbell_roi else None

        # Per-frame data stores
        frame_data = []
        hip_y_signal = []
        bar_path = []
        frame_index = 0

        # We'll build a lookup of which frames are "bottoms" after rep detection
        # so we can annotate them; initially empty
        bottom_frames_set = set()
        bottom_rep_map = {}  # frame -> rep_num

        # First pass: decode, detect, write annotated frames
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            pose = detector.detect(frame)
            pts = pose.get("points", {}) if pose else {}
            hip = pts.get("hip")
            hip_y_signal.append(hip["y"] if hip else None)

            # Barbell tracking
            barbell = None
            if tracker is not None:
                if frame_index == 0:
                    barbell = tracker.initialize(frame)
                else:
                    barbell = tracker.update(frame)
                if barbell:
                    bar_path = list(tracker.path)

            # Measurements using current bar center
            bar_center = barbell["center"] if barbell else None
            measurements = calculate_measurements(pts, bar_center)
            measurements["bilateral_estimates"] = calculate_bilateral_estimates(pose)

            frame_data.append({
                "pose": pose,
                "measurements": measurements,
                "barbell": barbell,
            })

            # Write annotated frame (rep labels added in second pass / overlay)
            annotated = annotate_frame(
                frame, pose, measurements, barbell, list(bar_path)
            )
            writer.write(annotated)

            frame_index += 1
            if progress_callback:
                progress_callback(frame_index, total_frames or frame_index)

        writer.release()
        writer = None

        if frame_index == 0:
            raise ValueError(
                "No readable frames were found in the video. The file may be corrupt."
            )

        # --- Repetition detection ---
        reps = detect_repetitions(hip_y_signal, fps, frame_h)

        # --- Assessment ---
        standards = load_standards()
        analyses = analyze_repetitions(reps, frame_data, fps, standards)

        # --- Barbell tracking summary ---
        bar_tracking_info = {
            "method": "user-selected ROI + Lucas-Kanade optical flow" if tracker else "disabled",
            "enabled": tracker is not None,
            "tracked_points": len(bar_path),
            "status": (
                "Tracked — verify visually that the bar path is accurate"
                if tracker and bar_path
                else "Not tracked (no ROI selected or tracking failed)"
            ),
        }

        # --- Summary verdict ---
        all_findings = [f for a in analyses for f in a.get("findings", [])]
        meets = sum(1 for f in all_findings if f["result"] == "Meets standard")
        fails = sum(1 for f in all_findings if f["result"] == "Does not meet standard")
        cannot = sum(1 for f in all_findings if f["result"] == "Cannot assess")

        if not analyses:
            overall = "Cannot assess — no repetitions detected."
        elif fails > 0:
            overall = f"{fails} criterion/criteria do not meet standard; {meets} meet standard; {cannot} cannot be assessed."
        elif meets > 0:
            overall = f"All {meets} assessable criteria meet standard; {cannot} cannot be assessed from this view."
        else:
            overall = f"All {cannot} criteria returned 'Cannot assess'. Insufficient data."

        report = {
            "video": {
                "filename": getattr(uploaded_file, "name", "unknown"),
                "duration_seconds": round(frame_index / fps, 2),
                "fps": round(fps, 3),
                "frame_width": frame_w,
                "frame_height": frame_h,
                "processed_frames": frame_index,
            },
            "overall_summary": overall,
            "repetition_count": len(analyses),
            "barbell_tracking": bar_tracking_info,
            "limitations": [
                "Joint angles are 2D image-plane estimates; bilateral geometry uses approximate MediaPipe world landmarks, not calibrated 3D measurements.",
                "Squat depth compares hip and knee landmarks; it does not directly locate the clothing crease or patella boundary.",
                "Stance width, toe-out angle, and knee-to-foot alignment are informational estimates only; their statuses remain Cannot assess until verified acceptance ranges are available.",
                "An oblique camera may reduce the reliability of measurements designed for a side view.",
                "Barbell tracking requires a manually placed ROI and may drift if the bar is obscured.",
            ],
            "source_document": standards.get("source_document", ""),
            "repetitions": analyses,
            "output_paths": {
                "annotated_video": str(annotated_path),
                "report_json": str(report_path),
            },
        }

        with report_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        return report

    finally:
        if cap:
            cap.release()
        if writer:
            writer.release()
        if detector:
            detector.close()
        if input_path.exists():
            input_path.unlink(missing_ok=True)
