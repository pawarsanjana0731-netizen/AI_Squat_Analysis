"""Repetition detection module.

Finds squat repetitions by identifying peaks in the hip vertical position signal.
In OpenCV image coordinates, the y-axis increases downward, so the hip
descending into a squat produces a local MAXIMUM in y-values.

Each detected repetition includes:
- start_frame: Frame index near the top (pre-descent)
- bottom_frame: Frame index at peak hip y (deepest point)
- end_frame: Frame index near the top (post-ascent)
"""

from typing import Any, Dict, List, Optional


def detect_repetitions(
    hip_y_values: List[Optional[float]],
    fps: float,
    frame_height: int,
) -> List[Dict[str, Any]]:
    """Detect squat repetition peaks in the hip vertical position signal.

    Args:
        hip_y_values: Per-frame hip y-coordinate (or None if no landmark detected).
        fps: Frames per second of the video.
        frame_height: Video frame height in pixels.

    Returns:
        List of repetition dictionaries with start, bottom, and end frames.
    """
    if len(hip_y_values) < 10:
        return []

    valid_indices = [i for i, v in enumerate(hip_y_values) if v is not None]
    if len(valid_indices) < 5:
        return []

    valid_values = [hip_y_values[i] for i in valid_indices]
    value_range = max(valid_values) - min(valid_values)

    # Minimum prominence to consider a valid squat peak:
    # At least 5% of frame height, also scaled to observed range
    min_prominence = max(
        frame_height * 0.05,
        value_range * 0.15,
    )

    # Minimum time between adjacent peak detections: 0.7 seconds
    min_separation_frames = max(1, int(fps * 0.7))

    # Search window for top/bottom around peaks: 1.5 seconds
    search_radius = max(3, int(fps * 1.5))

    peaks = []
    for i in range(1, len(hip_y_values) - 1):
        v = hip_y_values[i]
        if v is None:
            continue

        # Simple local maximum (descending = higher y in screen coordinates)
        prev_v = hip_y_values[i - 1]
        next_v = hip_y_values[i + 1]
        if prev_v is None or next_v is None:
            continue
        if v < prev_v or v < next_v:
            continue

        # Ensure prominence versus surroundings
        left_window = [hip_y_values[j] for j in range(max(0, i - search_radius), i) if hip_y_values[j] is not None]
        right_window = [hip_y_values[j] for j in range(i + 1, min(len(hip_y_values), i + search_radius + 1)) if hip_y_values[j] is not None]
        if not left_window or not right_window:
            continue

        prom = min(v - min(left_window), v - min(right_window))
        if prom < min_prominence:
            continue

        # Enforce minimum separation between peaks
        if peaks and (i - peaks[-1]) < min_separation_frames:
            if v > hip_y_values[peaks[-1]]:
                peaks[-1] = i
            continue

        peaks.append(i)

    reps = []
    for peak_idx in peaks:
        # Find start (top - lowest hip y before peak)
        left_range = range(max(0, peak_idx - search_radius), peak_idx)
        left_valid = [(j, hip_y_values[j]) for j in left_range if hip_y_values[j] is not None]
        # Find end (top - lowest hip y after peak)
        right_range = range(peak_idx + 1, min(len(hip_y_values), peak_idx + search_radius + 1))
        right_valid = [(j, hip_y_values[j]) for j in right_range if hip_y_values[j] is not None]

        if not left_valid or not right_valid:
            continue

        start_frame = min(left_valid, key=lambda t: t[1])[0]
        end_frame = min(right_valid, key=lambda t: t[1])[0]

        reps.append({
            "repetition": len(reps) + 1,
            "start_frame": start_frame,
            "bottom_frame": peak_idx,
            "end_frame": end_frame,
        })

    return reps
