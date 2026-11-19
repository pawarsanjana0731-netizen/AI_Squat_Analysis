"""Video frame annotation module.

Renders visual overlays onto frames including:
- Pose skeleton (shoulder-hip-knee-ankle chain)
- Landmark point markers with labels and visibility indication
- Measurement text overlays (knee angle, back angle)
- Barbell bounding box and label
- Barbell movement path drawn as a trailing line
- Midfoot reference marker
- Hip-knee depth indicator
"""

import cv2
import numpy as np


SKELETON_CONNECTIONS = [
    ("shoulder", "hip"),
    ("hip", "knee"),
    ("knee", "ankle"),
    ("ankle", "heel"),
    ("heel", "foot_index"),
]

# Color palette (BGR)
COLORS = {
    "skeleton":      (100, 220, 100),   # green
    "landmark":      (0,   180, 255),   # orange
    "barbell":       (255, 100, 30),    # blue-orange
    "bar_path":      (0,   200, 255),   # yellow
    "midfoot":       (255, 0,   200),   # magenta
    "depth_ok":      (100, 220, 100),   # green
    "depth_fail":    (50,  50,  220),   # red
    "text_primary":  (255, 255, 255),   # white
    "text_shadow":   (0,   0,   0),     # black
}


def _draw_text(frame, text: str, position: tuple, font_scale: float = 0.55, thickness: int = 1, color=None):
    """Draw text with a black shadow for readability."""
    if color is None:
        color = COLORS["text_primary"]
    x, y = int(position[0]), int(position[1])
    cv2.putText(frame, text, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX, font_scale, COLORS["text_shadow"], thickness + 1, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)


def annotate_frame(
    frame: np.ndarray,
    pose: dict,
    measurements: dict,
    barbell: dict,
    bar_path: list,
    rep_index: int = None,
    is_bottom_frame: bool = False,
) -> np.ndarray:
    """Create an annotated copy of the frame with all visual overlays."""
    annotated = frame.copy()
    points = pose.get("points", {}) if pose else {}

    # --- Barbell Path ---
    if len(bar_path) >= 2:
        path_pts = [(int(round(x)), int(round(y))) for x, y in bar_path]
        for a, b in zip(path_pts, path_pts[1:]):
            cv2.line(annotated, a, b, COLORS["bar_path"], 2, lineType=cv2.LINE_AA)

    # --- Midfoot marker ---
    midfoot = points.get("midfoot")
    if midfoot:
        mf_x = int(round(midfoot["x"]))
        mf_y = int(round(midfoot["y"]))
        cv2.circle(annotated, (mf_x, mf_y), 7, COLORS["midfoot"], -1)
        _draw_text(annotated, "Midfoot", (mf_x + 8, mf_y - 4), font_scale=0.4, color=COLORS["midfoot"])

    # --- Skeleton ---
    for joint_a, joint_b in SKELETON_CONNECTIONS:
        if joint_a in points and joint_b in points:
            pt_a = (int(round(points[joint_a]["x"])), int(round(points[joint_a]["y"])))
            pt_b = (int(round(points[joint_b]["x"])), int(round(points[joint_b]["y"])))
            cv2.line(annotated, pt_a, pt_b, COLORS["skeleton"], 2, lineType=cv2.LINE_AA)

    # --- Landmark dots and labels ---
    for name, pt in points.items():
        px, py = int(round(pt["x"])), int(round(pt["y"]))
        is_observed = pt.get("is_observed", True)
        color = COLORS["landmark"] if is_observed else (160, 160, 160)
        cv2.circle(annotated, (px, py), 5, color, -1)
        if name not in ("midfoot", "heel", "foot_index", "ear", "eye"):
            _draw_text(annotated, name, (px + 7, py - 4), font_scale=0.4)

    # --- Hip depth indicator vs. Knee ---
    hip = points.get("hip")
    knee = points.get("knee")
    if hip and knee:
        hip_px = (int(round(hip["x"])), int(round(hip["y"])))
        knee_level_px = (int(round(hip["x"])) + 20, int(round(knee["y"])))
        # Horizontal line at knee level
        cv2.line(annotated, (hip_px[0] - 20, int(round(knee["y"]))), (hip_px[0] + 60, int(round(knee["y"]))), (200, 200, 50), 1, cv2.LINE_AA)
        # Vertical drop indicator
        is_at_depth = hip["y"] >= knee["y"]
        indicator_color = COLORS["depth_ok"] if is_at_depth else COLORS["depth_fail"]
        cv2.line(annotated, hip_px, (hip_px[0], int(round(knee["y"]))), indicator_color, 1, lineType=cv2.LINE_AA)

    # --- Barbell bounding box ---
    if barbell:
        bx, by, bw, bh = barbell["box"]
        cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), COLORS["barbell"], 2)
        cx = int(round(barbell["center"][0]))
        cy = int(round(barbell["center"][1]))
        cv2.circle(annotated, (cx, cy), 4, COLORS["barbell"], -1)
        conf_pct = int(barbell.get("confidence", 0.0) * 100)
        _draw_text(annotated, f"Bar ({conf_pct}%)", (bx, max(16, by - 8)), font_scale=0.45, color=COLORS["barbell"])

    # --- Measurement text overlays ---
    text_y = 24
    knee_angle = measurements.get("knee_angle_degrees")
    if knee_angle is not None:
        _draw_text(annotated, f"Knee: {knee_angle:.1f} deg", (10, text_y))
        text_y += 20

    back_angle = measurements.get("back_angle_from_horizontal_degrees")
    if back_angle is not None:
        _draw_text(annotated, f"Back/horiz: {back_angle:.1f} deg", (10, text_y))
        text_y += 20

    hip_angle = measurements.get("hip_angle_degrees")
    if hip_angle is not None:
        _draw_text(annotated, f"Hip: {hip_angle:.1f} deg", (10, text_y))
        text_y += 20

    # Rep label
    if rep_index is not None:
        label = f"Rep {rep_index}"
        if is_bottom_frame:
            label += " - BOTTOM"
        label_color = (0, 220, 255) if is_bottom_frame else COLORS["text_primary"]
        h, w = annotated.shape[:2]
        _draw_text(annotated, label, (w - 180, 26), font_scale=0.65, thickness=2, color=label_color)

    return annotated
