"""Barbell tracking module using optical flow over a user-selected ROI.

Tracks image features (Shi-Tomasi corners) inside a bounding rectangle
the user draws over the barbell in the first video frame.

Important limitations:
  - Feature points can drift if the barbell occludes or the region changes drastically.
  - The path is in 2D image coordinates only; this is not a 3D measurement.
  - Tracking requires the user to provide the initial ROI.
"""

from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np


class BarbellRoiTracker:
    """Tracks image features inside a user-selected barbell region using LK optical flow."""

    def __init__(self, roi: Tuple[int, int, int, int]):
        self.roi = tuple(int(v) for v in roi)
        self._prev_gray: Optional[np.ndarray] = None
        self._points: Optional[np.ndarray] = None
        self.path: List[Tuple[float, float]] = []

    def initialize(self, frame: np.ndarray) -> Optional[Dict[str, Any]]:
        """Detect corners inside the ROI region in the first frame."""
        x, y, w, h = self.roi
        frame_h, frame_w = frame.shape[:2]
        # Clamp to frame
        x = max(0, min(x, frame_w - 2))
        y = max(0, min(y, frame_h - 2))
        w = max(1, min(w, frame_w - x))
        h = max(1, min(h, frame_h - y))
        self.roi = (x, y, w, h)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = np.zeros_like(gray, dtype=np.uint8)
        mask[y:y + h, x:x + w] = 255

        self._points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=100,
            qualityLevel=0.01,
            minDistance=5,
            mask=mask,
            blockSize=7,
        )
        self._prev_gray = gray

        if self._points is None or len(self._points) < 4:
            self._points = None
            return None

        cx = x + w / 2.0
        cy = y + h / 2.0
        self.path.append((cx, cy))
        return {
            "center": (cx, cy),
            "confidence": 1.0,
            "box": (x, y, w, h),
            "point_count": int(len(self._points)),
        }

    def update(self, frame: np.ndarray) -> Optional[Dict[str, Any]]:
        """Propagate tracked feature points to the new frame."""
        if self._points is None:
            return None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, gray, self._points, None,
            winSize=(21, 21),
            maxLevel=4,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        if next_pts is None or status is None:
            self._points = None
            return None

        good_mask = status.reshape(-1) == 1
        confidence = float(np.count_nonzero(good_mask)) / max(1, len(good_mask))
        tracked = next_pts[good_mask]

        if len(tracked) < 4:
            self._points = None
            return None

        coords = tracked.reshape(-1, 2)
        cx = float(np.median(coords[:, 0]))
        cy = float(np.median(coords[:, 1]))

        bx, by, bw, bh = self.roi
        box = (int(round(cx - bw / 2)), int(round(cy - bh / 2)), bw, bh)
        self.path.append((cx, cy))
        self._points = tracked.reshape(-1, 1, 2)
        self._prev_gray = gray

        return {
            "center": (cx, cy),
            "confidence": round(confidence, 3),
            "box": box,
            "point_count": len(tracked),
        }
