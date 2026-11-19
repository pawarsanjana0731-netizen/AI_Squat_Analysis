"""Body landmark detection module using MediaPipe Pose.

Extracts side-view human body landmarks including:
- Shoulder, Hip, Knee, Ankle (primary joints)
- Heel, Foot Index (Toe) for calculating Midfoot balance reference
- Ear and Eye for estimating head and eye gaze direction
"""

from typing import Any, Dict, Optional
import cv2
import mediapipe as mp


class PoseDetector:
    """Detects and tracks human body landmarks from video frames."""

    TARGET_LANDMARKS = {
        "shoulder": "SHOULDER",
        "hip": "HIP",
        "knee": "KNEE",
        "ankle": "ANKLE",
        "heel": "HEEL",
        "foot_index": "FOOT_INDEX",
        "ear": "EAR",
        "eye": "EYE",
    }

    def __init__(self, min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
        self._pose_api = mp.solutions.pose
        self._pose = self._pose_api.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def detect(self, frame) -> Optional[Dict[str, Any]]:
        """Process a BGR frame and return detected side-view landmarks."""
        height, width = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._pose.process(rgb_frame)
        if not result.pose_landmarks:
            return None

        raw_landmarks = result.pose_landmarks.landmark
        sides_data = {}

        for side in ("left", "right"):
            side_prefix = side.upper()
            points = {}
            for name, landmark_suffix in self.TARGET_LANDMARKS.items():
                attr_name = f"{side_prefix}_{landmark_suffix}"
                landmark_enum = getattr(self._pose_api.PoseLandmark, attr_name, None)
                if landmark_enum is not None:
                    item = raw_landmarks[landmark_enum.value]
                    points[name] = {
                        "x": round(float(item.x * width), 2),
                        "y": round(float(item.y * height), 2),
                        "visibility": round(float(item.visibility), 3),
                        "is_observed": bool(item.visibility >= 0.5),
                    }
            
            # Compute Midfoot estimate if heel and toe (foot_index) are visible
            heel = points.get("heel")
            toe = points.get("foot_index")
            if heel and toe and heel["is_observed"] and toe["is_observed"]:
                midfoot_x = round((heel["x"] + toe["x"]) / 2.0, 2)
                midfoot_y = round((heel["y"] + toe["y"]) / 2.0, 2)
                points["midfoot"] = {
                    "x": midfoot_x,
                    "y": midfoot_y,
                    "visibility": round(min(heel["visibility"], toe["visibility"]), 3),
                    "is_observed": False,  # Estimated from heel & toe
                    "type": "estimated_midpoint",
                }
            elif heel and heel["is_observed"]:
                # Fallback estimate near heel
                points["midfoot"] = {
                    "x": heel["x"],
                    "y": heel["y"],
                    "visibility": heel["visibility"],
                    "is_observed": False,
                    "type": "estimated_heel_fallback",
                }

            sides_data[side] = points

        # Choose the dominant side based on visibility of core leg joints (hip, knee, ankle)
        def score_side(pts: Dict[str, Any]) -> float:
            core = [pts[k]["visibility"] for k in ("hip", "knee", "ankle") if k in pts]
            return sum(core) / max(1, len(core))

        dominant_side = max(sides_data, key=lambda s: score_side(sides_data[s]))
        dominant_points = sides_data[dominant_side]
        avg_confidence = score_side(dominant_points)

        return {
            "side": dominant_side,
            "confidence": round(avg_confidence, 3),
            "points": dominant_points,
        }

    def close(self):
        self._pose.close()
