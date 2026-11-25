import numpy as np
import mediapipe as mp

mp_pose = mp.solutions.pose
PL = mp_pose.PoseLandmark


def calculate_angle(a, b, c):
    """Interior angle ABC in degrees (0-180)."""
    a, b, c = np.asarray(a, float), np.asarray(b, float), np.asarray(c, float)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(np.degrees(radians))
    if angle > 180.0:
        angle = 360.0 - angle
    return float(angle)


def side_indices(hand):
    """Landmark indices for the shooting side and the opposite shoulder."""
    s = "RIGHT" if hand == "right" else "LEFT"
    o = "LEFT" if hand == "right" else "RIGHT"
    return {
        "shoulder": PL[f"{s}_SHOULDER"].value,
        "elbow": PL[f"{s}_ELBOW"].value,
        "wrist": PL[f"{s}_WRIST"].value,
        "hip": PL[f"{s}_HIP"].value,
        "knee": PL[f"{s}_KNEE"].value,
        "ankle": PL[f"{s}_ANKLE"].value,
        "other_shoulder": PL[f"{o}_SHOULDER"].value,
        "nose": PL.NOSE.value,
    }


def to_pixels(landmarks, idx, width, height):
    """Landmark position in pixels. MediaPipe normalises x by width and y by
    height separately, so angles must be measured in pixel space."""
    lm = landmarks[idx]
    return np.array([lm.x * width, lm.y * height], dtype=float)


def all_visible(landmarks, idxs, threshold=0.5):
    return all(getattr(landmarks[i], "visibility", 1.0) >= threshold for i in idxs)
