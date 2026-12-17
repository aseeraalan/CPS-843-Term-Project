"""Shooting-form scoring, adapted from Basketball_Shooting_Form_Correction.py.

Changes from the original analyzer:
  * angles are computed in pixel space (normalised MediaPipe x/y have different scales),
  * distance thresholds are expressed in shoulder widths so they don't depend on how far
    the player stands from the camera,
  * either hand can be the shooting hand,
  * every check reports a machine-readable issue code for logging.
"""
from dataclasses import dataclass, field

import numpy as np

from .pose_utils import all_visible, calculate_angle, side_indices, to_pixels, to_world, calculate_angle_3d, valid_world

ELBOW_RANGE = (85.0, 100.0)
KNEE_RANGE = (150.0, 175.0)
SHOULDER_TILT_MAX = 0.20   # shoulder widths
ELBOW_FLARE_MAX = 0.30     # shoulder widths
HIP_OFFSET_MAX = 0.50      # shoulder widths

PENALTIES = {
    "elbow_closed": 15,
    "elbow_open": 15,
    "shoulders_uneven": 10,
    "wrist_low": 15,
    "elbow_flare": 20,
    "body_off_center": 10,
    "knees_straight": 10,
    "knees_deep": 5,
}


@dataclass
class FormResult:
    score: int
    feedback: list = field(default_factory=list)
    corrections: list = field(default_factory=list)
    issues: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


def analyze_shooting_form(landmarks, width, height, hand="right"):
    return _analyze(landmarks, width, height, hand, False)


def analyze_shooting_form_3d(landmarks, width=None, height=None, hand="right"):
    """Apply the same set-point penalties using world geometry.

    Flare/hip alignment use the horizontal shoulder axis rather than camera x.
    Returns None for unreliable or geometrically degenerate upper-body data.
    """
    idx = side_indices(hand)
    required = [idx[k] for k in ("shoulder", "other_shoulder", "elbow", "wrist")]
    if not valid_world(landmarks, required):
        return None
    return _analyze(landmarks, width, height, hand, True)


def _analyze(landmarks, width, height, hand, world):
    idx = side_indices(hand)
    point = to_world if world else to_pixels
    angle = calculate_angle_3d if world else calculate_angle
    visible = valid_world if world else all_visible
    p = {k: point(landmarks, i, width, height) for k, i in idx.items()}
    axis = p["shoulder"] - p["other_shoulder"]
    if world:
        axis[1] = 0
        if np.linalg.norm(axis) <= 1e-6:
            return None
        axis /= np.linalg.norm(axis)
    lateral = lambda a, b: abs(float(np.dot(a - b, axis))) if world else abs(a[0] - b[0])
    shoulder_width = max(np.linalg.norm(p["shoulder"] - p["other_shoulder"]), 1e-6)

    result = FormResult(score=100)

    def fail(issue, feedback, correction=None):
        result.issues.append(issue)
        result.feedback.append(feedback)
        if correction:
            result.corrections.append(correction)
        result.score -= PENALTIES[issue]

    elbow_angle = angle(p["shoulder"], p["elbow"], p["wrist"])
    if world and not np.isfinite(elbow_angle):
        return None
    if ELBOW_RANGE[0] <= elbow_angle <= ELBOW_RANGE[1]:
        result.feedback.append("Elbow angle: good")
    elif elbow_angle < ELBOW_RANGE[0]:
        fail("elbow_closed", "Elbow angle: too closed", "Open your elbow to about 90 deg")
    else:
        fail("elbow_open", "Elbow angle: too open", "Bend your elbow to about 90 deg")

    shoulder_tilt = abs(p["shoulder"][1] - p["other_shoulder"][1]) / shoulder_width
    if shoulder_tilt < SHOULDER_TILT_MAX:
        result.feedback.append("Shoulders: level")
    else:
        fail("shoulders_uneven", "Shoulders: uneven", "Keep your shoulders level")

    wrist_above_elbow = bool(p["wrist"][1] < p["elbow"][1])
    if wrist_above_elbow:
        result.feedback.append("Wrist position: good")
    else:
        fail("wrist_low", "Wrist position: too low", "Raise your wrist above your elbow")

    elbow_flare = lateral(p["elbow"], p["shoulder"]) / shoulder_width
    if elbow_flare < ELBOW_FLARE_MAX:
        result.feedback.append("Arm alignment: good")
    else:
        fail("elbow_flare", "Arm alignment: elbow flaring", "Keep your elbow under the ball")

    hip_offset = float("nan")
    if visible(landmarks, [idx["hip"]]):
        hip_offset = lateral(p["hip"], p["shoulder"]) / shoulder_width
        if hip_offset < HIP_OFFSET_MAX:
            result.feedback.append("Body alignment: good")
        else:
            fail("body_off_center", "Body alignment: off-center", "Square your body to the basket")
    else:
        result.feedback.append("Body alignment: hips not visible")

    knee_angle = float("nan")
    if visible(landmarks, [idx["hip"], idx["knee"], idx["ankle"]]):
        knee_angle = angle(p["hip"], p["knee"], p["ankle"])
        if world and not np.isfinite(knee_angle):
            result.feedback.append("Knee bend: unavailable")
        elif KNEE_RANGE[0] <= knee_angle <= KNEE_RANGE[1]:
            result.feedback.append("Knee bend: good")
        elif knee_angle > KNEE_RANGE[1]:
            fail("knees_straight", "Knee bend: too straight", "Bend your knees for power")
        else:
            fail("knees_deep", "Knee bend: very deep")
    else:
        result.feedback.append("Knee bend: legs not visible")

    result.score = max(0, result.score)
    result.metrics = {
        "elbow_angle": elbow_angle,
        "knee_angle": knee_angle,
        "shoulder_tilt": shoulder_tilt,
        "elbow_flare": elbow_flare,
        "hip_offset": hip_offset,
        "wrist_above_elbow": wrist_above_elbow,
        ("shoulder_width_m" if world else "shoulder_width_px"): float(shoulder_width),
    }
    return result
