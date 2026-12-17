"""Detects shooting motions from a stream of pose landmarks.

State machine:
    READY    -> SET       wrist rises above the shoulder with the elbow bent (set point)
    SET      -> release   elbow extends, wrist passes above the nose, wrist moving up fast
    release  -> COOLDOWN  a ShotEvent is emitted
    COOLDOWN -> READY     the arm comes back down (or a timeout passes)

Form is scored on the SET frame whose elbow angle is closest to 90 degrees, which is
the moment the original analyzer's rules were written for.
"""
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .form_analysis import FormResult, analyze_shooting_form, analyze_shooting_form_3d
from .pose_utils import calculate_angle, side_indices, to_pixels, to_world, calculate_angle_3d, valid_world

READY, SET, COOLDOWN = "READY", "SET", "COOLDOWN"


@dataclass
class ShotEvent:
    t: float
    form: FormResult
    power: float                 # peak upward wrist speed, shoulder widths / second
    release_elbow_angle: float
    release_height: float        # wrist height above the nose, shoulder widths
    release_wrist_px: np.ndarray  # in the unmirrored camera frame
    set_duration: float


class ShotDetector:
    point = staticmethod(to_pixels)
    angle = staticmethod(calculate_angle)
    form_analysis = staticmethod(analyze_shooting_form)

    def missing(self, landmarks, index):
        return landmarks is None or getattr(landmarks[index], "visibility", 1.0) < 0.5

    def wrist_for_event(self, p):
        return p["wrist"].copy()

    def __init__(self, hand="right", set_elbow_max=120.0, release_elbow_min=145.0,
                 min_upward_speed=1.5, smoothing=0.5, velocity_window=0.12, max_velocity_span=0.35,
                 cooldown=0.5, cooldown_timeout=3.0, lost_timeout=0.5):
        self.hand = hand
        self.set_elbow_max = set_elbow_max
        self.release_elbow_min = release_elbow_min
        self.min_upward_speed = min_upward_speed
        self.smoothing = smoothing
        self.velocity_window = velocity_window
        self.max_velocity_span = max_velocity_span
        self.cooldown = cooldown
        self.cooldown_timeout = cooldown_timeout
        self.lost_timeout = lost_timeout
        self.reset()

    def reset(self):
        self.state = READY
        self.history = deque()      # (t, smoothed wrist px, shoulder width px)
        self.speed_history = deque()  # (t, upward wrist speed)
        self.smoothed_wrist = None
        self.set_start = 0.0
        self.set_form = None
        self.set_form_err = float("inf")
        self.release_t = 0.0
        self.last_seen = None
        self.elbow_angle = 0.0
        self.upward_speed = 0.0
        self.debug = {}

    def set_hand(self, hand):
        self.hand = hand
        self.reset()

    def _upward_speed(self, t):
        """Least-squares slope of wrist height over the last velocity_window seconds.

        Low-FPS webcams may deliver fewer than 3 frames per window, so fall back to the
        last 3 frames as long as they span no more than max_velocity_span seconds.
        """
        pts = [(ht, w[1], sw) for ht, w, sw in self.history if t - ht <= self.velocity_window]
        if len(pts) < 3:
            pts = [(ht, w[1], sw) for ht, w, sw in list(self.history)[-3:]]
            if len(pts) < 2 or t - pts[0][0] > self.max_velocity_span:
                return 0.0
        ts = np.array([q[0] for q in pts])
        ys = np.array([q[1] for q in pts])
        sw = np.mean([q[2] for q in pts])
        if np.ptp(ts) <= 0:
            return 0.0
        slope = np.polyfit(ts - ts[0], ys, 1)[0]
        return float(-slope / sw)   # image y grows downward

    def peak_power(self, t, window=0.4):
        recent = [s for ht, s in self.speed_history if t - ht <= window]
        return max(recent) if recent else 0.0

    def update(self, landmarks, t, width, height) -> Optional[ShotEvent]:
        idx = side_indices(self.hand)
        required = [idx["shoulder"], idx["elbow"], idx["wrist"], idx["other_shoulder"], idx["nose"]]

        names = ["shoulder", "elbow", "wrist", "other_shoulder", "nose"]
        hidden = [n for n, i in zip(names, required)
                  if self.missing(landmarks, i)]
        self.debug = {"state": self.state, "hidden": hidden}

        if landmarks is None or hidden:
            if self.last_seen is not None and t - self.last_seen > self.lost_timeout:
                if self.state == SET:
                    self.state = READY
                self.history.clear()
                self.smoothed_wrist = None
            return None
        self.last_seen = t

        p = {k: self.point(landmarks, i, width, height) for k, i in idx.items()}
        sw = max(np.linalg.norm(p["shoulder"] - p["other_shoulder"]), 1e-6)

        if self.smoothed_wrist is None:
            self.smoothed_wrist = p["wrist"].copy()
        else:
            a = self.smoothing
            self.smoothed_wrist = a * p["wrist"] + (1 - a) * self.smoothed_wrist

        self.history.append((t, self.smoothed_wrist.copy(), sw))
        while self.history and t - self.history[0][0] > 1.0:
            self.history.popleft()
        self.upward_speed = self._upward_speed(t)
        self.speed_history.append((t, self.upward_speed))
        while self.speed_history and t - self.speed_history[0][0] > 1.0:
            self.speed_history.popleft()

        self.elbow_angle = self.angle(p["shoulder"], p["elbow"], p["wrist"])
        wrist_y = p["wrist"][1]
        self.debug.update({
            "elbow": self.elbow_angle,
            "wrist_above_shoulder": bool(wrist_y < p["shoulder"][1]),
            "wrist_above_nose": bool(wrist_y < p["nose"][1]),
            "speed": self.upward_speed,
            "peak": self.peak_power(t),
        })

        if self.state == READY:
            if wrist_y < p["shoulder"][1] and self.elbow_angle < self.set_elbow_max:
                self.state = SET
                self.set_start = t
                self.set_form = None
                self.set_form_err = float("inf")

        if self.state == SET:
            if self.elbow_angle < self.set_elbow_max:
                err = abs(self.elbow_angle - 90.0)
                if err < self.set_form_err:
                    form = self.form_analysis(landmarks, width, height, self.hand)
                    if form is not None:
                        self.set_form_err = err
                        self.set_form = form

            if wrist_y > p["shoulder"][1] + 0.3 * sw:
                self.state = READY
                return None

            released = (self.elbow_angle >= self.release_elbow_min
                        and wrist_y < p["nose"][1]
                        and self.peak_power(t) >= self.min_upward_speed)
            if released and self.set_form is not None:
                self.state = COOLDOWN
                self.release_t = t
                return ShotEvent(
                    t=t,
                    form=self.set_form,
                    power=self.peak_power(t),
                    release_elbow_angle=self.elbow_angle,
                    release_height=float((p["nose"][1] - wrist_y) / sw),
                    release_wrist_px=self.wrist_for_event(p),
                    set_duration=t - self.set_start,
                )

        if self.state == COOLDOWN:
            arm_down = wrist_y > p["shoulder"][1]
            elapsed = t - self.release_t
            if (arm_down and elapsed >= self.cooldown) or elapsed >= self.cooldown_timeout:
                self.state = READY

        return None


class WorldShotDetector(ShotDetector):
    """Independent research detector. Same FSM, thresholds and temporal filter.

    World landmarks are estimated in metres relative to the hip centre;
    power is vertical world wrist speed divided by 3D shoulder width.
    It is not a calibrated ball speed and must not drive the 2D game.
    """
    point = staticmethod(to_world)
    angle = staticmethod(calculate_angle_3d)
    form_analysis = staticmethod(analyze_shooting_form_3d)

    def missing(self, landmarks, index):
        return not valid_world(landmarks, [index])

    def wrist_for_event(self, p):
        # No image projection is inferred from world coordinates.
        return np.full(2, np.nan)

    def update(self, landmarks, t, width, height):
        idx = side_indices(self.hand)
        keys = ("shoulder", "other_shoulder", "elbow", "wrist", "nose")
        if valid_world(landmarks, [idx[k] for k in keys]):
            p = {k: to_world(landmarks, idx[k]) for k in keys}
            axis = p["shoulder"] - p["other_shoulder"]
            axis[1] = 0
            if (np.linalg.norm(axis) <= 1e-6 or not np.isfinite(
                    self.angle(p["shoulder"], p["elbow"], p["wrist"]))):
                landmarks = None
        # Clear stale speed as well as wrist history on world-data gaps.
        if self.last_seen is not None and t - self.last_seen > self.lost_timeout:
            self.reset()
        return super().update(landmarks, t, width, height)
