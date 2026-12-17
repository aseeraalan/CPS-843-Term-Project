"""Paired 2D/3D research analysis, independent of game outcomes."""
import csv
import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np

from .pose_utils import (side_indices, all_visible, valid_world, to_pixels,
                         to_world, calculate_angle, calculate_angle_3d)
from .shot_detector import ShotDetector, WorldShotDetector, READY, SET

PREP_WINDOW = 0.75
FOLLOW_WINDOW = 0.35
MAX_FOLLOW_GAP = 0.15
RELEASE_EXTENSION_TARGET = 160.0  # provisional feedback, not a detection gate


def clean(value):
    """Strict JSON; absent/undefined metrics are null, never zero."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def sample_pose(landmarks, t, w, h, hand, world):
    idx = side_indices(hand)
    required = [idx[k] for k in ("shoulder", "other_shoulder", "elbow", "wrist", "nose")]
    visible = valid_world if world else all_visible
    point = to_world if world else to_pixels
    angle = calculate_angle_3d if world else calculate_angle
    if landmarks is None or not visible(landmarks, required):
        return None
    p = {k: point(landmarks, i, w, h) for k, i in idx.items()}
    sw = np.linalg.norm(p["shoulder"] - p["other_shoulder"])
    if not np.isfinite(sw) or sw <= 1e-6:
        return None
    elbow = angle(p["shoulder"], p["elbow"], p["wrist"])
    if not np.isfinite(elbow):
        return None
    knee = None
    if visible(landmarks, [idx[k] for k in ("hip", "knee", "ankle")]):
        knee = angle(p["hip"], p["knee"], p["ankle"])
        if not np.isfinite(knee):
            knee = None
    return dict(t=t, elbow_angle=elbow, knee_angle=knee,
                wrist_height=float((p["shoulder"][1] - p["wrist"][1]) / sw),
                wrist_above_nose=bool(p["wrist"][1] < p["nose"][1]))


class PhaseTracker:
    """Measure four phases without changing the baseline detector's decisions."""
    def __init__(self):
        self.prep = deque()
        self.preparation = None
        self.set_sample = None
        self.pending = None

    def finish(self, complete=False):
        if self.pending is None:
            return None
        shot = self.pending
        self.pending = None
        follow = shot.pop("_follow")
        # A full observation needs continuous visible samples through the window.
        observed = follow["observed_until"] - shot["t"]
        known = complete and not follow["gap"] and observed >= FOLLOW_WINDOW - 1e-6
        shot["follow_through"] = {
            "status": "pass" if known and follow["held"] else
                      "fail" if known else "unavailable",
            "observed_seconds": observed,
            "window_seconds": FOLLOW_WINDOW,
            "min_elbow_angle": follow["min_elbow"],
            "feedback": "Observation incomplete" if not known else
                        "Extension held" if follow["held"] else "Extension not held",
        }
        return shot

    def update(self, detector, previous, sample, event, t, frame):
        completed = []
        if self.pending:
            follow = self.pending["_follow"]
            elapsed = t - self.pending["t"]
            if t - follow["last_t"] > MAX_FOLLOW_GAP or sample is None:
                follow["gap"] = True
            follow["last_t"] = t
            # The first sample at/after the end of the target window closes it.
            if sample is not None:
                follow["observed_until"] = t
                follow["min_elbow"] = min(follow["min_elbow"], sample["elbow_angle"])
                follow["held"] &= sample["elbow_angle"] >= 145 and sample["wrist_above_nose"]
            if elapsed >= FOLLOW_WINDOW:
                completed.append(self.finish(True))
        if previous == READY and detector.state == SET:
            # Select the deepest visible knee bend in the preceding 0.75 s.
            candidates = [s for s in self.prep if t - s["t"] <= PREP_WINDOW]
            knees = [s for s in candidates if s["knee_angle"] is not None]
            self.preparation = min(knees, key=lambda s: s["knee_angle"]) if knees else (
                candidates[-1] if candidates else None)
            self.set_sample = None
        if detector.state == SET and sample is not None and detector.set_form is not None:
            err = abs(sample["elbow_angle"] - 90)
            if abs(err - detector.set_form_err) < 1e-8 and self.set_sample is None:
                self.set_sample = sample
            elif self.set_sample is not None and err < abs(self.set_sample["elbow_angle"] - 90):
                self.set_sample = sample
        if detector.state == READY and previous == SET:
            self.preparation = self.set_sample = None
            self.prep.clear()
        if detector.state == READY and sample is not None and sample["wrist_height"] <= 0:
            self.prep.append(sample)
        while self.prep and t - self.prep[0]["t"] > PREP_WINDOW:
            self.prep.popleft()
        if event:
            if self.pending:
                completed.append(self.finish())
            preparation = self.preparation
            knee = preparation["knee_angle"] if preparation else None
            self.pending = {
                "frame": frame, "t": event.t,
                "preparation": {"sample": preparation,
                                "status": "unavailable" if knee is None else
                                "pass" if 150 <= knee <= 175 else "fail",
                                "feedback": "Knee angle unavailable" if knee is None else
                                "Knee bend in target range" if 150 <= knee <= 175 else
                                "Knee bend outside target range"},
                "set_point": {"sample": self.set_sample, "score": event.form.score,
                              "metrics": event.form.metrics, "issues": event.form.issues},
                "release": {"elbow_angle": event.release_elbow_angle,
                            "height_shoulder_widths": event.release_height,
                            "peak_upward_speed": event.power,
                            "set_duration": event.set_duration,
                            "status": "pass" if event.release_elbow_angle >= RELEASE_EXTENSION_TARGET else "fail",
                            "feedback": "Extension target met" if event.release_elbow_angle >= RELEASE_EXTENSION_TARGET
                                        else "Extension below target"},
                "_follow": {"last_t": t, "observed_until": t, "held": True,
                            "gap": False, "min_elbow": event.release_elbow_angle},
            }
            self.preparation = self.set_sample = None
            self.prep.clear()
        return completed


class PoseComparison:
    """One image stream, two independent detectors, same timestamp and hand."""
    def __init__(self, directory, hand="right", participant="unknown", view="unknown"):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.hand = hand
        self.detectors = {"2d": ShotDetector(hand), "3d": WorldShotDetector(hand)}
        self.trackers = {m: PhaseTracker() for m in self.detectors}
        self.counts = dict.fromkeys(self.detectors, 0)
        self.latest = dict.fromkeys(self.detectors)
        self.meta = {"participant": participant, "view": view, "hand": hand}
        self.frames = self.dir.joinpath("comparison_frames.csv").open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.frames, fieldnames=[
            "frame", "t", "mode", "valid", "state", "elbow_angle",
            "knee_angle", "upward_speed", "pose_ms", "analysis_ms", "detected"])
        self.writer.writeheader()
        self.shots = self.dir.joinpath("comparison_shots.jsonl").open("w", encoding="utf-8")
        self.closed = False

    def _save(self, mode, shot):
        if shot is not None:
            shot = clean({"mode": mode, "hand": self.hand, **shot})
            self.shots.write(json.dumps(shot, allow_nan=False) + "\n")
            self.shots.flush()
            self.latest[mode] = shot

    def set_hand(self, hand):
        if hand != self.hand:
            for mode, tracker in self.trackers.items():
                self._save(mode, tracker.finish())
            for detector in self.detectors.values():
                detector.set_hand(hand)
            self.trackers = {m: PhaseTracker() for m in self.detectors}
            self.hand = hand
            self.meta["hand_changed"] = True

    def update(self, landmarks, world_landmarks, t, frame, w, h, pose_ms=None):
        for mode, detector in self.detectors.items():
            start = time.perf_counter()
            lm = landmarks if mode == "2d" else world_landmarks
            previous = detector.state
            event = detector.update(lm, t, w, h)
            sample = sample_pose(lm, t, w, h, self.hand, mode == "3d")
            valid = sample is not None and not detector.debug.get("hidden")
            if not valid:
                sample = None
            for shot in self.trackers[mode].update(detector, previous, sample, event, t, frame):
                self._save(mode, shot)
            self.counts[mode] += int(event is not None)
            self.writer.writerow(dict(frame=frame, t=t, mode=mode, valid=int(valid),
                state=detector.state, elbow_angle=sample["elbow_angle"] if sample else "",
                knee_angle=sample["knee_angle"] if sample else "",
                upward_speed=detector.upward_speed if valid else "",
                pose_ms=pose_ms, analysis_ms=(time.perf_counter() - start) * 1000,
                detected=int(event is not None)))

    def close(self):
        if self.closed:
            return
        for mode, tracker in self.trackers.items():
            self._save(mode, tracker.finish())
        self.frames.close()
        self.shots.close()
        self.dir.joinpath("comparison_meta.json").write_text(
            json.dumps(self.meta, indent=2), encoding="utf-8")
        self.closed = True
