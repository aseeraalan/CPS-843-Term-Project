import csv
import json
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
LOG_DIR = ROOT / "logs"
HIGHSCORES_PATH = DATA_DIR / "highscores.json"
CONFIG_PATH = DATA_DIR / "config.json"
MAX_HIGHSCORES = 10

DEFAULT_CONFIG = {"hand": "right", "target_power": 4.0, "calibrated": False}


def _read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_config():
    return {**DEFAULT_CONFIG, **_read_json(CONFIG_PATH, {})}


def save_config(config):
    _write_json(CONFIG_PATH, config)


def load_highscores():
    return _read_json(HIGHSCORES_PATH, [])


def qualifies(score, highscores):
    if score <= 0:
        return False
    return len(highscores) < MAX_HIGHSCORES or score > highscores[-1]["score"]


def add_highscore(name, score, makes, attempts):
    scores = load_highscores()
    scores.append({
        "name": name or "PLAYER",
        "score": score,
        "makes": makes,
        "attempts": attempts,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
    })
    scores.sort(key=lambda s: s["score"], reverse=True)
    scores = scores[:MAX_HIGHSCORES]
    _write_json(HIGHSCORES_PATH, scores)
    return scores


SHOT_FIELDS = [
    "session_id", "mode", "shot_idx", "frame_idx", "t_release", "level", "hand",
    "form_score", "issues", "elbow_angle_set", "knee_angle_set", "shoulder_tilt",
    "elbow_flare", "hip_offset", "wrist_above_elbow", "release_elbow_angle",
    "release_height", "set_duration", "power", "target_power", "arc_deg",
    "power_error", "noise_sd", "speed_mult", "launch_x", "launch_y", "hoop_x", "hoop_y",
    "outcome", "swish", "rim_touches", "board_touch", "points", "streak_after",
]
EVENT_FIELDS = ["frame_idx", "t", "type"]
DEBUG_FIELDS = ["frame_idx", "t", "state", "hidden", "elbow", "wrist_above_shoulder",
                "wrist_above_nose", "speed", "peak"]


class SessionLogger:
    """Writes one folder per run: shots.csv, events.csv and session.json."""

    def __init__(self, settings):
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = LOG_DIR / self.session_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.settings = settings
        self.started = time.time()

        self._shots_file = open(self.dir / "shots.csv", "w", newline="", encoding="utf-8")
        self._shots = csv.DictWriter(self._shots_file, fieldnames=SHOT_FIELDS)
        self._shots.writeheader()

        self._events_file = open(self.dir / "events.csv", "w", newline="", encoding="utf-8")
        self._events = csv.DictWriter(self._events_file, fieldnames=EVENT_FIELDS)
        self._events.writeheader()

        self._debug_file = open(self.dir / "debug.csv", "w", newline="", encoding="utf-8")
        self._debug = csv.DictWriter(self._debug_file, fieldnames=DEBUG_FIELDS, extrasaction="ignore")
        self._debug.writeheader()

        self.frames = 0
        self.frames_with_pose = 0
        self.pose_ms_total = 0.0
        self.loop_ms_total = 0.0

    def log_frame(self, has_pose, pose_ms, loop_ms):
        self.frames += 1
        self.frames_with_pose += int(has_pose)
        self.pose_ms_total += pose_ms
        self.loop_ms_total += loop_ms

    def log_event(self, frame_idx, t, kind):
        self._events.writerow({"frame_idx": frame_idx, "t": f"{t:.4f}", "type": kind})
        self._events_file.flush()

    def log_debug(self, frame_idx, t, debug):
        row = {"frame_idx": frame_idx, "t": f"{t:.4f}", **debug}
        row["hidden"] = ";".join(debug.get("hidden", []))
        for k in ("elbow", "speed", "peak"):
            if k in row:
                row[k] = f"{row[k]:.2f}"
        self._debug.writerow(row)

    def log_shot(self, row):
        row = {"session_id": self.session_id, **row}
        self._shots.writerow({k: row.get(k, "") for k in SHOT_FIELDS})
        self._shots_file.flush()

    def close(self):
        n = max(self.frames, 1)
        summary = {
            "session_id": self.session_id,
            "settings": self.settings,
            "frames": self.frames,
            "pose_detection_rate": self.frames_with_pose / n,
            "mean_pose_ms": self.pose_ms_total / n,
            "mean_loop_ms": self.loop_ms_total / n,
            "mean_fps": 1000.0 * n / max(self.loop_ms_total, 1e-6),
            "wall_seconds": time.time() - self.started,
        }
        _write_json(self.dir / "session.json", summary)
        self._shots_file.close()
        self._events_file.close()
        self._debug_file.close()
