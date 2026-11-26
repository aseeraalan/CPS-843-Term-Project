import math

import cv2
import numpy as np

from . import render as R
from .physics import Ball, Hoop, launch_velocity, min_feasible_angle, step
from .shot_detector import COOLDOWN, SET, ShotDetector
from .storage import add_highscore, load_highscores, qualifies, save_config

MENU, PLAYING, CALIBRATING, GAME_OVER = "MENU", "PLAYING", "CALIBRATING", "GAME_OVER"
TIMED, PRACTICE = "timed", "practice"

GAME_SECONDS = 60.0
MAKES_PER_LEVEL = 4
CALIBRATION_SHOTS = 3
FORM_BONUS_THRESHOLD = 85

# Shot outcome model: power outside the dead zone adds a systematic speed error,
# and weaker form adds random speed scatter. Long shots can still bank in off the
# backboard, so overpowering is penalised harder than underpowering.
POWER_DEAD_ZONE = 0.15
UNDERPOWER_GAIN = 0.50
OVERPOWER_GAIN = 1.00
MAX_POWER_ERROR = 0.35
BASE_NOISE_SD = 0.04
FORM_NOISE_SD = 0.30
MIN_ARC, MAX_ARC = 38.0, 55.0

# travel_x / amp_y are fractions of the frame size; freq is in Hz.
LEVELS = [
    {"travel_x": 0.00, "amp_y": 0.00, "freq": 0.00, "rim_scale": 1.00},
    {"travel_x": 0.10, "amp_y": 0.00, "freq": 0.12, "rim_scale": 1.00},
    {"travel_x": 0.15, "amp_y": 0.00, "freq": 0.18, "rim_scale": 0.95},
    {"travel_x": 0.15, "amp_y": 0.05, "freq": 0.22, "rim_scale": 0.90},
    {"travel_x": 0.18, "amp_y": 0.07, "freq": 0.28, "rim_scale": 0.85},
]


def plan_shot(event, start, target, gravity, target_power, rng, use_power=True):
    """Turn a detected shooting motion into a launch velocity for the virtual ball."""
    extension = float(np.clip((event.release_elbow_angle - 140.0) / 35.0, 0.0, 1.0))
    arc = MIN_ARC + (MAX_ARC - MIN_ARC) * extension
    arc = max(arc, min_feasible_angle(start, target))

    rel = event.power / max(target_power, 1e-6) - 1.0
    power_error = 0.0
    if use_power and abs(rel) > POWER_DEAD_ZONE:
        gain = OVERPOWER_GAIN if rel > 0 else UNDERPOWER_GAIN
        power_error = gain * (rel - math.copysign(POWER_DEAD_ZONE, rel))
        power_error = float(np.clip(power_error, -MAX_POWER_ERROR, MAX_POWER_ERROR))

    noise_sd = BASE_NOISE_SD + FORM_NOISE_SD * (1.0 - event.form.score / 100.0)
    speed_mult = 1.0 + power_error + float(rng.normal(0.0, noise_sd))

    velocity = launch_velocity(start, target, arc, gravity)
    return {
        "arc_deg": arc,
        "power_error": power_error,
        "noise_sd": noise_sd,
        "speed_mult": speed_mult,
        "velocity": velocity * speed_mult,
    }


class Game:
    def __init__(self, config, logger, mirror=True, seed=None):
        self.config = config
        self.logger = logger
        self.mirror = mirror
        self.detector = ShotDetector(config["hand"])
        self.rng = np.random.default_rng(seed)
        self.highscores = load_highscores()

        self.state = MENU
        self.mode = None
        self.size = None
        self.hoop = None
        self.balls = []
        self.pending = {}
        self.popups = []
        self.t = 0.0
        self.last_t = None
        self.t0 = 0.0
        self.end_time = 0.0
        self.last_pose_t = 0.0
        self.has_pose = False
        self.name_entry = None
        self.calib_powers = []
        self.shot_idx = 0
        self.practice_level = 1
        self.fps = 0.0
        self.show_debug = False
        self._reset_stats()

    def _reset_stats(self):
        self.score = 0
        self.makes = 0
        self.attempts = 0
        self.streak = 0
        self.best_streak = 0
        self.level = 1
        self.form_scores = []
        self.last_shot = None
        self.last_plan = None

    # ---------------------------------------------------------------- layout
    @property
    def hoop_side(self):
        """+1 if the hoop sits on the right of the displayed image."""
        right_hand_on_right = (self.config["hand"] == "right") == self.mirror
        return 1 if right_hand_on_right else -1

    def _layout(self, width, height):
        self.size = (width, height)
        self.scale = width / 1280.0
        self.ball_radius = max(8.0, 0.016 * width)
        self.gravity = 2.2 * height
        self.min_dx = 0.20 * width
        self.hoop = Hoop(x=0, y=0, half_width=0, direction=self.hoop_side, board_height=0)
        self._update_hoop()

    def _update_hoop(self):
        w, h = self.size
        lvl = LEVELS[self.current_level - 1]
        phase = 2 * math.pi * lvl["freq"] * (self.t - self.t0)
        side = self.hoop_side
        self.hoop.direction = side
        self.hoop.x = w * (0.5 + side * 0.30) - side * lvl["travel_x"] * w * (1 - math.cos(phase)) / 2
        self.hoop.y = h * 0.35 + lvl["amp_y"] * h * math.sin(1.3 * phase + 0.7)
        self.hoop.half_width = 0.045 * w * lvl["rim_scale"]
        self.hoop.board_height = 2.4 * 0.045 * w

    @property
    def current_level(self):
        if self.state == PLAYING and self.mode == PRACTICE:
            return self.practice_level
        if self.state == PLAYING:
            return self.level
        return 1

    # ----------------------------------------------------------------- flow
    def start(self, mode):
        self._reset_stats()
        self.mode = mode
        self.state = PLAYING
        self.t0 = self.t
        self.end_time = self.t + GAME_SECONDS
        self.detector.reset()
        self.popups.clear()
        self._popup("GO!", R.GREEN, 1.0, big=True)

    def start_calibration(self):
        self.state = CALIBRATING
        self.calib_powers = []
        self.detector.reset()

    def _finish(self):
        self.state = GAME_OVER
        self.highscores = load_highscores()
        self.name_entry = "" if qualifies(self.score, self.highscores) else None

    @property
    def time_left(self):
        return max(0.0, self.end_time - self.t)

    def update(self, t, landmarks, frame_idx, width, height):
        self.t = t
        if self.size != (width, height):
            self._layout(width, height)
        self._update_hoop()

        self.has_pose = landmarks is not None
        if self.has_pose:
            self.last_pose_t = t

        if self.last_t is not None and t > self.last_t:
            self.fps = 0.9 * self.fps + 0.1 / (t - self.last_t) if self.fps else 1.0 / (t - self.last_t)

        if self.state in (PLAYING, CALIBRATING):
            event = self.detector.update(landmarks, t, width, height)
            self.logger.log_debug(frame_idx, t, self.detector.debug)
            accepting = self.state == CALIBRATING or self.mode == PRACTICE or self.time_left > 0
            if event is not None and accepting:
                self._launch(event, frame_idx)

        dt = 0.0 if self.last_t is None else float(np.clip(t - self.last_t, 0.0, 0.1))
        self.last_t = t
        for ball in self.balls:
            step(ball, self.hoop, dt, self.gravity, self.size)
            if ball.result is not None and id(ball) in self.pending:
                self._resolve(ball, *self.pending.pop(id(ball)))
        self.balls = [b for b in self.balls if b.alive]

        if self.state == PLAYING and self.mode == TIMED and self.time_left <= 0 and not self.pending:
            self._finish()

        self.popups = [p for p in self.popups if p["until"] > t]

    def _launch(self, event, frame_idx):
        w, h = self.size
        x, y = event.release_wrist_px
        if self.mirror:
            x = w - x
        d = self.hoop.direction
        if (self.hoop.x - x) * d < self.min_dx:
            x = self.hoop.x - d * self.min_dx
        y = float(np.clip(y, 0.05 * h, 0.95 * h))
        start = np.array([x, y], dtype=float)
        target = np.array([self.hoop.x, self.hoop.y])

        calibrating = self.state == CALIBRATING
        plan = plan_shot(event, start, target, self.gravity, self.config["target_power"],
                         self.rng, use_power=not calibrating)
        ball = Ball(pos=start, vel=plan["velocity"], radius=self.ball_radius)
        self.balls.append(ball)

        self.shot_idx += 1
        m = event.form.metrics
        row = {
            "mode": "calibration" if calibrating else self.mode,
            "shot_idx": self.shot_idx,
            "frame_idx": frame_idx,
            "t_release": f"{event.t:.4f}",
            "level": self.current_level,
            "hand": self.config["hand"],
            "form_score": event.form.score,
            "issues": ";".join(event.form.issues),
            "elbow_angle_set": f"{m['elbow_angle']:.2f}",
            "knee_angle_set": f"{m['knee_angle']:.2f}",
            "shoulder_tilt": f"{m['shoulder_tilt']:.3f}",
            "elbow_flare": f"{m['elbow_flare']:.3f}",
            "hip_offset": f"{m['hip_offset']:.3f}",
            "wrist_above_elbow": int(m["wrist_above_elbow"]),
            "release_elbow_angle": f"{event.release_elbow_angle:.2f}",
            "release_height": f"{event.release_height:.3f}",
            "set_duration": f"{event.set_duration:.3f}",
            "power": f"{event.power:.3f}",
            "target_power": f"{self.config['target_power']:.3f}",
            "arc_deg": f"{plan['arc_deg']:.2f}",
            "power_error": f"{plan['power_error']:.4f}",
            "noise_sd": f"{plan['noise_sd']:.4f}",
            "speed_mult": f"{plan['speed_mult']:.4f}",
            "launch_x": f"{start[0]:.1f}",
            "launch_y": f"{start[1]:.1f}",
            "hoop_x": f"{self.hoop.x:.1f}",
            "hoop_y": f"{self.hoop.y:.1f}",
        }
        self.pending[id(ball)] = (row, event, plan)
        self.last_shot, self.last_plan = event, plan
        self.logger.log_event(frame_idx, self.t, "detected_shot")

        if calibrating:
            self.calib_powers.append(event.power)
            if len(self.calib_powers) >= CALIBRATION_SHOTS:
                self.config["target_power"] = float(np.median(self.calib_powers))
                self.config["calibrated"] = True
                save_config(self.config)
                self.state = MENU
                self._popup(f"Calibrated: power {self.config['target_power']:.2f}", R.GREEN, 2.5)
        else:
            self.form_scores.append(event.form.score)

    def _resolve(self, ball, row, event, plan):
        points = 0
        counts = row["mode"] != "calibration"
        if counts:
            self.attempts += 1
        if ball.result == "make":
            if counts:
                self.makes += 1
                self.streak += 1
                self.best_streak = max(self.best_streak, self.streak)
                multiplier = 1 + min(self.streak, 9) // 3
                base = 2 + int(event.form.score >= FORM_BONUS_THRESHOLD) + int(ball.swish)
                points = base * multiplier
                self.score += points
            label = "SWISH!" if ball.swish else "BUCKET!"
            self._popup(f"{label} +{points}" if counts else label, R.GREEN, 1.2, big=True)
            if counts and self.mode == TIMED and self.makes % MAKES_PER_LEVEL == 0 and self.level < len(LEVELS):
                self.level += 1
                self._popup(f"LEVEL {self.level}", R.CYAN, 1.5, big=True, offset=60)
        else:
            if counts:
                self.streak = 0
            if plan["power_error"] < 0:
                reason = "SHORT - more power"
            elif plan["power_error"] > 0:
                reason = "LONG - less power"
            elif event.form.score < 70:
                reason = "MISS - fix your form"
            else:
                reason = "MISS"
            self._popup(reason, R.RED, 1.2, big=True)

        row.update({
            "outcome": ball.result,
            "swish": int(ball.swish),
            "rim_touches": ball.rim_touches,
            "board_touch": int(ball.board_touch),
            "points": points,
            "streak_after": self.streak,
        })
        self.logger.log_shot(row)

    def _popup(self, text, color, duration, big=False, offset=0):
        self.popups.append({"text": text, "color": color, "until": self.t + duration,
                            "big": big, "offset": offset})

    # ----------------------------------------------------------------- input
    def handle_key(self, key, frame_idx):
        """Returns "quit" when the app should exit."""
        if key < 0 or key == 255:
            return None

        if self.state == GAME_OVER and self.name_entry is not None:
            if key in (13, 10):
                self.highscores = add_highscore(self.name_entry.strip(), self.score,
                                                self.makes, self.attempts)
                self.name_entry = None
            elif key == 8:
                self.name_entry = self.name_entry[:-1]
            elif key == 27:
                self.name_entry = None
            elif 32 <= key <= 126 and len(self.name_entry) < 12:
                self.name_entry += chr(key).upper()
            return None

        ch = chr(key).lower() if 0 <= key < 256 else ""
        if ch == "g":
            self.logger.log_event(frame_idx, self.t, "gt_shot")
            self._popup("GT mark", R.GREY, 0.4, offset=-60)
            return None
        if ch == "q":
            return "quit"
        if ch == "d":
            self.show_debug = not self.show_debug
            return None

        if self.state == MENU:
            if ch == "1":
                self.start(TIMED)
            elif ch == "2":
                self.start(PRACTICE)
            elif ch == "c":
                self.start_calibration()
            elif ch == "h":
                self.config["hand"] = "left" if self.config["hand"] == "right" else "right"
                save_config(self.config)
                self.detector.set_hand(self.config["hand"])
                self._layout(*self.size)
            elif key == 27:
                return "quit"
        elif self.state == PLAYING:
            if key == 27:
                self.state = MENU
                self.balls.clear()
                self.pending.clear()
            elif self.mode == PRACTICE and ch in ("+", "="):
                self.practice_level = min(len(LEVELS), self.practice_level + 1)
            elif self.mode == PRACTICE and ch == "-":
                self.practice_level = max(1, self.practice_level - 1)
        elif self.state == CALIBRATING:
            if key == 27:
                self.state = MENU
        elif self.state == GAME_OVER:
            if key in (13, 10, 32, 27):
                self.state = MENU
        return None

    # ------------------------------------------------------------------ draw
    def draw(self, img):
        w, h = self.size
        s = self.scale
        R.draw_hoop(img, self.hoop, s)
        for ball in self.balls:
            R.draw_ball(img, ball)

        if self.state == PLAYING:
            self._draw_hud(img)
        elif self.state == MENU:
            self._draw_menu(img)
        elif self.state == CALIBRATING:
            self._draw_calibration(img)
        elif self.state == GAME_OVER:
            self._draw_game_over(img)

        if self.state in (PLAYING, CALIBRATING) and self.t - self.last_pose_t > 1.0:
            R.panel(img, (0, h // 2 - 40 * s), (w, h // 2 + 40 * s), alpha=0.6)
            R.put_text(img, "No player detected - step back so your upper body is visible",
                       (w // 2, h // 2), 0.8 * s, R.YELLOW, 2, center=True)

        if self.show_debug:
            self._draw_debug(img)

        if self.state == GAME_OVER:
            return
        for i, p in enumerate(self.popups):
            scale = (1.4 if p["big"] else 0.7) * s
            y = self.hoop.y - self.hoop.board_height - 30 * s - p["offset"] * s - i * 45 * s
            x = float(np.clip(self.hoop.x - self.hoop.direction * 120 * s, 200 * s, w - 200 * s))
            R.put_text(img, p["text"], (x, max(y, 40 * s)), scale, p["color"], max(2, int(3 * s)), center=True)

    def _draw_debug(self, img):
        w, h = self.size
        s = self.scale
        d = self.detector.debug
        det = self.detector
        x, y = w // 2 - 230 * s, 130 * s

        def mark(ok):
            return ("OK", R.GREEN) if ok else ("NO", R.RED)

        lines = [(f"FPS {self.fps:4.1f}   detector {det.state}", R.WHITE)]
        if self.state not in (PLAYING, CALIBRATING):
            lines.append(("start calibration or a game to see checks", R.GREY))
        elif d.get("hidden"):
            lines.append(("not visible: " + ", ".join(d["hidden"]), R.RED))
        elif "elbow" in d:
            checks = [
                ("SET: wrist above shoulder", d["wrist_above_shoulder"]),
                (f"SET: elbow < {det.set_elbow_max:.0f} (now {d['elbow']:.0f})", d["elbow"] < det.set_elbow_max),
                (f"RELEASE: elbow >= {det.release_elbow_min:.0f}", d["elbow"] >= det.release_elbow_min),
                ("RELEASE: wrist above nose", d["wrist_above_nose"]),
                (f"RELEASE: speed >= {det.min_upward_speed:.1f} (peak {d['peak']:.1f})",
                 d["peak"] >= det.min_upward_speed),
            ]
            for label, ok in checks:
                text, color = mark(ok)
                lines.append((f"[{text}] {label}", color))

        R.panel(img, (x, y), (x + 460 * s, y + (20 + 26 * len(lines)) * s), alpha=0.7)
        for i, (text, color) in enumerate(lines):
            R.put_text(img, text, (x + 12 * s, y + (30 + 26 * i) * s), 0.55 * s, color, 1)

    def _ui_x(self, panel_width):
        """Left edge for a HUD panel on the side of the screen away from the hoop."""
        w, _ = self.size
        s = self.scale
        return 10 * s if self.hoop_side > 0 else w - 10 * s - panel_width * s

    def _draw_status(self, img, x, y):
        s = self.scale
        state = self.detector.state
        color = R.YELLOW if state == SET else (R.GREY if state == COOLDOWN else R.GREEN)
        label = {"READY": "READY - raise to set point", "SET": "SET - shoot!",
                 "COOLDOWN": "lower your arm"}[state]
        R.panel(img, (x, y), (x + 320 * s, y + 60 * s))
        cv2.circle(img, (int(x + 18 * s), int(y + 20 * s)), int(9 * s), color, -1, cv2.LINE_AA)
        R.put_text(img, label, (x + 36 * s, y + 27 * s), 0.6 * s, color, max(1, int(2 * s)))
        R.put_text(img, f"Elbow {self.detector.elbow_angle:3.0f} deg", (x + 36 * s, y + 52 * s),
                   0.5 * s, R.WHITE, 1)

    def _draw_hud(self, img):
        w, h = self.size
        s = self.scale
        x = self._ui_x(320)
        R.panel(img, (x, 10 * s), (x + 320 * s, 175 * s))
        R.put_text(img, f"SCORE {self.score}", (x + 15 * s, 50 * s), 1.1 * s, R.YELLOW, max(2, int(3 * s)))
        pct = 100.0 * self.makes / self.attempts if self.attempts else 0.0
        R.put_text(img, f"{self.makes}/{self.attempts}  ({pct:.0f}%)", (x + 15 * s, 85 * s), 0.7 * s)
        mult = 1 + min(self.streak, 9) // 3
        R.put_text(img, f"Streak {self.streak}   x{mult}", (x + 15 * s, 115 * s), 0.7 * s,
                   R.CYAN if mult > 1 else R.WHITE)
        level_label = f"Level {self.current_level}" + ("  (+/- to change)" if self.mode == PRACTICE else "")
        R.put_text(img, level_label, (x + 15 * s, 145 * s), 0.6 * s)
        R.put_text(img, "ESC menu  G mark shot  Q quit", (x + 15 * s, 168 * s), 0.45 * s, R.GREY, 1)

        if self.mode == TIMED:
            tl = self.time_left
            color = R.RED if tl <= 10 else R.WHITE
            R.put_text(img, f"{tl:4.1f}", (w // 2, 45 * s), 1.6 * s, color, max(2, int(4 * s)), center=True)
        else:
            R.put_text(img, "PRACTICE", (w // 2, 40 * s), 1.0 * s, R.CYAN, max(2, int(3 * s)), center=True)

        self._draw_status(img, x, 185 * s)

        if self.detector.state == COOLDOWN and self.last_shot is not None:
            power = self.last_shot.power
        else:
            power = self.detector.peak_power(self.t)
        meter_x = int(x + 15 * s) if self.hoop_side > 0 else int(x + 275 * s)
        R.draw_power_meter(img, meter_x, int(265 * s), int(30 * s), int(180 * s),
                           power, self.config["target_power"], POWER_DEAD_ZONE)

        self._draw_shot_feedback(img)

    def _draw_shot_feedback(self, img):
        if self.last_shot is None:
            return
        w, h = self.size
        s = self.scale
        ev, plan = self.last_shot, self.last_plan
        form = ev.form
        lines = form.feedback if self.mode == PRACTICE else form.corrections[:2]
        height = (60 + 24 * len(lines)) * s
        x = self._ui_x(510)
        top = h - height - 10 * s
        R.panel(img, (x, top), (x + 510 * s, h - 10 * s))
        color = R.GREEN if form.score >= 80 else (R.YELLOW if form.score >= 60 else R.RED)
        R.put_text(img, f"Form {form.score}/100", (x + 15 * s, top + 32 * s), 0.8 * s, color)
        R.put_text(img, f"Arc {plan['arc_deg']:.0f} deg   Power {ev.power:.1f}/{self.config['target_power']:.1f}",
                   (x + 220 * s, top + 32 * s), 0.55 * s, R.WHITE, 1)
        for i, line in enumerate(lines):
            good = line.endswith("good") or line.endswith("level")
            R.put_text(img, line, (x + 15 * s, top + (62 + 24 * i) * s), 0.55 * s,
                       R.GREEN if good and self.mode == PRACTICE else R.WHITE, 1)

    def _draw_menu(self, img):
        w, h = self.size
        s = self.scale
        R.panel(img, (w * 0.2, h * 0.08), (w * 0.8, h * 0.92), alpha=0.7)
        R.put_text(img, "CV HOOPS", (w // 2, h * 0.17), 2.0 * s, R.ORANGE, max(3, int(5 * s)), center=True)
        R.put_text(img, "Shoot with your body - the camera does the rest", (w // 2, h * 0.25),
                   0.65 * s, R.GREY, 1, center=True)
        items = [
            ("1", f"Timed challenge ({int(GAME_SECONDS)}s)"),
            ("2", "Practice (full form feedback)"),
            ("C", f"Calibrate power (current {self.config['target_power']:.2f})"
                  if self.config.get("calibrated") else "Calibrate power - do this first!"),
            ("H", f"Shooting hand: {self.config['hand'].upper()}"),
            ("Q", "Quit"),
        ]
        for i, (k, label) in enumerate(items):
            y = h * 0.34 + i * 40 * s
            R.put_text(img, f"[{k}]", (w * 0.27, y), 0.75 * s, R.YELLOW)
            R.put_text(img, label, (w * 0.27 + 70 * s, y), 0.75 * s)

        R.put_text(img, "HIGH SCORES", (w // 2, h * 0.62), 0.8 * s, R.CYAN, 2, center=True)
        for i, hs in enumerate(self.highscores[:5]):
            R.put_text(img, f"{i + 1}. {hs['name'][:12]:<12} {hs['score']:>4}   {hs['makes']}/{hs['attempts']}",
                       (w * 0.32, h * 0.67 + i * 30 * s), 0.6 * s, R.WHITE, 1)
        if not self.highscores:
            R.put_text(img, "none yet", (w // 2, h * 0.68), 0.6 * s, R.GREY, 1, center=True)
        R.put_text(img, "Stand so your head, arms and ideally knees are in view",
                   (w // 2, h * 0.88), 0.55 * s, R.GREY, 1, center=True)

    def _draw_calibration(self, img):
        w, h = self.size
        s = self.scale
        R.panel(img, (w * 0.15, 10 * s), (w * 0.85, 120 * s), alpha=0.7)
        R.put_text(img, f"CALIBRATION  {len(self.calib_powers)}/{CALIBRATION_SHOTS}",
                   (w // 2, 45 * s), 1.0 * s, R.CYAN, 2, center=True)
        R.put_text(img, "Take comfortable, normal-strength shots. D = debug, ESC = cancel.",
                   (w // 2, 90 * s), 0.6 * s, R.WHITE, 1, center=True)
        self._draw_status(img, 25 * s, h - 80 * s)

    def _draw_game_over(self, img):
        w, h = self.size
        s = self.scale
        R.panel(img, (w * 0.2, h * 0.08), (w * 0.8, h * 0.92), alpha=0.75)
        R.put_text(img, "TIME!", (w // 2, h * 0.16), 2.0 * s, R.RED, max(3, int(5 * s)), center=True)
        pct = 100.0 * self.makes / self.attempts if self.attempts else 0.0
        avg_form = np.mean(self.form_scores) if self.form_scores else 0.0
        stats = [
            f"Score: {self.score}",
            f"Makes: {self.makes}/{self.attempts} ({pct:.0f}%)",
            f"Best streak: {self.best_streak}",
            f"Average form: {avg_form:.0f}/100",
            f"Level reached: {self.level}",
        ]
        for i, line in enumerate(stats):
            R.put_text(img, line, (w // 2, h * 0.27 + i * 34 * s), 0.8 * s, R.WHITE, 2, center=True)

        if self.name_entry is not None:
            R.put_text(img, "NEW HIGH SCORE! Type your name, ENTER to save",
                       (w // 2, h * 0.58), 0.7 * s, R.YELLOW, 2, center=True)
            cursor = "_" if int(self.t * 2) % 2 == 0 else " "
            R.put_text(img, self.name_entry + cursor, (w // 2, h * 0.66), 1.1 * s, R.WHITE, 2, center=True)
        else:
            R.put_text(img, "HIGH SCORES", (w // 2, h * 0.58), 0.8 * s, R.CYAN, 2, center=True)
            for i, hs in enumerate(self.highscores[:5]):
                R.put_text(img, f"{i + 1}. {hs['name'][:12]:<12} {hs['score']:>4}",
                           (w * 0.36, h * 0.63 + i * 28 * s), 0.6 * s, R.WHITE, 1)
            R.put_text(img, "ENTER for menu", (w // 2, h * 0.88), 0.6 * s, R.GREY, 1, center=True)
