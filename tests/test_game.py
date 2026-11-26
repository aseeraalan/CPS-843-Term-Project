import unittest
from types import SimpleNamespace

import numpy as np

from basketball_game.form_analysis import FormResult, analyze_shooting_form
from basketball_game.game import plan_shot
from basketball_game.physics import Ball, Hoop, launch_velocity, step
from basketball_game.pose_utils import PL, calculate_angle
from basketball_game.shot_detector import ShotDetector, ShotEvent

W, H = 1280, 720


def make_pose(elbow, wrist):
    """Front-facing synthetic pose (unmirrored image, so the right arm is on the left)."""
    pts = {
        PL.NOSE: (0.50, 0.30),
        PL.RIGHT_SHOULDER: (0.45, 0.40), PL.LEFT_SHOULDER: (0.55, 0.40),
        PL.RIGHT_ELBOW: elbow, PL.LEFT_ELBOW: (0.57, 0.52),
        PL.RIGHT_WRIST: wrist, PL.LEFT_WRIST: (0.57, 0.62),
        PL.RIGHT_HIP: (0.46, 0.65), PL.LEFT_HIP: (0.54, 0.65),
        PL.RIGHT_KNEE: (0.47, 0.80), PL.LEFT_KNEE: (0.53, 0.80),
        PL.RIGHT_ANKLE: (0.46, 0.95), PL.LEFT_ANKLE: (0.54, 0.95),
    }
    lms = [SimpleNamespace(x=0.5, y=0.5, visibility=0.0) for _ in range(33)]
    for k, (x, y) in pts.items():
        lms[k.value] = SimpleNamespace(x=x, y=y, visibility=0.99)
    return lms


ARM_DOWN = ((0.45, 0.50), (0.45, 0.60))
SET_POINT = ((0.41, 0.40), (0.41, 0.28))
EXTENDED = ((0.45, 0.22), (0.45, 0.05))


def lerp(a, b, f):
    return tuple(np.array(a) + (np.array(b) - np.array(a)) * f)


def shooting_motion(release_frames):
    frames = [ARM_DOWN] * 10 + [SET_POINT] * 10
    for i in range(1, release_frames + 1):
        f = i / release_frames
        frames.append((lerp(SET_POINT[0], EXTENDED[0], f), lerp(SET_POINT[1], EXTENDED[1], f)))
    frames += [EXTENDED] * 10 + [ARM_DOWN] * 20
    return frames


def run_detector(frames, fps=30.0):
    det = ShotDetector("right")
    events = []
    for i, (elbow, wrist) in enumerate(frames):
        ev = det.update(make_pose(elbow, wrist), i / fps, W, H)
        if ev:
            events.append(ev)
    return events


def simulate(ball, hoop, dt=1 / 30, gravity=2.2 * H):
    while ball.alive:
        step(ball, hoop, dt, gravity, (W, H))
    return ball


class AngleTests(unittest.TestCase):
    def test_right_angle(self):
        self.assertAlmostEqual(calculate_angle((0, 1), (0, 0), (1, 0)), 90.0)

    def test_straight(self):
        self.assertAlmostEqual(calculate_angle((0, 0), (1, 0), (2, 0)), 180.0)


class FormTests(unittest.TestCase):
    def test_set_point_metrics(self):
        result = analyze_shooting_form(make_pose(*SET_POINT), W, H, "right")
        self.assertAlmostEqual(result.metrics["elbow_angle"], 90.0, delta=1.0)
        self.assertTrue(result.metrics["wrist_above_elbow"])
        self.assertNotIn("elbow_closed", result.issues)
        self.assertNotIn("elbow_open", result.issues)

    def test_hidden_legs_are_skipped(self):
        lms = make_pose(*SET_POINT)
        for k in (PL.RIGHT_KNEE, PL.RIGHT_ANKLE):
            lms[k.value].visibility = 0.1
        result = analyze_shooting_form(lms, W, H, "right")
        self.assertTrue(np.isnan(result.metrics["knee_angle"]))
        self.assertFalse(any(i.startswith("knees") for i in result.issues))


class DetectorTests(unittest.TestCase):
    def test_fast_shot_detected_once(self):
        events = run_detector(shooting_motion(release_frames=6))
        self.assertEqual(len(events), 1)
        self.assertGreater(events[0].power, 1.5)
        self.assertGreater(events[0].release_elbow_angle, 145)

    def test_low_fps_shot_detected(self):
        events = run_detector(shooting_motion(release_frames=3), fps=12.0)
        self.assertEqual(len(events), 1)

    def test_slow_arm_raise_ignored(self):
        self.assertEqual(run_detector(shooting_motion(release_frames=90)), [])

    def test_two_shots(self):
        motion = shooting_motion(6)
        self.assertEqual(len(run_detector(motion + motion)), 2)


class PhysicsTests(unittest.TestCase):
    def setUp(self):
        self.hoop = Hoop(x=1000, y=250, half_width=57.6, direction=1, board_height=138)
        self.start = np.array([650.0, 200.0])
        self.v = launch_velocity(self.start, (self.hoop.x, self.hoop.y), 50, 2.2 * H)

    def test_ideal_shot_swishes(self):
        ball = simulate(Ball(pos=self.start.copy(), vel=self.v.copy(), radius=20), self.hoop)
        self.assertEqual(ball.result, "make")
        self.assertTrue(ball.swish)

    def test_short_shot_misses(self):
        ball = simulate(Ball(pos=self.start.copy(), vel=self.v * 0.85, radius=20), self.hoop)
        self.assertEqual(ball.result, "miss")

    def test_way_long_shot_misses(self):
        ball = simulate(Ball(pos=self.start.copy(), vel=self.v * 1.4, radius=20), self.hoop)
        self.assertEqual(ball.result, "miss")

    def test_flat_angle_unreachable(self):
        self.assertIsNone(launch_velocity((0, 500), (300, 100), 20, 1000))


class ShotModelTests(unittest.TestCase):
    def event(self, score, power):
        return ShotEvent(t=0, form=FormResult(score=score), power=power, release_elbow_angle=175,
                         release_height=1.0, release_wrist_px=np.zeros(2), set_duration=0.3)

    def test_power_inside_dead_zone_has_no_error(self):
        plan = plan_shot(self.event(100, 4.2), np.array([650.0, 200.0]), np.array([1000.0, 250.0]),
                         2.2 * H, 4.0, np.random.default_rng(0))
        self.assertEqual(plan["power_error"], 0.0)

    def test_weak_shot_is_short(self):
        plan = plan_shot(self.event(100, 2.0), np.array([650.0, 200.0]), np.array([1000.0, 250.0]),
                         2.2 * H, 4.0, np.random.default_rng(0))
        self.assertLess(plan["power_error"], 0)

    def test_bad_form_scatters_more(self):
        good = plan_shot(self.event(100, 4.0), np.zeros(2) + [650, 200], np.array([1000.0, 250.0]),
                         2.2 * H, 4.0, np.random.default_rng(0))
        bad = plan_shot(self.event(40, 4.0), np.zeros(2) + [650, 200], np.array([1000.0, 250.0]),
                        2.2 * H, 4.0, np.random.default_rng(0))
        self.assertGreater(bad["noise_sd"], good["noise_sd"])

    def test_make_rate_tracks_form(self):
        start, target = np.array([650.0, 200.0]), np.array([1000.0, 250.0])
        hoop = Hoop(x=1000, y=250, half_width=57.6, direction=1, board_height=138)
        rng = np.random.default_rng(1)
        rates = {}
        for score in (100, 40):
            makes = 0
            for _ in range(200):
                plan = plan_shot(self.event(score, 4.0), start, target, 2.2 * H, 4.0, rng)
                makes += simulate(Ball(pos=start.copy(), vel=plan["velocity"], radius=20), hoop).result == "make"
            rates[score] = makes / 200
        self.assertGreater(rates[100], 0.85)
        self.assertLess(rates[40], rates[100] - 0.3)


if __name__ == "__main__":
    unittest.main()
