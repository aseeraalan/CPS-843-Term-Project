import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from basketball_game.form_analysis import analyze_shooting_form_3d
from basketball_game.pose_utils import PL, calculate_angle_3d
from basketball_game.pose_comparison import PoseComparison
from basketball_game.shot_detector import WorldShotDetector
from comparison_results import match, summarize
from tests.test_game import make_pose, shooting_motion, SET_POINT, ARM_DOWN, EXTENDED, W, H, run_detector


def world_pose(lms, yaw=0):
    c, s = np.cos(yaw), np.sin(yaw)
    return [SimpleNamespace(x=c*(lm.x-.5)*W/H, y=lm.y-.65,
                            z=-s*(lm.x-.5)*W/H, visibility=lm.visibility)
            for lm in lms]


class WorldTests(unittest.TestCase):
    def test_depth_changes_angle(self):
        self.assertAlmostEqual(calculate_angle_3d((1, 0, 1), (0, 0, 0), (1, 0, -1)), 90)
        self.assertTrue(np.isnan(calculate_angle_3d((0,0,0), (0,0,0), (1,0,0))))

    def test_yaw_preserves_3d_score(self):
        img = make_pose(*SET_POINT)
        a = analyze_shooting_form_3d(world_pose(img))
        b = analyze_shooting_form_3d(world_pose(img, np.pi/2))
        self.assertEqual(a.score, b.score)
        self.assertAlmostEqual(a.metrics["elbow_angle"], b.metrics["elbow_angle"])
        self.assertAlmostEqual(a.metrics["elbow_flare"], b.metrics["elbow_flare"])

    def test_world_detector_yaw(self):
        for yaw in (0, np.pi/4, np.pi/2):
            detector = WorldShotDetector()
            events = [detector.update(world_pose(make_pose(*p), yaw), i/30, W, H)
                      for i, p in enumerate(shooting_motion(6))]
            self.assertEqual(sum(e is not None for e in events), 1)

    def test_missing_world_no_fallback(self):
        detector = WorldShotDetector()
        for i in range(20):
            self.assertIsNone(detector.update(None, i/30, W, H))
        pose = world_pose(make_pose(*SET_POINT))
        pose[PL.RIGHT_WRIST].visibility = .1
        self.assertIsNone(analyze_shooting_form_3d(pose))
        self.assertIsNone(detector.update(pose, 1, W, H))

    def test_left_side(self):
        pose = world_pose(make_pose(*SET_POINT))
        for a,b in [(PL.LEFT_SHOULDER,PL.RIGHT_SHOULDER), (PL.LEFT_ELBOW,PL.RIGHT_ELBOW),
                    (PL.LEFT_WRIST,PL.RIGHT_WRIST), (PL.LEFT_HIP,PL.RIGHT_HIP),
                    (PL.LEFT_KNEE,PL.RIGHT_KNEE), (PL.LEFT_ANKLE,PL.RIGHT_ANKLE)]:
            pose[a], pose[b] = pose[b], pose[a]
        self.assertAlmostEqual(analyze_shooting_form_3d(pose, hand="left").metrics["elbow_angle"],90)


class ComparisonTests(unittest.TestCase):
    def run_motion(self, root, motion, missing_world=False):
        compare = PoseComparison(root, participant="P01", view="45")
        for i, p in enumerate(motion):
            img = make_pose(*p)
            compare.update(img, None if missing_world else world_pose(img), i/30, i, W, H)
        compare.close()
        compare.close()
        return [json.loads(s) for s in (root/"comparison_shots.jsonl").read_text().splitlines()]

    def test_four_phases_and_independent_counts(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            shots = self.run_motion(root, shooting_motion(6))
            self.assertEqual({s["mode"] for s in shots}, {"2d","3d"})
            self.assertEqual(len(shots), 2)
            for shot in shots:
                for phase in ("preparation","set_point","release","follow_through"):
                    self.assertIn(phase, shot)
                self.assertIsNotNone(shot["preparation"]["sample"])
                self.assertIsNotNone(shot["set_point"]["sample"])
                self.assertIn(shot["follow_through"]["status"], ["pass","fail"])

    def test_unavailable_world_never_counts_as_2d(self):
        with tempfile.TemporaryDirectory() as d:
            shots = self.run_motion(Path(d), shooting_motion(6), True)
            self.assertEqual([s["mode"] for s in shots], ["2d"])

    def test_truncated_follow_through(self):
        with tempfile.TemporaryDirectory() as d:
            shots = self.run_motion(Path(d), shooting_motion(6)[:26])
            self.assertEqual(len(shots), 2)
            self.assertTrue(all(s["follow_through"]["status"] == "unavailable" for s in shots))


    def test_baseline_scores_and_release_time_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            motion = shooting_motion(6)
            baseline = run_detector(motion)[0]
            shot = next(s for s in self.run_motion(Path(d), motion) if s["mode"] == "2d")
            self.assertEqual(shot["set_point"]["score"], baseline.form.score)
            self.assertAlmostEqual(shot["t"], baseline.t)
            self.assertAlmostEqual(shot["release"]["peak_upward_speed"], baseline.power)

    def test_follow_through_pass_and_occlusion(self):
        motion = shooting_motion(6)[:26] + [EXTENDED]*20
        with tempfile.TemporaryDirectory() as d:
            shots = self.run_motion(Path(d), motion)
            self.assertTrue(all(s["follow_through"]["status"] == "pass" for s in shots))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            compare = PoseComparison(root)
            for i, p in enumerate(motion):
                img = make_pose(*p)
                compare.update(None if i == 30 else img,
                               None if i == 30 else world_pose(img), i/30, i, W, H)
            compare.close()
            shots = [json.loads(s) for s in (root/"comparison_shots.jsonl").read_text().splitlines()]
            self.assertEqual(len(shots), 2)
            self.assertTrue(all(s["follow_through"]["status"] == "unavailable" for s in shots))

    def test_negative_clip_and_unlabelled(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            session = root/"logs"/"negative"
            self.run_motion(session, [ARM_DOWN]*10)
            meta = json.loads((session/"comparison_meta.json").read_text())
            meta["annotated"] = True
            (session/"comparison_meta.json").write_text(json.dumps(meta))
            (session/"comparison_ground_truth.csv").write_text("t\n")
            result = summarize(root/"logs", root/"figures")
            overall = [r for r in result if r["participant"] == "ALL" and r["view"] == "ALL"]
            self.assertEqual(len(overall), 2)
            self.assertTrue(all(r["fp"] == 0 and r["f1"] is None for r in overall))
            meta["annotated"] = False
            (session/"comparison_meta.json").write_text(json.dumps(meta))
            result = summarize(root/"logs", root/"figures")
            self.assertTrue(all(r["tp"] is None for r in result))

    def test_match_one_to_one_and_zero_f1(self):
        self.assertEqual(match([1, 2], [1.1, 1.2, 4], .25), (1,2,1))
        self.assertEqual(match([], [1], .75), (0,1,0))
        self.assertEqual(match([1], [], .75), (0,0,1))


if __name__ == "__main__":
    unittest.main()
