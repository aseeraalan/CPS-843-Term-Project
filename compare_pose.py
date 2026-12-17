"""Evaluate paired pose detectors on a recorded video, without playing the game.

Ground truth CSV header: t (seconds from first frame); header only means an
explicitly annotated negative clip. Omit --ground-truth for unlabelled clips.
"""
import argparse
import csv
import math
import time
from datetime import datetime
from pathlib import Path


def read_ground_truth(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "t" not in reader.fieldnames:
            raise ValueError("Ground truth CSV needs a t column (seconds)")
        times = [float(row["t"]) for row in reader]
    if any(not math.isfinite(t) or t < 0 for t in times):
        raise ValueError("Ground truth timestamps must be finite and nonnegative")
    if len(set(times)) != len(times):
        raise ValueError("Duplicate ground truth timestamps")
    return sorted(times)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", required=True)
    ap.add_argument("--ground-truth")
    ap.add_argument("--participant", required=True)
    ap.add_argument("--view", required=True)
    ap.add_argument("--hand", choices=["right", "left"], default="right")
    ap.add_argument("--model-complexity", type=int, choices=[0, 1, 2], default=1)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    gt = read_ground_truth(args.ground_truth) if args.ground_truth else None
    import cv2
    import mediapipe as mp
    from basketball_game.pose_comparison import PoseComparison
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        cap.release()
        raise SystemExit("Video FPS unknown; use a constant-frame-rate recording.")
    directory = args.out or Path("logs") / ("compare_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    if directory.exists() and any(directory.iterdir()):
        cap.release()
        raise SystemExit("Output directory must be empty.")
    comparison = PoseComparison(directory, args.hand, args.participant, args.view)
    comparison.meta.update(source=args.video, source_fps=fps, annotated=False,
                           model_complexity=args.model_complexity)
    frame = 0
    try:
        with mp.solutions.pose.Pose(model_complexity=args.model_complexity,
                                    min_detection_confidence=0.6,
                                    min_tracking_confidence=0.6) as pose:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                h, w = image.shape[:2]
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                start = time.perf_counter()
                result = pose.process(rgb)
                pose_ms = (time.perf_counter() - start) * 1000
                lm = result.pose_landmarks
                world = getattr(result, "pose_world_landmarks", None)
                comparison.update(lm.landmark if lm else None, world.landmark if world else None,
                                  frame / fps, frame, w, h, pose_ms=pose_ms)
                frame += 1
        if not frame:
            raise ValueError("No frames decoded")
        if gt is not None:
            if any(t >= frame / fps for t in gt):
                raise ValueError("Ground truth timestamp outside decoded video")
            with (directory / "comparison_ground_truth.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["t"])
                writer.writerows([[t] for t in gt])
            comparison.meta["annotated"] = True
        comparison.meta["frames"] = frame
    finally:
        comparison.close()
        cap.release()
    print(f"Processed {frame} frames. Paired logs: {directory}")


if __name__ == "__main__":
    main()
