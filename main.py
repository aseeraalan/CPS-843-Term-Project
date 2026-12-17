"""CV Hoops - a webcam basketball shooting game driven by MediaPipe Pose.

    python main.py                      # play with the default webcam
    python main.py --hand left          # left-handed shooter
    python main.py --record             # also save the raw camera feed for later re-analysis
    python main.py --video clip.mp4     # replay a recorded clip through the same pipeline
"""
import argparse
import time

import cv2
import mediapipe as mp

from basketball_game.game import Game
from basketball_game.storage import SessionLogger, load_config
from basketball_game.pose_comparison import PoseComparison
from basketball_game.render import put_text

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0, help="webcam index")
    ap.add_argument("--video", help="play from a video file instead of the webcam")
    ap.add_argument("--width", type=int, default=1280, help="requested camera width")
    ap.add_argument("--height", type=int, default=720, help="requested camera height")
    ap.add_argument("--hand", choices=["right", "left"], help="shooting hand (saved for next time)")
    ap.add_argument("--no-mirror", action="store_true", help="don't mirror the display")
    ap.add_argument("--record", action="store_true", help="save the raw input video to the session log folder")
    ap.add_argument("--model-complexity", type=int, default=1, choices=[0, 1, 2],
                    help="MediaPipe Pose model: 0 lite, 1 full, 2 heavy")
    ap.add_argument("--seed", type=int, help="random seed for reproducible shot outcomes")
    ap.add_argument("--autostart", choices=["timed", "practice"], help="skip the menu")
    ap.add_argument("--fast", action="store_true", help="process video files as fast as possible")
    ap.add_argument("--compare", action="store_true", help="log paired 2D/3D and all four phases")
    ap.add_argument("--participant", default="unknown", help="anonymous participant ID")
    ap.add_argument("--view", default="unknown", help="camera view label (e.g. 0, 45, 90)")
    ap.add_argument("--annotated", action="store_true", help="confirm G marks cover every shot (including zero)")
    return ap.parse_args()


def open_source(args):
    if args.video:
        cap = cv2.VideoCapture(args.video)
    else:
        cap = cv2.VideoCapture(args.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {'video ' + args.video if args.video else f'camera {args.camera}'}")
    return cap


def main():
    args = parse_args()
    config = load_config()
    if args.hand:
        config["hand"] = args.hand
    mirror = not args.no_mirror and not args.video

    cap = open_source(args)
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if video_fps <= 1 or video_fps > 240:
        video_fps = 30.0

    settings = {
        "source": args.video or f"camera:{args.camera}",
        "hand": config["hand"],
        "mirror": mirror,
        "model_complexity": args.model_complexity,
        "seed": args.seed,
        "target_power": config["target_power"],
    }
    logger = SessionLogger(settings)
    game = Game(config, logger, mirror=mirror, seed=args.seed)
    comparison = PoseComparison(logger.dir, config["hand"], args.participant, args.view) if args.compare else None
    if comparison:
        comparison.meta["annotated"] = args.annotated
        comparison.meta["source"] = settings["source"]
    writer = None

    window = "CV Hoops"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    frame_idx = 0
    start = time.perf_counter()
    try:
        with mp_pose.Pose(model_complexity=args.model_complexity,
                          min_detection_confidence=0.6, min_tracking_confidence=0.6) as pose:
            while True:
                loop_start = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    break
                h, w = frame.shape[:2]

                if args.record and writer is None:
                    path = str(logger.dir / "input.mp4")
                    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), video_fps, (w, h))
                if writer is not None:
                    writer.write(frame)

                # Video timestamps come from the frame index so replays are deterministic.
                t = frame_idx / video_fps if args.video else time.perf_counter() - start

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                pose_start = time.perf_counter()
                results = pose.process(rgb)
                pose_ms = (time.perf_counter() - pose_start) * 1000.0
                landmarks = results.pose_landmarks.landmark if results.pose_landmarks else None

                if results.pose_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                        mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                        mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=1))

                # Pose runs on the unmirrored frame so MediaPipe's left/right labels match the
                # player's real arms; only the display is flipped.
                display = cv2.flip(frame, 1) if mirror else frame
                game.update(t, landmarks, frame_idx, w, h)
                if args.autostart and frame_idx == 0:
                    game.start(args.autostart)
                game.draw(display)
                if comparison:
                    world = getattr(results, "pose_world_landmarks", None)
                    comparison.set_hand(config["hand"])
                    comparison.update(landmarks, world.landmark if world else None, t, frame_idx, w, h, pose_ms=pose_ms)
                    for i, mode in enumerate(("2d", "3d")):
                        last = comparison.latest[mode]
                        phase = "" if last is None else (
                            f" | prep: {last['preparation']['status']}"
                            f" | set: {last['set_point']['score']}"
                            f" | release: {last['release']['status']}"
                            f" | follow: {last['follow_through']['status']}")
                        put_text(display, f"{mode.upper()}: {comparison.counts[mode]} shots{phase}",
                                 (15, h - 48 + 24 * i), 0.5)
                cv2.imshow(window, display)

                delay = 1
                if args.video and not args.fast:
                    elapsed_ms = (time.perf_counter() - loop_start) * 1000.0
                    delay = max(1, int(1000.0 / video_fps - elapsed_ms))
                key = cv2.waitKey(delay)
                if game.handle_key(key, frame_idx) == "quit":
                    break
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break

                logger.log_frame(landmarks is not None, pose_ms, (time.perf_counter() - loop_start) * 1000.0)
                frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if comparison:
            comparison.close()
        logger.close()
        cv2.destroyAllWindows()
        print(f"Session log: {logger.dir}")


if __name__ == "__main__":
    main()
