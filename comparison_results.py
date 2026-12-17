"""Summarize paired experiment logs by view and participant, with no invented data."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def match(gt, detections, tolerance):
    # Sorted two-pointer maximum-cardinality matching within a fixed tolerance.
    # Latency is deliberately not optimized by this assignment.
    gt, detections = sorted(gt), sorted(detections)
    i = j = tp = 0
    while i < len(gt) and j < len(detections):
        if detections[j] < gt[i] - tolerance:
            j += 1
        elif detections[j] > gt[i] + tolerance:
            i += 1
        else:
            tp += 1
            i += 1
            j += 1
    return tp, len(detections) - tp, len(gt) - tp


def rows(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarize(log_dir, out, tolerance=0.75):
    groups = defaultdict(lambda: dict(clips=0, labelled=0, frames=0, valid=0,
        ms=[], pose_ms=[], detected=0, tp=0, fp=0, fn=0, form=[], prep_known=0, prep_pass=0,
        release_known=0, release_pass=0, follow_known=0, follow_pass=0, phase_shots=0))
    for directory in sorted(log_dir.iterdir()):
        if not (directory / "comparison_meta.json").exists():
            continue
        meta = json.loads((directory / "comparison_meta.json").read_text())
        if meta.get("hand_changed"):
            print(f"Skipping {directory.name}: shooting hand changed")
            continue
        frames = rows(directory / "comparison_frames.csv")
        path = directory / "comparison_shots.jsonl"
        shots = [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []
        gt_path = directory / "comparison_ground_truth.csv"
        gt = [float(r["t"]) for r in rows(gt_path)] if gt_path.exists() else [
            float(r["t"]) for r in rows(directory / "events.csv") if r["type"] == "gt_shot"]
        for mode in ("2d", "3d"):
            subset = [r for r in frames if r["mode"] == mode]
            if not subset:
                continue
            detected = [float(r["t"]) for r in subset if r["detected"] == "1"]
            for participant, view in {(meta["participant"], meta["view"]), ("ALL", meta["view"]), ("ALL", "ALL")}:
                g = groups[participant, view, mode]
                g["clips"] += 1
                g["frames"] += len(subset)
                g["valid"] += sum(int(r["valid"]) for r in subset)
                g["ms"] += [float(r["analysis_ms"]) for r in subset]
                g["pose_ms"] += [float(r["pose_ms"]) for r in subset if r.get("pose_ms")]
                g["detected"] += len(detected)
                if meta.get("annotated"):
                    g["labelled"] += 1
                    tp, fp, fn = match(gt, detected, tolerance)
                    for k, value in zip(("tp", "fp", "fn"), (tp, fp, fn)):
                        g[k] += value
                for s in shots:
                    if s["mode"] != mode:
                        continue
                    g["phase_shots"] += 1
                    g["form"].append(s["set_point"]["score"])
                    for field, name in [("preparation", "prep"), ("release", "release"), ("follow_through", "follow")]:
                        status = s[field]["status"]
                        g[name + "_known"] += int(status != "unavailable")
                        g[name + "_pass"] += int(status == "pass")
    if not groups:
        print("No paired comparison logs found.")
        return []
    def ratio(a, b):
        return a / b if b else None
    results = []
    for (participant, view, mode), g in sorted(groups.items()):
        tp, fp, fn = g["tp"], g["fp"], g["fn"]
        results.append(dict(participant=participant, view=view, mode=mode,
            clips=g["clips"], annotated_clips=g["labelled"], detections=g["detected"],
            valid_frame_fraction=ratio(g["valid"], g["frames"]), frames=g["frames"],
            mean_analysis_ms=float(np.mean(g["ms"])),
            mean_shared_pose_ms=float(np.mean(g["pose_ms"])) if g["pose_ms"] else None,
            tp=tp if g["labelled"] else None, fp=fp if g["labelled"] else None,
            fn=fn if g["labelled"] else None,
            precision=ratio(tp, tp+fp) if g["labelled"] else None,
            recall=ratio(tp, tp+fn) if g["labelled"] else None,
            f1=ratio(2*tp, 2*tp+fp+fn) if g["labelled"] else None,
            mean_set_score=float(np.mean(g["form"])) if g["form"] else None,
            phase_shots=g["phase_shots"], preparation_observed=g["prep_known"],
            preparation_pass_rate=ratio(g["prep_pass"], g["prep_known"]),
            release_observed=g["release_known"],
            release_pass_rate=ratio(g["release_pass"], g["release_known"]),
            follow_observed=g["follow_known"],
            follow_pass_rate=ratio(g["follow_pass"], g["follow_known"])))
    out.mkdir(parents=True, exist_ok=True)
    fields = list(results[0])
    with (out / "pose_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    # Missing/undefined F1 is omitted, not plotted as zero.
    views = sorted({r["view"] for r in results if r["participant"] == "ALL" and r["view"] != "ALL"})
    for metric, label in [("f1", "Detection F1 (annotated clips)"),
                          ("valid_frame_fraction", "Valid landmark fraction")]:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        any_value = False
        for mode, offset in [("2d", -0.18), ("3d", 0.18)]:
            for i, view in enumerate(views):
                r = next((r for r in results if r["participant"] == "ALL" and r["view"] == view and r["mode"] == mode), None)
                if r and r[metric] is not None:
                    ax.bar(i + offset, r[metric], 0.34, label=mode.upper() if i == 0 else None,
                           color="#4477aa" if mode == "2d" else "#dd8844")
                    any_value = True
        if any_value:
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(color="#4477aa", label="2D"), Patch(color="#dd8844", label="3D")])
            ax.set_xticks(range(len(views)), views)
            ax.set_xlabel("Camera view")
            ax.set_ylabel(label)
            ax.set_ylim(0, 1.05)
            fig.tight_layout()
            fig.savefig(out / f"comparison_{metric}.png", dpi=200)
        plt.close(fig)
    print(f"Paired summary: {out / 'pose_comparison.csv'}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", type=Path, default=Path("logs"))
    ap.add_argument("--out", type=Path, default=Path("figures"))
    ap.add_argument("--tolerance", type=float, default=0.75)
    args = ap.parse_args()
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        ap.error("tolerance must be finite and nonnegative")
    if not args.logs.is_dir():
        ap.error("no logs directory; run compare_pose.py first")
    summarize(args.logs, args.out, args.tolerance)
