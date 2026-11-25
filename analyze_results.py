"""Aggregate game logs into tables and figures for the report.

    python analyze_results.py                    # all sessions in logs/
    python analyze_results.py --sessions 20261124_201500 20261124_203000
    python analyze_results.py --tolerance 0.5    # detection matching window (seconds)

Shot-detection accuracy needs ground truth: press G at the moment of each real shot
while playing (or while replaying a recorded clip with --video). Detections within
--tolerance seconds of a G mark count as true positives.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
FORM_BINS = [(0, 59), (60, 79), (80, 100)]
ISSUE_LABELS = {
    "elbow_closed": "Elbow too closed",
    "elbow_open": "Elbow too open",
    "shoulders_uneven": "Shoulders uneven",
    "wrist_low": "Wrist below elbow",
    "elbow_flare": "Elbow flaring",
    "body_off_center": "Body off-center",
    "knees_straight": "Knees too straight",
    "knees_deep": "Knees very deep",
}


def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_sessions(log_dir, only=None):
    sessions = []
    for d in sorted(p for p in log_dir.iterdir() if p.is_dir()):
        if only and d.name not in only:
            continue
        meta_path = d / "session.json"
        sessions.append({
            "id": d.name,
            "shots": read_csv(d / "shots.csv"),
            "events": read_csv(d / "events.csv"),
            "meta": json.loads(meta_path.read_text()) if meta_path.exists() else {},
        })
    return sessions


def match_detections(gt_times, det_times, tolerance):
    """Greedy one-to-one matching in time order. Returns (tp, fp, fn, latencies)."""
    gt = sorted(gt_times)
    det = sorted(det_times)
    used = [False] * len(det)
    latencies = []
    for g in gt:
        best, best_dt = None, tolerance
        for j, d in enumerate(det):
            if not used[j] and abs(d - g) <= best_dt:
                best, best_dt = j, abs(d - g)
        if best is not None:
            used[best] = True
            latencies.append(det[best] - g)
    tp = len(latencies)
    return tp, len(det) - tp, len(gt) - tp, latencies


def latex_escape(text):
    return text.replace("%", r"\%").replace("+/-", r"$\pm$")


def ratio(a, b):
    return a / b if b else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", default=str(ROOT / "logs"))
    ap.add_argument("--out", default=str(ROOT / "figures"))
    ap.add_argument("--sessions", nargs="*", help="session ids to include (default: all)")
    ap.add_argument("--tolerance", type=float, default=0.75)
    ap.add_argument("--include-calibration", action="store_true")
    args = ap.parse_args()

    log_dir, out = Path(args.logs), Path(args.out)
    if not log_dir.exists():
        raise SystemExit(f"No logs found at {log_dir} - play a session first.")
    out.mkdir(parents=True, exist_ok=True)
    sessions = load_sessions(log_dir, set(args.sessions) if args.sessions else None)

    shots = [s for sess in sessions for s in sess["shots"]
             if args.include_calibration or s["mode"] != "calibration"]
    if not shots:
        print("No shots logged yet.")

    makes = np.array([s["outcome"] == "make" for s in shots], dtype=bool)
    swish = np.array([s["swish"] == "1" for s in shots], dtype=bool)
    form = np.array([float(s["form_score"]) for s in shots])
    power_ratio = np.array([float(s["power"]) / float(s["target_power"]) for s in shots])
    levels = np.array([int(s["level"]) for s in shots])

    # Detection accuracy over sessions that have ground-truth marks.
    tp = fp = fn = 0
    latencies = []
    gt_sessions = 0
    for sess in sessions:
        gt = [float(e["t"]) for e in sess["events"] if e["type"] == "gt_shot"]
        det = [float(e["t"]) for e in sess["events"] if e["type"] == "detected_shot"]
        if not gt:
            continue
        gt_sessions += 1
        a, b, c, lat = match_detections(gt, det, args.tolerance)
        tp, fp, fn = tp + a, fp + b, fn + c
        latencies += lat
    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    f1 = ratio(2 * precision * recall, precision + recall) if tp else float("nan")

    metas = [s["meta"] for s in sessions if s["meta"].get("frames")]
    frames = sum(m["frames"] for m in metas)
    weighted = lambda key: ratio(sum(m[key] * m["frames"] for m in metas), frames)

    rows = [
        ("Sessions", f"{len(sessions)}"),
        ("Shots", f"{len(shots)}"),
        ("Field-goal %", f"{100 * makes.mean():.1f}" if len(shots) else "-"),
        ("Swish %", f"{100 * swish.mean():.1f}" if len(shots) else "-"),
        ("Form score (mean +/- sd)", f"{form.mean():.1f} +/- {form.std():.1f}" if len(shots) else "-"),
        ("Power / target (mean +/- sd)",
         f"{power_ratio.mean():.2f} +/- {power_ratio.std():.2f}" if len(shots) else "-"),
    ]
    for lo, hi in FORM_BINS:
        sel = (form >= lo) & (form <= hi)
        rows.append((f"FG% at form {lo}-{hi}",
                     f"{100 * makes[sel].mean():.1f} (n={sel.sum()})" if sel.any() else "- (n=0)"))
    if gt_sessions:
        rows += [
            ("Detection precision", f"{precision:.3f}"),
            ("Detection recall", f"{recall:.3f}"),
            ("Detection F1", f"{f1:.3f}"),
            ("Detection latency (ms, mean)", f"{1000 * np.mean(latencies):.0f}" if latencies else "-"),
            ("GT / TP / FP / FN", f"{tp + fn} / {tp} / {fp} / {fn}"),
        ]
    if metas:
        rows += [
            ("Frames processed", f"{frames}"),
            ("Pose detection rate", f"{100 * weighted('pose_detection_rate'):.1f}%"),
            ("Pose inference (ms/frame)", f"{weighted('mean_pose_ms'):.1f}"),
            ("End-to-end loop (ms/frame)", f"{weighted('mean_loop_ms'):.1f}"),
        ]

    width = max(len(k) for k, _ in rows)
    print("\n".join(f"{k:<{width}}  {v}" for k, v in rows))

    (out / "summary.md").write_text(
        "| Metric | Value |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in rows) + "\n",
        encoding="utf-8")
    tex_rows = "\n".join(f"{latex_escape(k)} & {latex_escape(v)} \\\\" for k, v in rows)
    (out / "summary.tex").write_text(
        "\\begin{table}[t]\n\\centering\n\\caption{Experimental summary}\n\\label{tab:summary}\n"
        "\\begin{tabular}{lr}\n\\hline\nMetric & Value \\\\\n\\hline\n" + tex_rows +
        "\n\\hline\n\\end{tabular}\n\\end{table}\n", encoding="utf-8")

    if not len(shots):
        return

    plt.rcParams.update({"font.size": 9, "figure.dpi": 200, "savefig.bbox": "tight"})
    col_w = 3.4  # IEEE single-column width in inches

    fig, ax = plt.subplots(figsize=(col_w, 2.2))
    ax.hist(form, bins=np.arange(0, 105, 5), color="#e07b24", edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Form score at set point")
    ax.set_ylabel("Shots")
    fig.savefig(out / "form_histogram.png")
    plt.close(fig)

    labels, rates, counts = [], [], []
    for lo, hi in FORM_BINS:
        sel = (form >= lo) & (form <= hi)
        labels.append(f"{lo}-{hi}")
        rates.append(100 * makes[sel].mean() if sel.any() else 0)
        counts.append(int(sel.sum()))
    fig, ax = plt.subplots(figsize=(col_w, 2.2))
    bars = ax.bar(labels, rates, color="#3b7dd8", edgecolor="black", linewidth=0.5)
    for bar, n in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"n={n}", ha="center", fontsize=7)
    ax.set_xlabel("Form score")
    ax.set_ylabel("Field-goal %")
    ax.set_ylim(0, 110)
    fig.savefig(out / "fg_by_form.png")
    plt.close(fig)

    issues = Counter(i for s in shots for i in s["issues"].split(";") if i)
    if issues:
        names, freq = zip(*issues.most_common())
        fig, ax = plt.subplots(figsize=(col_w, 2.4))
        ax.barh([ISSUE_LABELS.get(n, n) for n in names][::-1],
                [100 * f / len(shots) for f in freq][::-1], color="#c0392b")
        ax.set_xlabel("% of shots flagged")
        fig.savefig(out / "issue_frequency.png")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(col_w, 2.4))
    ax.scatter(power_ratio[makes], form[makes], s=10, c="#27ae60", label="make", alpha=0.7)
    ax.scatter(power_ratio[~makes], form[~makes], s=10, c="#c0392b", label="miss", alpha=0.7)
    ax.axvspan(0.85, 1.15, color="grey", alpha=0.15, label="no-penalty band")
    ax.set_xlabel("Release power / calibrated target")
    ax.set_ylabel("Form score")
    ax.legend(fontsize=7, loc="lower right")
    fig.savefig(out / "power_vs_form.png")
    plt.close(fig)

    lv = sorted(set(levels))
    fig, ax = plt.subplots(figsize=(col_w, 2.2))
    ax.bar([str(l) for l in lv], [100 * makes[levels == l].mean() for l in lv], color="#8e44ad")
    ax.set_xlabel("Level")
    ax.set_ylabel("Field-goal %")
    fig.savefig(out / "fg_by_level.png")
    plt.close(fig)

    print(f"\nTables and figures written to {out}")


if __name__ == "__main__":
    main()
