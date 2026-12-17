# CV Hoops

A webcam basketball shooting game. MediaPipe Pose tracks your body, a state machine
detects your shooting motion, your form is scored at the set point, and a virtual ball
is launched at an on-screen hoop. Good form and the right release power make shots;
bad form adds scatter.

CPS 843 term project, built on top of `Basketball_Shooting_Form_Correction.py`.

## Setup

```bash
pip install -r requirements.txt
python main.py
```

Stand 2-3 m from the camera so your head, both shoulders and your shooting arm are in
view (knees too, for the knee-bend check).

## How to play

| Key | Action |
|---|---|
| `1` | Timed challenge (60 s, hoop starts moving as you level up) |
| `2` | Practice (full form feedback, `+`/`-` to change level) |
| `C` | Calibrate release power (3 normal shots) - do this first |
| `H` | Toggle shooting hand |
| `G` | Mark a real shot (ground truth for evaluation) |
| `ESC` | Back to menu |
| `Q` | Quit |

Shooting: raise the ball to your set point (wrist above shoulder, elbow bent), then
extend up and release. Scoring: 2 points per make, +1 for form >= 85, +1 for a swish,
multiplied by x2 / x3 on 3- and 6-make streaks. Every 4 makes in the timed mode raises
the level (moving hoop, smaller rim).

## Options

```
python main.py --hand left            # left-handed
python main.py --record               # save raw camera video into the session log
python main.py --video clip.mp4       # replay a recording through the same pipeline
python main.py --model-complexity 0   # faster, less accurate pose model
python main.py --seed 42              # reproducible shot outcomes
```

## Evaluation

Every run writes `logs/<session>/` with `shots.csv` (per-shot form metrics, power,
outcome), `events.csv` (detected shots and `G` ground-truth marks) and `session.json`
(FPS, pose latency, detection rate).

```bash
python analyze_results.py
```

prints a summary and writes figures plus `summary.md` / `summary.tex` (an IEEE-ready
table) to `figures/`. Shot-detection precision/recall/F1 is computed for sessions that
contain `G` marks.

## Tests

```bash
python -m unittest -v
```

## Layout

| File | Purpose |
|---|---|
| `main.py` | Camera/video loop, pose inference, display |
| `basketball_game/form_analysis.py` | Form scoring (adapted from the original analyzer) |
| `basketball_game/shot_detector.py` | READY -> SET -> release state machine, release power |
| `basketball_game/physics.py` | Projectile motion, rim/backboard collisions, make detection |
| `basketball_game/game.py` | Modes, scoring, levels, shot outcome model, HUD |
| `basketball_game/storage.py` | High scores, config, session logging |
| `analyze_results.py` | Report tables and figures |

## Extension: paired 2D versus estimated 3D pose and four-phase analysis

**Use Python 3.11 or 3.12.** The original game is still the default; its
2D set-point score, shot thresholds, power calibration, ball physics and
outcome model are unchanged. Comparison mode does not affect game scoring.

### Play with paired research feedback

```bash
python main.py --compare --participant P01 --view 45 --autostart practice
```

This runs independent 2D and 3D detectors on the same frames, including menu
and calibration frames, and displays detected-shot counts and the last completed
phase assessments. Press G for every actual release if labelling live; add
`--annotated` **only** when all actual releases in the entire session are marked
(including intentionally negative sessions). The comparison stream is independent
of whether virtual balls are launched or resolve.

### Recommended experiment: offline replay with human-labelled timestamps

Use constant-frame-rate recordings, one participant, one hand and one angle per
clip. Use anonymous participant IDs and view labels such as 0, 45 and 90.
Manually annotate the real release time in seconds from the first video frame,
independently of the detector output. Each clip has a separate CSV with header
`t` and one release timestamp per row; a header-only CSV explicitly indicates
that a fully annotated clip contains no real shots. Omit the annotation argument
for unlabelled clips. Do not treat unlabelled clips as negatives.

```bash
python compare_pose.py --video recordings/P01_45.mp4 --ground-truth annotations/P01_45.csv --participant P01 --view 45 --hand right
python comparison_results.py --logs logs --out figures --tolerance 0.75
```

Run the first command for each recording, including non-shooting motions.
It replays each frame once without the GUI or game, and both detectors receive
the same image/world landmark inference and timestamp. Each clip gets a unique
log directory; `--out` can select a specific empty directory. Keep camera
placement, frame rate, model complexity and software version consistent.
The original game evaluation remains available via `python analyze_results.py`;
the separate comparison script evaluates the research logs, not virtual outcomes.

### Implementation and interpretation

- **2D** uses the original resolution-corrected pixel coordinates, projected
  shoulder width, original angle, wrist smoothing, release thresholds and FSM.
- **3D** uses MediaPipe's estimated hip-centred world landmarks in metres, dot
  product interior angles and 3D shoulder width; lateral alignment is projected
  onto the horizontal shoulder axis. The same nominal FSM thresholds are used.
  World wrist speed is hip-relative, whereas baseline pixel wrist speed also
  includes image translation; differences cannot be attributed to angle
  representation alone. No 2D fallback is counted as 3D.
- **Preparation**: deepest visible knee bend within 0.75 s before entering SET
  among arm-down observations; provisional 150–175 degree target (same knee
  range as the baseline). No visible knee sample means unavailable.
- **Set point**: same selected frame and penalties as the baseline, using the
  respective geometry. Lower-body omissions retain the baseline behaviour.
- **Release**: record elbow angle, release height, peak wrist speed and set
  duration; a separate provisional 160-degree extension feedback target does
  not change detection decisions (the release gate remains 145 degrees).
- **Follow-through**: observe for 0.35 s after release, check elbow >= 145
  degrees and wrist above nose. A frame gap > 0.15 s, missing upper-body pose
  or an early end makes the result unavailable. The first sample at/after
  the window closes the observation. No ball or wrist-flick tracking.
- Scores and phase targets are heuristics, not validated coaching grades.
  Estimated 3D world landmarks are not calibrated motion-capture measurements.
  No claim of improved real-world accuracy is made before testing.

### Comparison outputs

| File | Contents |
|---|---|
| comparison_frames.csv | Both modes, model validity, frame timestamps, angles, detected releases, per-mode analysis time, shared pose inference time |
| comparison_shots.jsonl | One strict JSON object per detected release, four phase assessments (null/unavailable for missing data) |
| comparison_meta.json | Participant, view, hand, source and annotation status |
| comparison_ground_truth.csv | Imported real release times (offline labelled clips) |
| figures/pose_comparison.csv | Per-participant, per-view and pooled counts, precision, recall, F1, visibility coverage, timings and phase summaries |
| figures/comparison_f1.png | View-wise detection F1 when defined |
| figures/comparison_valid_frame_fraction.png | View-wise valid-frame fraction |

Precision/recall/F1 use only fully annotated clips and one-to-one timestamp
matching (default tolerance 0.75 s). Undefined denominators remain blank
(including F1 when TP=FP=FN=0), not fabricated zeros. Phase pass rates are
computed only among observable, detected phases and are not phase accuracy.
Analysis timing excludes shared inference, which is logged separately.
Do not compare phase pass rates as ground-truth accuracy. Synthetic unit
tests validate logic only, not human shooting results.

### Tests

```bash
python -m unittest discover -s tests -v
```

The original 16 regression tests are retained; additional tests exercise depth,
yaw invariance, left hand, missing data, complete/incomplete phase capture, and
labelled negative versus unlabelled clips.

Validation during implementation: all 28 automated tests passed (16 original
and 12 extension tests) with Python 3.12, MediaPipe 0.10.21, OpenCV 4.11 and
NumPy 1.26.4. A blank-video offline smoke test also ran successfully. Live
camera/GUI interaction and real participant recordings were not tested here.
No experimental results are bundled.
