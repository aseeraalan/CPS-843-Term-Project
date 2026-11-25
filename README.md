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
