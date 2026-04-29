# Hierarchical Few-Shot Calibrated EMG Intent Decoding

This project decodes hand intent from 16-channel wrist sEMG using a
hierarchical metric-learning formulation. The default path is still `job_emg_v3.sh`,
`configs/baseline.yaml`, and `checkpoints/intent_v7/`, but the primary task is
now `hier_intent_v1`.

## Main Idea

The old direct symbolic classifier plateaued near held-out macro-F1 `0.57`.
The current default predicts a consistent pose-grounded hierarchy plus
per-factor embeddings for few-shot prototype calibration:

```text
EMG -> hierarchical state + metric embeddings -> HANDSHAPE, FINGERS, MOTION, ACTIVITY
```

The paper-facing claim should report two protocols:

- zero-shot held-out user/stage performance;
- few-shot calibrated performance with a small support set and a separate query set.

The `>=0.75` target is the calibrated target, not a hidden zero-shot claim.

## Input / Targets / Output

Input clip:
- `emg_clip`: `(B, 16, T_clip)`, default 4 s at 2000 Hz.
- Label subwindows: 1 s windows every 0.5 s inside the clip.

Primary continuous target:
- `intent_state_v3`: `(B, N, 24)`.
- Layout: median finger `(5)`, early finger `(5)`, late finger `(5)`, delta finger `(5)`,
  mean flex `(1)`, spread `(1)`, motion delta `(1)`, activity magnitude `(1)`.

Primary symbolic factors:
- `HANDSHAPE = open | grasp | flat`
- `FINGERS = all | partial`
- `MOTION = extend | flex | hold`
- `ACTIVITY = stable | moving`

Legacy v7 `SPEED` is kept only as a diagnostic/ablation.

Hierarchy:
- `HANDSHAPE` and `FINGERS` use full-window median posture.
- `ACTIVITY` uses endpoint activity magnitude.
- `MOTION=hold` exactly when `ACTIVITY=stable`; moving windows use a separate extend/flex direction head.

## Model

`HierarchicalIntentModel` combines:

- raw EMG TDS/Conformer encoder;
- explicit log-RMS/envelope and time-domain feature branches;
- token-level multi-scale temporal convolution;
- clip-level window-query decoder;
- hierarchical state regression;
- posture, activity, and direction heads;
- per-factor metric embeddings for support-set prototype calibration;
- low-weight finger/pose reconstruction heads for diagnostics.

Training is staged through hierarchy/state warmup, joint factor+metric training,
and classification/calibration-focused fine-tuning.

## Run

```bash
sbatch job_emg_v3.sh
```

The job runs labeler tests, cache validation/build, hierarchical preflight,
training, normal evaluation, and calibrated evaluation. SSL pretraining is now
optional:

```bash
RUN_SSL=1 sbatch job_emg_v3.sh
```

Useful outputs:

- `checkpoints/intent_v7/best_f1.pt`
- `checkpoints/intent_v7/eval_results.json`
- `checkpoints/intent_v7/calibrated_eval.json`
- `checkpoints/intent_v7/history.json`

## Local Checks

```bash
python -m unittest tests.test_label_generator -v
python -m unittest tests.test_model_smoke -v
python scripts/preflight_hierarchical_gates.py --config configs/baseline.yaml --batch-size 8 --num-workers 0
python scripts/train.py --config configs/synthetic_cpu.yaml
```

For calibrated evaluation after a trained checkpoint:

```bash
python scripts/evaluate_calibrated.py \
  --config configs/baseline.yaml \
  --checkpoint checkpoints/intent_v7/best_f1.pt \
  --out checkpoints/intent_v7/calibrated_eval.json
```

## Current Research Claim

EMG intent factors are better learned as a hierarchical, pose-grounded metric
problem than as one flat symbolic classifier. A transparent few-shot protocol
then adapts support-set prototypes, feature geometry, and logit calibration for
held-out users/stages while keeping zero-shot results honest.
