# Semantic Program-Intent Decoding From Wrist EMG

This project decodes higher-level action programs from 16-channel wrist sEMG on
the emg2pose dataset. The default entrypoints are unchanged:

- `job_emg_v3.sh`
- `configs/baseline.yaml`
- `checkpoints/intent_v7/`

The default task is now `program_intent_v5`.

## Main Idea

The previous 1-second pose-factor task plateaued around held-out macro-F1
`0.56-0.62`. The current paper-facing task predicts session-level action
programs from longer EMG context and uses pose only as a training-time teacher
and tokenizer:

```text
train pose windows -> 24 coarse pose-grounded action tokens + soft token distributions
session EMG bag -> predicted action-token distribution + STAGE_ID_29 + semantic heads
pose session bag -> pose-token teacher logits/embeddings (training diagnostics/distillation)
```

This is different from simply parsing emg2pose stage names. The stage names give
curated labels such as `PokeDrawPinchRotateclosefar`; the model must infer that
session-level program from wrist EMG, with a support-set calibrated classifier
for user/stage shifts. The pose teacher proves whether the program is separable
from clean pose/finger dynamics before asking EMG to carry the signal. v5 adds
a stronger learned bridge: the EMG model predicts the session-level latent
pose-action distribution directly, matches the teacher's relational embedding
geometry, and trains with support-conditioned episodes that mirror final
few-shot ridge calibration. Hard token sequences remain a diagnostic rather
than the main bottleneck. The current canonical analysis is evidence-first:
before another long training run, use the calibration report to compare the
student against the frozen pose teacher and support-set upper bounds.

## Outputs

`PROGRAM_FAMILY`: one of 8 coarse families:

- `finger_articulation`
- `thumb_gesture`
- `grasp_manipulation`
- `wrist_hand_motion`
- `symbolic_handshape`
- `object_adl`
- `two_hand_interaction`
- `freeform_unconstrained`

`PROGRAM_PRIMITIVES`: multi-label semantic action primitives such as:

- `pinch`, `thumb`, `swipe`, `rotate`, `wiggle_spread`
- `grasp`, `fist_grab`, `flick`, `punch`, `close_far`
- `poke`, `draw`, `object_task`, `wrist_motion`, `throwing`
- `symbolic_shape`, `point_snap`, `two_hand`, `freeform`

`MOVING_HAND`: `left | right | both`, from metadata.

`ACTION_TOKEN_DISTRIBUTION`: a session-level distribution over learned
pose-grounded action tokens. Tokens are fit from train-split pose features only.
The repaired v5 model trains this distribution directly and uses it, together
with session embeddings and semantic logits, for ridge-calibrated few-shot stage
ID. `ACTION_TOKEN_SEQUENCE` is still reported as a diagnostic.

`STAGE_ID_29`: exact emg2pose stage name. This is the primary output for
seen-stage held-out-user evaluation and support-calibrated held-out-stage
evaluation. Exact 29-way zero-shot stage ID is not treated as a fair primary
target because 6 stages have zero train examples.

The old `HANDSHAPE/FINGERS/MOTION/ACTIVITY` task remains in the codebase as a
diagnostic ablation.

## Model

`ProgramIntentModel` v5 uses:

- raw EMG TDS/Conformer encoder;
- explicit log-RMS/envelope branch;
- time-domain EMG feature branch;
- temporal convolution plus transformer context encoder;
- attention/MIL pooling over sampled session clips;
- heads for stage ID, family, primitives, hand/motion/object context, and moving hand;
- a direct session action-token distribution head plus low-weight token-sequence diagnostics;
- a richer session descriptor for official calibration: session embedding,
  clip-embedding mean/std, attention-weighted clip embedding, and predicted
  action-token histogram;
- semantic logits are reported as explanation/ablation features, not fused into the official few-shot metric;
- `PoseProgramTeacher`, a pose/finger session-bag teacher trained first,
  saved as `pose_teacher_best.pt`, frozen, then used as the stable
  distillation target for the EMG student.
- relational teacher distillation over pairwise session similarities, so the
  student learns the teacher's neighborhood structure rather than only its
  per-sample logits;
- support-conditioned episodic loss on the official `embedding + token histogram`
  few-shot feature, using session-disjoint support/query style training with
  differentiable prototype and ridge query losses.

Default program context is an 8-second clip sampled inside a session bag
(`K=16` train clips, `K=32` eval clips by default) with 2-second clip stride.

## Run

```bash
sbatch job_emg_v3.sh
```

The job runs:

1. labeler unit tests;
2. cache validation/build;
3. `program_intent_v5` metadata/model/tokenizer/teacher preflight;
4. optional SSL warm-start;
5. frozen-teacher EMG student training;
6. final program-intent evaluation.

Useful outputs:

- `checkpoints/intent_v7/best_f1.pt`
- `checkpoints/intent_v7/best_seen.pt`
- `checkpoints/intent_v7/best_fewshot_ridge.pt`
- `checkpoints/intent_v7/pose_teacher_best.pt`
- `checkpoints/intent_v7/eval_results.json`
- `checkpoints/intent_v7/program_eval.json`
- `checkpoints/intent_v7/program_eval_full.json`
- `checkpoints/intent_v7/program_preflight.json`
- `checkpoints/intent_v7/program_diagnosis.json`
- `checkpoints/intent_v7/pose_token_diagnostics.json`
- `checkpoints/intent_v7/teacher_student_diagnostics.json`
- `checkpoints/intent_v7/calibration_report.json`
- `checkpoints/intent_v7/learnability_report.json`
- `checkpoints/intent_v7/fewshot_curves_full.json`
- `checkpoints/intent_v7/paper_tables.json`

## Local Checks

```bash
python -m unittest tests.test_label_generator -v
python -m unittest tests.test_model_smoke -v
bash -n job_emg_v3.sh
python scripts/preflight_program_intent.py --config configs/baseline.yaml --batch-size 2 --steps 1 --min-overfit-f1 0.0 --num-workers 0
```

For final evaluation after training:

```bash
python scripts/evaluate_program_intent.py \
  --config configs/baseline.yaml \
  --checkpoint checkpoints/intent_v7/best_f1.pt \
  --out checkpoints/intent_v7/program_eval.json
```

For the publication-ready calibration/learnability report on existing
checkpoints, run this after a promising training run:

```bash
python scripts/report_program_calibration.py \
  --config configs/baseline.yaml \
  --out-dir checkpoints/intent_v7
```

This does not train, but it is expensive. The SLURM job skips it by default
unless `RUN_CALIBRATION_REPORT=1` is set. It loads `best_f1.pt`,
`best_seen.pt`, `best_fewshot_ridge.pt`, and `latest.pt` when present, tunes
support-classifier hyperparameters only on train pseudo-heldout episodes, then
writes the report JSON files listed above.

## Research Claim

The target claim is not merely gesture classification on emg2pose. The claim is:

**session-level wrist-EMG program-intent decoding with softened pose-token
distillation, relational pose-teacher geometry, and support-conditioned ridge
calibration.**

The paper should claim `>=0.75` exact held-out-stage few-shot recognition only
when `learnability_report.json` shows the pose-teacher/support upper bound
supports that claim. Otherwise, the honest contribution is strong seen-stage
session decoding plus a transparent hard-split learnability analysis.

Primary accuracy targets:

- `>=0.90` held-out-user seen-stage exact stage F1;
- `>=0.93` calibrated seen/user-shift stage F1;
- held-out-stage exact few-shot reported honestly, with `0.65-0.70` as the
  immediate stretch unless the pose teacher upper bound supports `>=0.75`.
