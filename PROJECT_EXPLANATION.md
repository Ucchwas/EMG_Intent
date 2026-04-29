# Project Explanation

## Goal

Learn a compositional **intent program** from wrist sEMG. Rather than one flat gesture label, the model predicts four coordinated factors that together describe what the hand is doing:

```
HANDSHAPE=pinch; FINGERS=thumb+index; MOTION=close; SPEED=slow
```

Target: per-factor macro-F1 > 0.70 on every held-out split.

## Input and ground truth

The [emg2pose](https://github.com/facebookresearch/emg2pose) dataset provides paired 16-channel sEMG @ 2000 Hz and 20-DoF hand pose. Pose is used **only** as supervision; the model sees EMG at train and inference time.

For each training sample:
- **Input**: a 3-second EMG window shaped `(16, 6000)` — 2 s of past causal context + 1 s of labelled window. Bandpassed 20–500 Hz, 60 Hz notched.
- **Pose target**: the 1 s labelled window resampled to 30 Hz → `(20, 30)`, session-normalised to [0, 1] using per-joint `p5`/`p95` computed once during cache build.
- **Factor labels**: derived by `data/label_generator.py` from that same 30 Hz pose window inside the dataloader's collate function. Deterministic thresholds (handshape flex patterns, finger activity, velocity magnitude, speed buckets) live in `configs/baseline.yaml` under `labeler:`.

Because labels are produced at the *same* 30 Hz resolution used for evaluation, there is no train/eval resolution mismatch.

## Why the `.intent_cache/` exists

Decoding HDF5 and running band/notch filters every epoch is far too slow. `scripts/build_cache.py` does the preprocessing once per session and stores:
- filtered EMG `.npy`
- pose arrays resampled to 30 Hz
- valid-pose masks
- per-session `p5`/`p95` calibration
- compact per-split manifests mapping windows → sessions

Training reads sliced windows directly from these arrays.

## Architecture (classification-primary)

One shared encoder feeds two heads. Classification is primary; pose is an auxiliary regulariser that keeps the latent representation kinematically grounded.

### Encoder — [models/emg_encoder.py](models/emg_encoder.py)
TDS (Time-Depth Separable) convolution stem + 6 TDS blocks with selective downsampling (stride-2 at 3 of 6 blocks) + 2-layer BiLSTM. 16-ch @ 6000 samples → tokens `(B, 150, 384)`. ~7.5 M params. Unchanged from the prior `vemg2pose`-proven design.

### Classification head — [models/descriptor_decoder.py](models/descriptor_decoder.py)
- **Per-factor attention pool**: each of the four factors has its own learnable query vector that attends (softmax) over the 150 tokens, producing a factor-specific 384-dim summary.
- **Shared MLP**: LayerNorm → Linear(384, 256) → GELU → Dropout(0.2).
- **Per-factor heads**: Linear(256, 256) → GELU → Dropout(0.2) → Linear(256, K_factor).
- **Loss**: focal cross-entropy (γ=2.0) with sqrt-inverse-frequency class weights that are computed once from the first ~100 training batches and synced across DDP ranks.

### Pose decoder — [models/pose_decoder.py](models/pose_decoder.py)
Predicts an **anchor** pose plus per-step **velocities**; the output trajectory is `anchor + cumsum(velocity)`. MSE on pose + small MSE on velocity differences. Loss weight ramps 0.1 → 0.3 over the first 10 epochs so the classifier settles first.

## Training — [train/trainer.py](train/trainer.py)

- Optimiser: AdamW, lr=1e-4, weight_decay=1e-2, cosine schedule with 10% warmup.
- AMP: bfloat16.
- EMA weights, decay 0.999, starts epoch 4; EMA weights are swapped in for evaluation.
- Gradient clip 1.0, non-finite patience 3.
- DDP + SyncBatchNorm.
- **No warmup/main phase split** — a key change from the previous design, which had gradient explosions when auxiliary classification was switched on mid-training.

Every epoch logs `loss cls pose(w=…) vel lr gmean gmax`. Evaluation runs every 2 epochs starting at epoch 2; best checkpoint is selected by `avg_direct_f1` over all held-out splits.

## Evaluation — [scripts/evaluate.py](scripts/evaluate.py)

For each split (`held_out_user`, `held_out_stage`, `held_out_user_stage`) the script reports **both**:
- `direct_f1` / `direct_accuracy` — argmax over `cls_logits` (primary metric)
- `pose_f1` / `pose_accuracy` — deterministic labeler applied to **predicted** pose (diagnostic; measures how kinematically coherent the latent has become)

Outputs per split: per-factor F1/accuracy, per-class F1, confusion matrices (direct + pose), exact-match rate, and a predictions dump. A summary JSON writes `avg_direct_f1`, `avg_pose_f1`, and the back-compat alias `avg_mean_f1`.

## Canonical artifacts

- Config: [configs/baseline.yaml](configs/baseline.yaml) (`phase: cls_primary_v1`)
- Cache: `data/emg2pose_data/.intent_cache/`
- Checkpoints: `checkpoints/cls_primary_v1/` (`latest.pt`, `best_f1.pt`)
- Logs: `logs/emg_intent_cls_primary_<jobid>.{out,err}`

## Why this differs from earlier iterations

Earlier versions used a pose-first pipeline (EMG → pose → deterministic labeler → factors) with offline label generation into `data/labels.json`, warmup/main phase split, and F1 plateauing at ~0.24. Six root causes were fixed at once:

1. Gradient explosion at the warmup→main transition → **single-phase training** from epoch 1.
2. 60 Hz training labels vs 30 Hz eval → **labels computed from 30 Hz `pose_target`** in the collate.
3. Indirect prediction through noisy pose → **direct classification is now primary**.
4. Severe class imbalance (FINGERS `all` ≈ 80 %) → **focal loss + sqrt-inverse-freq weights**.
5. Classifier got no gradient during warmup → **classifier trains from epoch 1** at weight 1.0.
6. Only 5 effective epochs → **100 epochs, patience 15**.

## Sanity-check sequence

```bash
python -m unittest tests.test_label_generator -v
python scripts/build_cache.py --config configs/baseline.yaml --validate-only
sbatch job_emg_v3.sh
```
