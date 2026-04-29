#!/bin/bash
#SBATCH --job-name=decode_EmgIntent
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=256G
#SBATCH --time=48:00:00
#SBATCH --output=logs/decode_EmgIntent_%j.out
#SBATCH --error=logs/decode_EmgIntent_%j.err

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    ROOT_DIR="$SLURM_SUBMIT_DIR"
else
    ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "$ROOT_DIR"

source /mnt/MORSHEDLAB/home/uutsha/miniforge3/etc/profile.d/conda.sh
conda activate emg_intent
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

CONFIG="configs/baseline.yaml"
SSL_CONFIG="configs/pretrain_ssl.yaml"
CKPT_DIR="checkpoints/intent_v7"
SSL_CKPT_DIR="checkpoints/ssl_pretrain"
RESUME_CKPT="$CKPT_DIR/latest.pt"
BEST_CKPT="$CKPT_DIR/best_f1.pt"
SSL_FINAL="$SSL_CKPT_DIR/final.pt"
FORCE_REBUILD_CACHE="${FORCE_REBUILD_CACHE:-0}"
RUN_SSL="${RUN_SSL:-1}"                # calibrated_context_v1 default: CPEP-lite warm-start, set 0 for ablation
FORCE_SSL_RERUN="${FORCE_SSL_RERUN:-0}"
CLEAN_RUN="${CLEAN_RUN:-auto}"         # auto: clean fresh runs, preserve resume runs
RUN_DIAGNOSTICS="${RUN_DIAGNOSTICS:-1}" # preflight label stability checks after cache build
DIAG_MAX_BATCHES="${DIAG_MAX_BATCHES:-20}"
DIAG_BATCH_SIZE="${DIAG_BATCH_SIZE:-128}"
DIAG_NOISE_REPEATS="${DIAG_NOISE_REPEATS:-1}"
DIAG_NOISE_SIGMAS="${DIAG_NOISE_SIGMAS:-0.05}"
RUN_THRESHOLD_AUDIT="${RUN_THRESHOLD_AUDIT:-0}" # expensive grid audit; enable only when tuning labels
AUDIT_MAX_BATCHES="${AUDIT_MAX_BATCHES:-10}"
AUDIT_BATCH_SIZE="${AUDIT_BATCH_SIZE:-128}"
FINAL_EVAL_MAX_BATCHES="${FINAL_EVAL_MAX_BATCHES:-200}" # set 0 for uncapped final evaluation
RUN_HIER_PREFLIGHT="${RUN_HIER_PREFLIGHT:-1}"
RUN_CONTEXT_SWEEP="${RUN_CONTEXT_SWEEP:-1}"
RUN_HARD_GATES="${RUN_HARD_GATES:-1}"
HARD_GATE_STEPS="${HARD_GATE_STEPS:-250}"
CALIBRATED_EVAL_MAX_BATCHES="${CALIBRATED_EVAL_MAX_BATCHES:-200}" # set 0 for uncapped calibrated eval
CALIBRATED_SUPPORT_SIZES="${CALIBRATED_SUPPORT_SIZES:-0 16 32 64 128 256 512 1024}"

if [[ "$CLEAN_RUN" == "auto" ]]; then
    if [[ "${EMG_RESUME:-0}" == "1" ]]; then
        CLEAN_RUN=0
    else
        CLEAN_RUN=1
    fi
fi

if [[ "$CLEAN_RUN" == "1" && "${EMG_RESUME:-0}" == "1" ]]; then
    echo "[ERROR] CLEAN_RUN=1 conflicts with EMG_RESUME=1. Choose one."
    exit 2
fi

# Detect GPU count using PyTorch — this is the ground truth because it
# respects CUDA_VISIBLE_DEVICES set by SLURM. nvidia-smi may report ALL
# physical GPUs on the node regardless of cgroup/task restrictions.
GPU_COUNT=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo "0")
if [[ "$GPU_COUNT" -lt 1 ]] 2>/dev/null; then
    GPU_COUNT=1
    echo "[WARN] torch.cuda.device_count() returned 0 — falling back to single-GPU mode"
fi

mkdir -p logs "$CKPT_DIR" "$SSL_CKPT_DIR"

echo "============================================================"
echo "EMG intent — calibrated context-state training job (v7 path)"
echo "Host          : $(hostname)"
echo "Started       : $(date)"
echo "Config        : $CONFIG"
echo "SSL config    : $SSL_CONFIG"
echo "Working dir   : $(pwd)"
echo "GPUs (torch)  : $GPU_COUNT"
echo "CUDA_VIS_DEVS : ${CUDA_VISIBLE_DEVICES:-<not set>}"
echo "SLURM_GPUS    : ${SLURM_GPUS_ON_NODE:-<not set>}"
echo "RUN_SSL       : $RUN_SSL"
echo "CLEAN_RUN     : $CLEAN_RUN"
echo "RUN_DIAGNOSTICS: $RUN_DIAGNOSTICS"
echo "RUN_THRESHOLD_AUDIT: $RUN_THRESHOLD_AUDIT"
echo "FINAL_EVAL_MAX_BATCHES: $FINAL_EVAL_MAX_BATCHES"
echo "RUN_HIER_PREFLIGHT: $RUN_HIER_PREFLIGHT"
echo "RUN_CONTEXT_SWEEP: $RUN_CONTEXT_SWEEP"
echo "RUN_HARD_GATES: $RUN_HARD_GATES"
echo "HARD_GATE_STEPS: $HARD_GATE_STEPS"
echo "CALIBRATED_EVAL_MAX_BATCHES: $CALIBRATED_EVAL_MAX_BATCHES"
echo "CALIBRATED_SUPPORT_SIZES: $CALIBRATED_SUPPORT_SIZES"
echo "============================================================"

echo
echo "[Step 1/6] Labeler unit tests (deterministic; cheap)"
python -m unittest tests.test_label_generator -v

echo
echo "[Step 2/6] Cache / calibration build"
if [[ "$FORCE_REBUILD_CACHE" == "1" ]]; then
    echo "FORCE_REBUILD_CACHE=1 -> rebuilding per-session cache + calibration."
    python scripts/build_cache.py --config "$CONFIG" --force
else
    echo "Validating existing session cache first."
    if python scripts/build_cache.py --config "$CONFIG" --validate-only; then
        echo "Existing cache is valid; skipping rebuild."
    else
        echo "Cache is missing or stale; rebuilding."
        python scripts/build_cache.py --config "$CONFIG"
    fi
fi

echo
echo "[Step 3/6] Label learnability + threshold stability diagnostics"
if [[ "$RUN_DIAGNOSTICS" == "1" ]]; then
    echo "Running diagnostics on cached windows before training."
    echo "  DIAG_MAX_BATCHES=$DIAG_MAX_BATCHES"
    echo "  DIAG_BATCH_SIZE=$DIAG_BATCH_SIZE"
    echo "  DIAG_NOISE_REPEATS=$DIAG_NOISE_REPEATS"
    echo "  DIAG_NOISE_SIGMAS=$DIAG_NOISE_SIGMAS"
    CUDA_VISIBLE_DEVICES="" python scripts/diagnose_learnability.py \
        --config "$CONFIG" \
        --max-batches "$DIAG_MAX_BATCHES" \
        --batch-size "$DIAG_BATCH_SIZE" \
        --num-workers 0 \
        --noise-sigmas $DIAG_NOISE_SIGMAS \
        --noise-repeats "$DIAG_NOISE_REPEATS" \
        --out "$CKPT_DIR/diagnostics_learnability_preflight.json"
    python - <<'PY'
import json, sys
from pathlib import Path
p = Path("checkpoints/intent_v7/diagnostics_learnability_preflight.json")
d = json.loads(p.read_text())
bad = []
for split, item in d.get("splits", {}).items():
    for oracle_name in ("state_oracle", "finger_oracle"):
        m = item.get(oracle_name, {})
        mean = float(m.get("mean_f1", 0.0))
        worst = min(
            [float(v.get("macro_f1", 0.0)) for v in m.get("per_factor", {}).values()] or [0.0]
        )
        if mean < 0.995 or worst < 0.995:
            bad.append((split, oracle_name, mean, worst))
if bad:
    print("[ERROR] Hierarchical label preflight failed oracle consistency:")
    for split, oracle_name, mean, worst in bad:
        print(f"  {split}: {oracle_name} mean_f1={mean:.3f} worst_factor={worst:.3f}")
    sys.exit(3)
print("[OK] Hierarchical label preflight passed state/finger oracle consistency.")
PY
    if [[ "$RUN_THRESHOLD_AUDIT" == "1" ]]; then
        echo "Running threshold grid audit (opt-in; can be expensive)."
        CUDA_VISIBLE_DEVICES="" python scripts/audit_threshold_stability.py \
            --config "$CONFIG" \
            --max-batches "$AUDIT_MAX_BATCHES" \
            --batch-size "$AUDIT_BATCH_SIZE" \
            --noise-repeats "$DIAG_NOISE_REPEATS" \
            | tee "$CKPT_DIR/threshold_stability_preflight.txt"
    else
        echo "RUN_THRESHOLD_AUDIT=0 — skipping expensive threshold grid audit."
        echo "Set RUN_THRESHOLD_AUDIT=1 if you are actively tuning label thresholds."
    fi
    if [[ "$RUN_HIER_PREFLIGHT" == "1" ]]; then
        echo "Running calibrated_context_v1 wiring preflight."
        CUDA_VISIBLE_DEVICES="" python scripts/preflight_hierarchical_gates.py \
            --config "$CONFIG" \
            --batch-size 8 \
            --num-workers 0
    fi
    if [[ "$RUN_CONTEXT_SWEEP" == "1" ]]; then
        echo "Running calibrated context length shape sweep."
        CUDA_VISIBLE_DEVICES="" python scripts/context_sweep.py \
            --config "$CONFIG" \
            --batch-size 2 \
            --num-workers 0 \
            --out "$CKPT_DIR/context_sweep_preflight.json"
    fi
    if [[ "$RUN_HARD_GATES" == "1" ]]; then
        echo "Running one-session overfit hard gate."
        python scripts/preflight_context_training_gates.py \
            --config "$CONFIG" \
            --batch-size 4 \
            --steps "$HARD_GATE_STEPS" \
            --out "$CKPT_DIR/hard_gate_preflight.json"
    fi
else
    echo "RUN_DIAGNOSTICS=0 — skipping label stability diagnostics."
fi

echo
echo "[Step 4/6] Optional SSL pretraining"
if [[ "$RUN_SSL" == "1" ]]; then
    if [[ -f "$SSL_FINAL" && "$FORCE_SSL_RERUN" != "1" ]]; then
        echo "SSL checkpoint already exists at $SSL_FINAL — skipping pretraining."
        echo "Set FORCE_SSL_RERUN=1 to rerun the SSL pass."
    else
        torchrun --standalone --nproc_per_node="$GPU_COUNT" scripts/pretrain_ssl.py --config "$SSL_CONFIG"
    fi
else
    echo "RUN_SSL=0 — skipping SSL pretraining."
fi

echo
echo "[Step 5/6] Main training (calibrated context-state intent, optionally warm-started from SSL)"
EXTRA_ARGS=()
if [[ "$CLEAN_RUN" == "1" ]]; then
    echo "CLEAN_RUN=1 -> removing supervised v7 checkpoint/eval artifacts."
    rm -f \
        "$CKPT_DIR/latest.pt" \
        "$CKPT_DIR/best_f1.pt" \
        "$CKPT_DIR/best_zero_shot.pt" \
        "$CKPT_DIR/history.json" \
        "$CKPT_DIR/eval_results.json" \
        "$CKPT_DIR/eval_summary.json" \
        "$CKPT_DIR/calibrated_eval.json" \
        "$CKPT_DIR/context_sweep_preflight.json" \
        "$CKPT_DIR/hard_gate_preflight.json" \
        "$CKPT_DIR/eval_held_out_user.json" \
        "$CKPT_DIR/eval_held_out_stage.json" \
        "$CKPT_DIR/eval_held_out_user_stage.json"
fi
if [[ "$RUN_SSL" == "1" && -f "$SSL_FINAL" ]]; then
    echo "Warm-starting encoder from $SSL_FINAL"
    # The supervised config already supports `training.pretrain_encoder`;
    # passing it via env makes CI easier. Users who prefer pinning the
    # path in the config can uncomment the `pretrain_encoder` line in
    # configs/baseline.yaml instead.
    export EMG_PRETRAIN_ENCODER="$SSL_FINAL"
fi
if [[ "${EMG_RESUME:-0}" == "1" && -f "$RESUME_CKPT" ]]; then
    echo "Resuming from $RESUME_CKPT"
    torchrun --standalone --nproc_per_node="$GPU_COUNT" scripts/train.py --config "$CONFIG" --resume "$RESUME_CKPT"
else
    echo "Starting fresh training run"
    torchrun --standalone --nproc_per_node="$GPU_COUNT" scripts/train.py --config "$CONFIG"
fi

echo
echo "[Step 6/6] Best-checkpoint evaluation (all held-out splits)"
if [[ -f "$BEST_CKPT" ]]; then
    EVAL_ARGS=(--config "$CONFIG" --checkpoint "$BEST_CKPT" --full-report)
    if [[ "$FINAL_EVAL_MAX_BATCHES" != "0" ]]; then
        EVAL_ARGS+=(--max-batches "$FINAL_EVAL_MAX_BATCHES")
    fi
    python scripts/evaluate.py "${EVAL_ARGS[@]}"
    CAL_ARGS=(--config "$CONFIG" --checkpoint "$BEST_CKPT" --out "$CKPT_DIR/calibrated_eval.json" --support-sizes $CALIBRATED_SUPPORT_SIZES)
    if [[ "$CALIBRATED_EVAL_MAX_BATCHES" != "0" ]]; then
        CAL_ARGS+=(--max-batches "$CALIBRATED_EVAL_MAX_BATCHES")
    fi
    python scripts/evaluate_calibrated.py "${CAL_ARGS[@]}"
else
    echo "[WARN] Best checkpoint not found at $BEST_CKPT — skipping evaluation."
fi

echo
echo "Finished: $(date)"
