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
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

CONFIG="configs/baseline.yaml"
SSL_CONFIG="configs/pretrain_ssl.yaml"
CKPT_DIR="checkpoints/intent_v7"
SSL_CKPT_DIR="checkpoints/ssl_pretrain"
ACTION_TOKEN_CACHE="data/emg2pose_data/.intent_cache_program_v5"
RESUME_CKPT="$CKPT_DIR/latest.pt"
BEST_CKPT="$CKPT_DIR/best_f1.pt"
SSL_FINAL="$SSL_CKPT_DIR/final.pt"
FORCE_REBUILD_CACHE="${FORCE_REBUILD_CACHE:-0}"
RUN_SSL="${RUN_SSL:-auto}"             # auto: use existing SSL checkpoint, otherwise run SSL once before supervised training
FORCE_SSL_RERUN="${FORCE_SSL_RERUN:-0}"
CLEAN_RUN="${CLEAN_RUN:-auto}"         # auto: clean fresh runs, preserve resume runs
RUN_DIAGNOSTICS="${RUN_DIAGNOSTICS:-1}" # program-intent metadata/model preflight after cache build
DIAG_MAX_BATCHES="${DIAG_MAX_BATCHES:-20}"
DIAG_BATCH_SIZE="${DIAG_BATCH_SIZE:-128}"
DIAG_NOISE_REPEATS="${DIAG_NOISE_REPEATS:-1}"
DIAG_NOISE_SIGMAS="${DIAG_NOISE_SIGMAS:-0.05}"
RUN_THRESHOLD_AUDIT="${RUN_THRESHOLD_AUDIT:-0}" # expensive grid audit; enable only when tuning labels
AUDIT_MAX_BATCHES="${AUDIT_MAX_BATCHES:-10}"
AUDIT_BATCH_SIZE="${AUDIT_BATCH_SIZE:-128}"
FINAL_EVAL_MAX_BATCHES="${FINAL_EVAL_MAX_BATCHES:-0}"   # publication protocol: uncapped final evaluation
RUN_PROGRAM_PREFLIGHT="${RUN_PROGRAM_PREFLIGHT:-1}"
PROGRAM_PREFLIGHT_STEPS="${PROGRAM_PREFLIGHT_STEPS:-160}"
RUN_HIER_PREFLIGHT="${RUN_HIER_PREFLIGHT:-0}"
RUN_CONTEXT_SWEEP="${RUN_CONTEXT_SWEEP:-0}"
RUN_HARD_GATES="${RUN_HARD_GATES:-0}"
HARD_GATE_STEPS="${HARD_GATE_STEPS:-250}"
CALIBRATED_EVAL_MAX_BATCHES="${CALIBRATED_EVAL_MAX_BATCHES:-0}" # set >0 only for a quick smoke run
CALIBRATED_SUPPORT_SIZES="${CALIBRATED_SUPPORT_SIZES:-0 1 2 4 8 16 32}"
RUN_CALIBRATION_REPORT="${RUN_CALIBRATION_REPORT:-0}" # optional paper report; expensive, run after a promising checkpoint
CALIBRATION_REPORT_TUNE="${CALIBRATION_REPORT_TUNE:-0}"
REPORT_ONLY="${REPORT_ONLY:-0}"
REPORT_CHECKPOINTS="${REPORT_CHECKPOINTS:-$BEST_CKPT}"
REPORT_SUPPORT_SIZES="${REPORT_SUPPORT_SIZES:-8 16 32}"
REPORT_FEWSHOT_SEEDS="${REPORT_FEWSHOT_SEEDS:-3}"
REPORT_MAX_BATCHES="${REPORT_MAX_BATCHES:-0}"
REPORT_SKIP_HPARAM_TUNING="${REPORT_SKIP_HPARAM_TUNING:-1}"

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
echo "EMG intent — pose-token distilled program-intent training job (v5/v7 path)"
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
echo "RUN_PROGRAM_PREFLIGHT: $RUN_PROGRAM_PREFLIGHT"
echo "PROGRAM_PREFLIGHT_STEPS: $PROGRAM_PREFLIGHT_STEPS"
echo "HARD_GATE_STEPS: $HARD_GATE_STEPS"
echo "CALIBRATED_EVAL_MAX_BATCHES: $CALIBRATED_EVAL_MAX_BATCHES"
echo "CALIBRATED_SUPPORT_SIZES: $CALIBRATED_SUPPORT_SIZES"
echo "RUN_CALIBRATION_REPORT: $RUN_CALIBRATION_REPORT"
echo "CALIBRATION_REPORT_TUNE: $CALIBRATION_REPORT_TUNE"
echo "REPORT_ONLY  : $REPORT_ONLY"
echo "REPORT_CHECKPOINTS: $REPORT_CHECKPOINTS"
echo "============================================================"

if [[ "$REPORT_ONLY" == "1" ]]; then
    echo
    echo "[Report only] Evidence-first calibration and learnability report"
    REPORT_ARGS=(--config "$CONFIG" --out-dir "$CKPT_DIR" --checkpoints $REPORT_CHECKPOINTS --support-sizes $REPORT_SUPPORT_SIZES --fewshot-seeds "$REPORT_FEWSHOT_SEEDS")
    if [[ "$REPORT_MAX_BATCHES" != "0" ]]; then
        REPORT_ARGS+=(--max-batches "$REPORT_MAX_BATCHES")
    fi
    if [[ "$REPORT_SKIP_HPARAM_TUNING" == "1" ]]; then
        REPORT_ARGS+=(--skip-hparam-tuning)
    fi
    python scripts/report_program_calibration.py "${REPORT_ARGS[@]}"
    echo
    echo "Finished report-only job: $(date)"
    exit 0
fi

echo
echo "[Step 0/7] Config validation"
python scripts/validate_configs.py --config "$CONFIG" --ssl-config "$SSL_CONFIG"

echo
echo "[Step 1/7] Labeler unit tests (deterministic; cheap)"
python -m unittest tests.test_label_generator -v 2>&1

echo
echo "[Step 2/7] Cache / calibration build"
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

if [[ "$CLEAN_RUN" == "1" ]]; then
    echo "CLEAN_RUN=1 -> removing v5 pose action-token cache so it is rebuilt from train split."
    rm -rf "$ACTION_TOKEN_CACHE"
fi

echo
echo "[Step 3/7] Program-intent metadata/model preflight"
if [[ "$RUN_DIAGNOSTICS" == "1" ]]; then
    if [[ "$RUN_PROGRAM_PREFLIGHT" == "1" ]]; then
        echo "Running program_intent_v5 pose-token label audit + one-batch overfit gate."
        python scripts/preflight_program_intent.py \
            --config "$CONFIG" \
            --batch-size 4 \
            --steps "$PROGRAM_PREFLIGHT_STEPS" \
            --num-workers 0 \
            --out "$CKPT_DIR/program_preflight.json"
    fi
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
        echo "Running legacy calibrated-context wiring preflight."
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
    echo "RUN_DIAGNOSTICS=0 — skipping program preflight diagnostics."
fi

echo
echo "[Step 4/7] Optional SSL pretraining"
if [[ "$RUN_SSL" == "auto" ]]; then
    if [[ -f "$SSL_FINAL" ]]; then
        echo "RUN_SSL=auto and SSL checkpoint exists at $SSL_FINAL — using it as warm start."
        export EMG_PRETRAIN_ENCODER="$SSL_FINAL"
    else
        echo "RUN_SSL=auto and no SSL checkpoint exists — running SSL pretraining first."
        torchrun --standalone --nproc_per_node="$GPU_COUNT" scripts/pretrain_ssl.py --config "$SSL_CONFIG"
        if [[ -f "$SSL_FINAL" ]]; then
            export EMG_PRETRAIN_ENCODER="$SSL_FINAL"
        else
            echo "[WARN] SSL finished but $SSL_FINAL was not found; supervised training will start from scratch."
        fi
    fi
elif [[ "$RUN_SSL" == "1" ]]; then
    if [[ -f "$SSL_FINAL" && "$FORCE_SSL_RERUN" != "1" ]]; then
        echo "SSL checkpoint already exists at $SSL_FINAL — skipping pretraining."
        echo "Set FORCE_SSL_RERUN=1 to rerun the SSL pass."
        export EMG_PRETRAIN_ENCODER="$SSL_FINAL"
    else
        torchrun --standalone --nproc_per_node="$GPU_COUNT" scripts/pretrain_ssl.py --config "$SSL_CONFIG"
        if [[ -f "$SSL_FINAL" ]]; then
            export EMG_PRETRAIN_ENCODER="$SSL_FINAL"
        fi
    fi
else
    echo "RUN_SSL=0 — skipping SSL pretraining."
fi

echo
echo "[Step 5/7] Main training (program-intent v5 pose-token distillation, optionally warm-started from SSL)"
EXTRA_ARGS=()
if [[ "$CLEAN_RUN" == "1" ]]; then
    echo "CLEAN_RUN=1 -> removing supervised v7 checkpoint/eval artifacts."
    rm -f \
        "$CKPT_DIR/latest.pt" \
        "$CKPT_DIR/best_f1.pt" \
        "$CKPT_DIR/best_zero_shot.pt" \
        "$CKPT_DIR/best_seen.pt" \
        "$CKPT_DIR/best_fewshot_ridge.pt" \
        "$CKPT_DIR/pose_teacher_best.pt" \
        "$CKPT_DIR/history.json" \
        "$CKPT_DIR/eval_results.json" \
        "$CKPT_DIR/program_eval.json" \
        "$CKPT_DIR/program_eval_full.json" \
        "$CKPT_DIR/fewshot_curves.json" \
        "$CKPT_DIR/fewshot_curves_full.json" \
        "$CKPT_DIR/calibration_report.json" \
        "$CKPT_DIR/learnability_report.json" \
        "$CKPT_DIR/paper_tables.json" \
        "$CKPT_DIR/teacher_student_diagnostics.json" \
        "$CKPT_DIR/pose_token_diagnostics.json" \
        "$CKPT_DIR/session_bag_history.json" \
        "$CKPT_DIR/program_diagnosis.json" \
        "$CKPT_DIR/eval_summary.json" \
        "$CKPT_DIR/calibrated_eval.json" \
        "$CKPT_DIR/context_sweep_preflight.json" \
        "$CKPT_DIR/hard_gate_preflight.json" \
        "$CKPT_DIR/eval_held_out_user.json" \
        "$CKPT_DIR/eval_held_out_stage.json" \
        "$CKPT_DIR/eval_held_out_user_stage.json"
fi
if [[ -z "${EMG_PRETRAIN_ENCODER:-}" && -f "$SSL_FINAL" && "$RUN_SSL" != "0" ]]; then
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
echo "[Step 6/7] Best-checkpoint program-intent evaluation (all held-out splits)"
if [[ -f "$BEST_CKPT" ]]; then
    EVAL_OUT="$CKPT_DIR/program_eval.json"
    if [[ "$FINAL_EVAL_MAX_BATCHES" == "0" ]]; then
        EVAL_OUT="$CKPT_DIR/program_eval_full.json"
    fi
    EVAL_ARGS=(--config "$CONFIG" --checkpoint "$BEST_CKPT" --out "$EVAL_OUT" --support-sizes $CALIBRATED_SUPPORT_SIZES)
    if [[ "$FINAL_EVAL_MAX_BATCHES" != "0" ]]; then
        EVAL_ARGS+=(--max-batches "$FINAL_EVAL_MAX_BATCHES")
    fi
    python scripts/evaluate_program_intent.py "${EVAL_ARGS[@]}"
else
    echo "[WARN] Best checkpoint not found at $BEST_CKPT — skipping evaluation."
fi

echo
echo "[Step 7/7] Evidence-first calibration and learnability report"
if [[ "$RUN_CALIBRATION_REPORT" == "1" && -f "$BEST_CKPT" ]]; then
    REPORT_ARGS=(--config "$CONFIG" --out-dir "$CKPT_DIR" --support-sizes $CALIBRATED_SUPPORT_SIZES)
    if [[ "$FINAL_EVAL_MAX_BATCHES" != "0" ]]; then
        REPORT_ARGS+=(--max-batches "$FINAL_EVAL_MAX_BATCHES")
    fi
    if [[ "$CALIBRATION_REPORT_TUNE" == "0" ]]; then
        REPORT_ARGS+=(--skip-hparam-tuning)
    fi
    python scripts/report_program_calibration.py "${REPORT_ARGS[@]}"
else
    echo "[WARN] Calibration report skipped. Set RUN_CALIBRATION_REPORT=1 and ensure $BEST_CKPT exists."
fi

echo
echo "Finished: $(date)"
