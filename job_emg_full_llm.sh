#!/bin/bash
#SBATCH --job-name=emg_full_llm
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:nvidia_h100_nvl:4
#SBATCH --output=logs/emg_full_llm_%j.out
#SBATCH --error=logs/emg_full_llm_%j.err

set -euo pipefail

CONFIG="configs/full_dataset.yaml"
DATA_DIR="data/emg2pose_data"
METADATA_CSV="data/emg2pose/metadata.csv"
LABELS_FILE="data/labels_full.json"
CKPT_DIR="checkpoints/full_dataset"

# ── Setup ─────────────────────────────────────────────────────────────────────

source ~/miniforge3/etc/profile.d/conda.sh
conda activate emg_intent

cd $SLURM_SUBMIT_DIR
mkdir -p logs "$CKPT_DIR"

echo "=========================================="
echo "Job ID     : $SLURM_JOB_ID"
echo "Node       : $SLURMD_NODENAME"
echo "Start time : $(date)"
echo "Config     : $CONFIG"
echo "GPUs       :"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo "=========================================="

# Verify dataset and metadata are in place
N_HDF5=$(ls "$DATA_DIR"/*.hdf5 2>/dev/null | wc -l || echo 0)
echo ""
echo "Dataset : $N_HDF5 HDF5 files in $DATA_DIR"
if [ "$N_HDF5" -eq 0 ]; then
    echo "[ERROR] No HDF5 files found in $DATA_DIR"
    echo "Run extraction first:  tar xf data/emg2pose_data.tar --strip-components=1 -C data/emg2pose_data/"
    exit 1
fi
if [ ! -f "$METADATA_CSV" ]; then
    echo "[ERROR] metadata.csv not found: $METADATA_CSV"
    exit 1
fi

# ── Step 1: Generate labels ───────────────────────────────────────────────────
echo ""
echo "[1/3] Generating adaptive labels ..."

N_LABELS=0
if [ -f "$LABELS_FILE" ]; then
    # Count entries in the JSON (lines starting with a key pattern)
    N_LABELS=$(python3 -c "import json; d=json.load(open('$LABELS_FILE')); print(len(d))" 2>/dev/null || echo 0)
fi

# Require at least 1 million labelled windows to consider generation complete.
# (Full adaptive run on 25K sessions at 0.5s stride ≈ 2–4 million windows.)
MIN_LABELS=1000000

if [ "$N_LABELS" -ge "$MIN_LABELS" ]; then
    echo "  Labels file exists with $N_LABELS entries — skipping generation."
    echo "  Delete $LABELS_FILE and rerun to regenerate."
else
    echo "  Labels file has $N_LABELS entries (need >= $MIN_LABELS). Running generation ..."
    python scripts/generate_labels.py --config "$CONFIG" --force
fi

# ── Step 2: Train (4× H100 via torchrun DDP) ──────────────────────────────────
echo ""
echo "[2/3] Training with torchrun (4 GPUs) ..."

RESUME_CKPT="$CKPT_DIR/latest.pt"
TRAIN_CMD="torchrun --nproc_per_node=4 --nnodes=1 scripts/train.py --config $CONFIG"

if [ -f "$RESUME_CKPT" ]; then
    echo "  Found existing checkpoint: $RESUME_CKPT — resuming training."
    TRAIN_CMD="$TRAIN_CMD --resume $RESUME_CKPT"
else
    echo "  No checkpoint found — starting fresh."
fi

$TRAIN_CMD

# ── Step 3: Evaluate ──────────────────────────────────────────────────────────
echo ""
echo "[3/3] Evaluating best checkpoint ..."

BEST_CKPT="$CKPT_DIR/best_llm.pt"

if [ ! -f "$BEST_CKPT" ]; then
    echo "  [WARNING] best_llm.pt not found, trying latest.pt ..."
    BEST_CKPT="$RESUME_CKPT"
fi

if [ ! -f "$BEST_CKPT" ]; then
    echo "  [ERROR] No checkpoint available for evaluation."
    exit 1
fi

python scripts/evaluate.py \
    --config "$CONFIG" \
    --checkpoint "$BEST_CKPT" \
    --full-report

echo ""
echo "=========================================="
echo "Done: $(date)"
echo "Results: $CKPT_DIR/eval_results.json"
echo "Predictions: $CKPT_DIR/predictions_*.csv"
echo "=========================================="
