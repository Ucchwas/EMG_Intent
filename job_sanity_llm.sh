#!/bin/bash
#SBATCH --job-name=sanity_llm
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --output=logs/sanity_llm_%j.out
#SBATCH --error=logs/sanity_llm_%j.err

# ── Setup ────────────────────────────────────────────────────────────────────
set -euo pipefail

CONFIG="configs/sanity_llm.yaml"

# Activate conda environment (adjust env name if different)
source ~/miniforge3/etc/profile.d/conda.sh
conda activate emg_intent

# Move to project root (adjust path to where you upload the project)
cd $SLURM_SUBMIT_DIR

mkdir -p logs checkpoints/sanity_llm

echo "=========================================="
echo "Job ID     : $SLURM_JOB_ID"
echo "Node       : $SLURMD_NODENAME"
echo "Start time : $(date)"
echo "Config     : $CONFIG"
echo "=========================================="

# ── Step 1: Generate labels ───────────────────────────────────────────────────
echo "[1/3] Generating labels..."
python scripts/generate_labels.py --config $CONFIG --force

# ── Step 2: Train ─────────────────────────────────────────────────────────────
echo "[2/3] Training..."
python scripts/train.py --config $CONFIG

# ── Step 3: Evaluate ──────────────────────────────────────────────────────────
echo "[3/3] Evaluating..."
python scripts/evaluate.py \
    --config $CONFIG \
    --checkpoint checkpoints/sanity_llm/best_llm.pt \
    --full-report

echo "=========================================="
echo "Done: $(date)"
echo "=========================================="
