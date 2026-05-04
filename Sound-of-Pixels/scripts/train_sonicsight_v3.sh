#!/bin/bash
# =============================================================================
# SonicSight v3 Training Script — Redesigned Architecture
# Three-phase curriculum: Phase1(1-30) Phase2(31-65) Phase3(66-100)
# =============================================================================

HOME_DIR="/home/jaafer.mahfoud"
REPO_DIR="$HOME_DIR/Sound-of-Pixels-Fixed/Sound-of-Pixels"
DATA_DIR="$HOME_DIR/data/joint"
CKPT_DIR="$HOME_DIR/ckpt/sonicsight_v3"
LOG_DIR="$HOME_DIR/logs"

mkdir -p "$CKPT_DIR" "$LOG_DIR"

if [ ! -f "$DATA_DIR/train.csv" ]; then
    echo "ERROR: $DATA_DIR/train.csv not found."
    exit 1
fi

echo "============================================================"
echo "  SonicSight v3 — Full Architecture Redesign"
echo "  GPU:   $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "  Start: $(date)"
echo "============================================================"

cd "$REPO_DIR" || { echo "ERROR: repo not found"; exit 1; }

python main_v3.py \
    --mode              train \
    --id                SonicSight-v3 \
    --list_train        "$DATA_DIR/train.csv" \
    --list_val          "$DATA_DIR/val.csv" \
    \
    --arch_frame        resnet18dilated \
    --num_channels      32 \
    --num_frames        5 \
    --stride_frames     1 \
    \
    --audLen            96000 \
    --audRate           16000 \
    --stft_frame        1022 \
    --stft_hop          256 \
    --log_freq          1 \
    \
    --num_mix           2 \
    --loss              cirm \
    \
    --num_epoch         100 \
    --lr_frame          1e-4 \
    --lr_sound          1e-3 \
    --lr_synthesizer    5e-4 \
    --lr_mouth          1e-3 \
    --batch_size_per_gpu 24 \
    --workers           8 \
    \
    --num_gpus          1 \
    --ckpt              "$CKPT_DIR" \
    --disp_iter         20 \
    --eval_epoch        1 \
    --num_val           256 \
    \
    --curriculum        1 \
    --phase1_end        30 \
    --phase2_end        65 \
    --domain_loss_start 1.0 \
    --domain_loss_end   0.0

echo "============================================================"
echo "  Done: $(date)"
echo "============================================================"
