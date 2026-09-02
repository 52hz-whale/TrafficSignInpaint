#!/usr/bin/env bash
# Reproduce the released full_v2 checkpoint: 50k steps on 4x V100-32GB.
# 复现已发布的 full_v2 权重：4x V100-32GB，5 万步。
#
# Usage / 用法:
#   bash scripts/train.sh <dataset.jsonl> <text_2_embedding.pkl> [output_dir]
#
# Both inputs are the products of data_processing/run_all_tt100k.sh (step5_final/).
# 两个输入均为 data_processing/run_all_tt100k.sh 的产物（step5_final/ 下）。
#
# Environment / 环境变量:
#   NUM_GPUS      data-parallel processes (default: 4)
#                 数据并行进程数（默认 4）
#   GPUS          CUDA_VISIBLE_DEVICES value (default: 0,1,2,3)
#   TSI_OFFLINE   set to 1 on a machine without internet access, after the base
#                 weights have been cached
#                 无外网机器上，在基座权重已缓存后设为 1
#
# Effective batch = train_batch_size(1) x gradient_accumulation_steps(4) x NUM_GPUS(4) = 16.
# If you change NUM_GPUS, adjust gradient_accumulation_steps to keep it at 16, otherwise
# the loss schedule no longer matches the paper.
# 有效批大小 = 1 x 4 x 4 = 16。若改变 NUM_GPUS，请同步调整 gradient_accumulation_steps
# 以保持 16，否则损失调度将与论文不一致。
#
# Notes / 说明:
#   * --mixed_precision=fp16 applies to the UNet/ControlNet forward pass only; the VAE
#     is pinned to fp32 inside train.py because the dual physical-consistency losses are
#     computed in decoded pixel space and fp16 quantisation noise there dominates the
#     gradient. Do not "optimise" this away.
#     --mixed_precision=fp16 仅作用于 UNet/ControlNet 前向；train.py 内部将 VAE 固定为
#     fp32，因为物理一致性双损失在解码后的像素空间计算，fp16 量化噪声会淹没其梯度。
#     请勿改动。
#   * NCCL_P2P_DISABLE=1 etc. are only needed on hosts where peer-to-peer / IB is
#     misconfigured; drop them if your interconnect works.
#     NCCL_P2P_DISABLE=1 等仅在 P2P/IB 配置异常的主机上需要，互联正常时可去掉。
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <dataset.jsonl> <text_2_embedding.pkl> [output_dir]"
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_FILE="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
EMBED_FILE="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
OUT_DIR="${3:-$REPO_ROOT/checkpoints/full_v2}"

NUM_GPUS="${NUM_GPUS:-4}"
GPUS="${GPUS:-0,1,2,3}"

cd "$REPO_ROOT/src"

PYTORCH_ALLOC_CONF=expandable_segments:True \
CUDA_VISIBLE_DEVICES="$GPUS" \
accelerate launch --num_processes "$NUM_GPUS" --num_machines 1 --main_process_port 0 \
    train.py \
    --data_file "$DATA_FILE" \
    --embedding_file "$EMBED_FILE" \
    --svg_dir "$REPO_ROOT/svg" \
    --output_dir "$OUT_DIR" \
    --pretrained_model_name_or_path stable-diffusion-v1-5/stable-diffusion-inpainting \
    --controlnet_model_name_or_path lllyasviel/sd-controlnet-canny \
    --mixed_precision fp16 \
    --learning_rate 1e-5 \
    --train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --max_train_steps 50000 \
    --checkpointing_steps 10000 \
    --dataloader_num_workers 0 \
    --color_loss_weight 3e-3 \
    --sobel_loss_weight 3e-3

echo
echo "Checkpoints in $OUT_DIR/checkpoint-*/  (model.safetensors = UNet, model_1.safetensors = ControlNet)"
echo "Run inference with:"
echo "    TSI_CKPT=$OUT_DIR/checkpoint-50000 python src/infer.py"
