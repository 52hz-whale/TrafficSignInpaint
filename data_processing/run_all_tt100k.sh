#!/bin/bash
# End-to-end preprocessing of TT100K-2021 into the training/inference .jsonl.
# 将 TT100K-2021 端到端处理为训练/推理所用的 .jsonl。
#
# Usage / 用法:
#   bash run_all_tt100k.sh <tt100k_root> <output_dir>
#
#   tt100k_root  directory holding annotations_all.json and the train/test/other
#                image folders (as shipped by the official TT100K-2021 release)
#   output_dir   where step0_input/ ... step5_final/ will be created
#
# Prerequisites / 前置条件:
#   export SAM2_CHECKPOINT=/path/to/sam2.1_hiera_large.pt
#   export PYTHONPATH=/path/to/sam2            # SAM 2 source checkout
#   # optional: export HF_HOME=/path/to/hf_cache
#
# Tune the worker counts for your machine: CPU-bound steps (1, 3, 4) scale with
# cores, the SAM 2 step (2) with GPU memory.
# 请按机器规格调整 worker 数：CPU 密集步骤（1、3、4）随核数扩展，SAM 2 步骤（2）
# 受显存限制。
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <tt100k_root> <output_dir>"
    exit 1
fi

TT100K_ROOT="$1"
OUT_DIR="$2"
CPU_WORKERS="${CPU_WORKERS:-32}"
GPU_WORKERS="${GPU_WORKERS:-8}"
PY="${PYTHON_BIN:-python}"

cd "$(dirname "$0")"

echo "===== step0: annotations -> flat input.jsonl ====="
$PY step0_format_input.py "$TT100K_ROOT/annotations_all.json" "$OUT_DIR"

echo "===== step1: random square crop around each bbox ====="
bash run_parallel.sh step1_crop.py "$OUT_DIR" "$CPU_WORKERS"

echo "===== step2: SAM 2 segmentation (box prompt) ====="
bash run_parallel.sh step2_sam.py "$OUT_DIR" "$GPU_WORKERS"

echo "===== step3: geometric fitting (triangle / ellipse) ====="
bash run_parallel.sh step3_fit.py "$OUT_DIR" "$CPU_WORKERS"

echo "===== step4: dominant-colour estimation + digit orientation ====="
bash run_parallel.sh step4_color.py "$OUT_DIR" "$CPU_WORKERS"

echo "===== step5: merge, shuffle, precompute prompt embeddings ====="
$PY step5_concat_and_embedding.py "$OUT_DIR"

echo
echo "Done. Final artefacts:"
echo "  $OUT_DIR/step5_final/dataset.jsonl"
echo "  $OUT_DIR/step5_final/text_2_embedding.pkl"
echo
echo "Inspect a random sample of the result with:"
echo "  $PY visualize_dataset.py $OUT_DIR/step5_final/dataset.jsonl ../svg ./vis_out"
