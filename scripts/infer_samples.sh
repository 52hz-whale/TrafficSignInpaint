#!/usr/bin/env bash
# Run the 8 bundled samples with the locked paper protocol, then diff the results
# against samples/reference_outputs/ to confirm the install is bit-exact.
# 以论文锁定协议运行 8 个内置样例，并与 samples/reference_outputs/ 比对，
# 确认本地环境复现结果一致。
#
# Usage / 用法:
#   bash scripts/infer_samples.sh [output_dir]
#
# Environment / 环境变量:
#   TSI_CKPT      checkpoint directory (default: <repo>/weights/full_v2)
#                 权重目录（默认 <repo>/weights/full_v2）
#   CUDA_DEVICE   e.g. cuda:1 (default: cuda:0)
#   PYTHON_BIN    python interpreter to use (default: python)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${1:-$REPO_ROOT/outputs/samples}"
PY="${PYTHON_BIN:-python}"
DEVICE="${CUDA_DEVICE:-cuda:0}"

cd "$REPO_ROOT"

$PY src/infer.py --output_dir "$OUT_DIR" --device "$DEVICE" --overwrite

echo
echo "===== consistency check against samples/reference_outputs/ ====="
$PY scripts/verify_consistency.py \
    --generated "$OUT_DIR/inpaint_pics" \
    --reference "$REPO_ROOT/samples/reference_outputs"
