#!/usr/bin/env bash
# Fetch the released full_v2 checkpoint into weights/full_v2/.
# 将已发布的 full_v2 权重下载到 weights/full_v2/。
#
# Usage / 用法:
#   bash scripts/download_weights.sh
#
# Environment / 环境变量:
#   TSI_WEIGHTS_REPO   Hugging Face repo id holding the checkpoint
#                      存放权重的 Hugging Face 仓库 id
#   TSI_WEIGHTS_DIR    destination directory (default: <repo>/weights/full_v2)
#                      目标目录（默认 <repo>/weights/full_v2）
#   HF_ENDPOINT        set to https://hf-mirror.com if hf.co is unreachable
#                      若无法访问 hf.co，可设为 https://hf-mirror.com
#
# The checkpoint is two fp32 safetensors files, ~5.0 GB in total:
# 权重为两个 fp32 safetensors 文件，合计约 5.0 GB:
#   model.safetensors     3.53 GB  fine-tuned UNet        微调后的 UNet
#   model_1.safetensors   1.45 GB  fine-tuned ControlNet  微调后的 ControlNet
#
# The base weights (SD-1.5-inpainting, IP-Adapter, sd-controlnet-canny) are pulled
# automatically from the Hub on first run and are NOT part of this download.
# 基座权重（SD-1.5-inpainting、IP-Adapter、sd-controlnet-canny）首次运行时自动从
# Hub 拉取，不包含在本次下载中。
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WEIGHTS_REPO="${TSI_WEIGHTS_REPO:-<your-hf-username>/TrafficSignInpaint-full-v2}"
DEST="${TSI_WEIGHTS_DIR:-$REPO_ROOT/weights/full_v2}"

case "$WEIGHTS_REPO" in
    *'<'*)
        cat >&2 <<'MSG'
The weight repository id has not been configured yet.
权重仓库 id 尚未配置。

Either edit WEIGHTS_REPO in this script, or run:
请编辑本脚本中的 WEIGHTS_REPO，或执行:

    TSI_WEIGHTS_REPO=<user>/<repo> bash scripts/download_weights.sh

If you already have the checkpoint on disk, skip this script entirely and point
inference at it instead:
若权重已在本地，可跳过本脚本，直接指定路径:

    TSI_CKPT=/path/to/checkpoint-50000 python src/infer.py
MSG
        exit 1
        ;;
esac

if ! command -v hf >/dev/null 2>&1 && ! command -v huggingface-cli >/dev/null 2>&1; then
    echo "huggingface_hub CLI not found. Install it with: pip install 'huggingface_hub[cli]'" >&2
    exit 1
fi
HF_CLI="$(command -v hf || command -v huggingface-cli)"

mkdir -p "$DEST"
echo "[weights] repo   : $WEIGHTS_REPO"
echo "[weights] dest   : $DEST"
echo "[weights] ~5.0 GB, this will take a while."

"$HF_CLI" download "$WEIGHTS_REPO" \
    model.safetensors model_1.safetensors \
    --local-dir "$DEST"

echo
ls -lh "$DEST"
echo
echo "Done. Run the bundled samples with:"
echo "运行内置样例:"
echo "    bash scripts/infer_samples.sh"
