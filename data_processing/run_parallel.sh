#!/bin/bash
# Shard one processing step across N worker processes, round-robin over the GPUs.
# 将某一处理步骤切分为 N 个 worker 进程，并按轮询方式分配到各张 GPU。
#
# Usage / 用法:
#   bash run_parallel.sh <python_script> <data_dir> <total_workers>
# Example / 示例:
#   bash run_parallel.sh step1_crop.py ../data/tt100k 32
#
# Override the interpreter with $PYTHON_BIN if `python` is not the right one.
# 若 `python` 不是目标解释器，可用 $PYTHON_BIN 覆盖。

if [ "$#" -lt 3 ]; then
    echo "Usage: $0 <python_script> <data_dir> <total_workers>"
    echo "  e.g. $0 step1_crop.py ../data/tt100k 32"
    exit 1
fi

PYTHON_SCRIPT="$1"
DATA_DIR="$2"
TOTAL_WORKERS="$3"
TOTAL_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)
if [ "$TOTAL_GPUS" -eq 0 ]; then
    echo "WARNING: no NVIDIA GPU detected, falling back to CPU"
    TOTAL_GPUS=1
fi

echo "=========================================="
echo "  data dir:      $DATA_DIR"
echo "  script:        $PYTHON_SCRIPT"
echo "  workers:       $TOTAL_WORKERS"
echo "  visible GPUs:  $TOTAL_GPUS"
echo "=========================================="

# Kill every child process on Ctrl+C / SIGTERM instead of orphaning them.
cleanup() {
    echo ""
    echo "Interrupted, terminating workers..."
    kill $(jobs -p) 2>/dev/null
    wait $(jobs -p) 2>/dev/null
    echo "All workers terminated."
    exit 1
}
trap cleanup SIGINT SIGTERM

for (( i=0; i<$TOTAL_WORKERS; i++ ))
do
    GPU_ID=$((i % TOTAL_GPUS))
    CUDA_VISIBLE_DEVICES=$GPU_ID ${PYTHON_BIN:-python} "$PYTHON_SCRIPT" "$i" "$TOTAL_WORKERS" "$DATA_DIR" &
    # Stagger the launches slightly to avoid an I/O spike.
    sleep 0.2
done

wait
echo "All workers finished."
