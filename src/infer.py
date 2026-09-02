"""Inference entry point / 推理入口.

Runs the released `full_v2` model over a preprocessed .jsonl and writes a directory
layout that eval/eval_subset.py consumes directly:

    <output_dir>/
        raw_pics/     ground-truth crop (reconstruction reference)
        mask_pics/    binary repaint mask, 255 = repainted region
        inpaint_pics/ model output

File names follow `{line_idx}.png` for warning signs and `{line_idx}_{value}.png`
for speed-limit signs -- the numeric suffix is what the OCR metric reads as ground
truth, so do not rename the outputs.

文件名遵循 `{line_idx}.png`（警告类）/ `{line_idx}_{数值}.png`（限速类）；数字后缀
即 OCR 指标读取的真值，因此请勿重命名输出。

Examples / 示例
---------------
    # 8 bundled samples, default protocol (gs3.0 / ip1.0 / cn0.75 / 20 steps / UniPC)
    python src/infer.py

    # your own dataset, 4 GPUs in parallel
    for i in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=$i python src/infer.py \
            --data_file data/dataset.jsonl --output_dir outputs/run1 \
            --shard_id $i --num_shards 4 &
    done

    # controllable editing: same scene, a different sign class / number
    python src/infer.py --line_indices 0 --output_dir outputs/edit
"""

import config  # noqa: F401  -- sets HF env vars before transformers/diffusers load

import argparse
import json
import os
import time

import cv2
import numpy as np
import torch
from PIL import Image

from dataset import trafficsign_preprocess
from model import build_inference_pipeline


def case_name(line_idx, prompt_text):
    """`{idx}.png` for warning signs, `{idx}_{value}.png` for speed-limit signs."""
    type_info = json.loads(prompt_text)
    if type_info.get('info'):
        return f'{line_idx}_{type_info["info"]}.png'
    return f'{line_idx}.png'


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data_file', default=config.DATA_FILE,
                   help='Preprocessed .jsonl (default: the bundled 8 samples).')
    p.add_argument('--svg_dir', default=config.SVG_DIR)
    p.add_argument('--output_dir', default=os.path.join(config.PROJECT_ROOT, 'outputs', 'samples'))
    p.add_argument('--unet_weights', default=config.UNET_WEIGHT_FILE)
    p.add_argument('--controlnet_weights', default=config.CONTROLNET_WEIGHT_FILE)

    # Inference protocol. The defaults are the locked protocol of the paper; changing
    # them changes the reported numbers.
    p.add_argument('--guidance_scale', type=float, default=config.INFER_GUIDANCE_SCALE)
    p.add_argument('--ip_adapter_scale', type=float, default=config.INFER_IP_ADAPTER_SCALE)
    p.add_argument('--controlnet_conditioning_scale', type=float, default=config.INFER_CONTROLNET_SCALE)
    p.add_argument('--num_inference_steps', type=int, default=config.INFER_NUM_STEPS)
    p.add_argument('--scheduler', default=config.INFER_SCHEDULER, choices=['unipc', 'dpm++', 'pndm'])
    p.add_argument('--seed', type=int, default=config.INFER_SEED)

    p.add_argument('--device', default='cuda:0')
    p.add_argument('--line_indices', type=int, nargs='+', default=None,
                   help='Only run these 0-based line numbers of the .jsonl.')
    p.add_argument('--limit', type=int, default=None, help='Only run the first N lines.')
    p.add_argument('--shard_id', type=int, default=0)
    p.add_argument('--num_shards', type=int, default=1)
    p.add_argument('--overwrite', action='store_true',
                   help='Recompute cases whose output already exists (default: skip).')
    return p.parse_args()


def main():
    args = parse_args()
    config.check_digit_font()

    for missing in (f for f in (args.unet_weights, args.controlnet_weights) if not os.path.exists(f)):
        raise FileNotFoundError(
            f'Weight file not found: {missing}\n'
            'Run scripts/download_weights.sh first, or point --unet_weights / '
            '--controlnet_weights (or $TSI_CKPT) at your checkpoint directory.')

    raw_dir = os.path.join(args.output_dir, 'raw_pics')
    mask_dir = os.path.join(args.output_dir, 'mask_pics')
    inpaint_dir = os.path.join(args.output_dir, 'inpaint_pics')
    for d in (raw_dir, mask_dir, inpaint_dir):
        os.makedirs(d, exist_ok=True)

    # Select the lines to process before touching the GPU.
    wanted = set(args.line_indices) if args.line_indices is not None else None
    selected = []
    with open(args.data_file) as f:
        for line_idx, line in enumerate(f):
            if wanted is not None and line_idx not in wanted:
                continue
            selected.append((line_idx, line))
            if wanted is None and args.limit is not None and len(selected) >= args.limit:
                break
    # Shard after selecting, so --limit means the same set regardless of shard count.
    todo = [item for i, item in enumerate(selected) if i % args.num_shards == args.shard_id]

    print(f'[infer] {len(todo)} case(s) | shard {args.shard_id}/{args.num_shards}\n'
          f'[infer] protocol: gs={args.guidance_scale} ip={args.ip_adapter_scale} '
          f'cn={args.controlnet_conditioning_scale} steps={args.num_inference_steps} '
          f'scheduler={args.scheduler} seed={args.seed}', flush=True)

    pipeline = build_inference_pipeline(
        unet_weight_file=args.unet_weights,
        controlnet_weight_file=args.controlnet_weights,
        scheduler_name=args.scheduler,
        ip_adapter_scale=args.ip_adapter_scale,
        device=args.device,
    )

    t_all = time.time()
    n_done = 0
    for i, (line_idx, line) in enumerate(todo):
        predata = trafficsign_preprocess(line_idx, line, args.svg_dir)
        name = case_name(line_idx, predata['text'])
        out_file = os.path.join(inpaint_dir, name)
        if os.path.exists(out_file) and not args.overwrite:
            print(f'  [{i + 1}/{len(todo)}] {name}  (exists, skipped)', flush=True)
            continue

        t0 = time.time()
        # A fixed seed per run makes results bit-reproducible on identical hardware.
        generator = torch.Generator(device=args.device).manual_seed(args.seed)
        result = pipeline(
            prompt=predata['text'],
            image=Image.fromarray(predata['raw_img'], mode='RGB'),
            mask_image=Image.fromarray(predata['inpaint_mask_img'], mode='L'),
            control_image=Image.fromarray(predata['controlnet_img'], mode='RGB'),
            ip_adapter_image=Image.fromarray(predata['ip_adapter_img'], mode='RGB'),
            guidance_scale=args.guidance_scale,
            controlnet_conditioning_scale=args.controlnet_conditioning_scale,
            num_inference_steps=args.num_inference_steps,
            generator=generator,
        ).images[0]

        raw_bgr = cv2.cvtColor(predata['raw_img'], cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(raw_dir, name), raw_bgr)
        # The binary mask itself, not a masked preview: eval/metrics/* treat every
        # non-zero pixel of mask_pics as belonging to the repaint region.
        cv2.imwrite(os.path.join(mask_dir, name), predata['inpaint_mask_img'])
        cv2.imwrite(out_file, cv2.cvtColor(np.array(result, dtype=np.uint8), cv2.COLOR_RGB2BGR))

        n_done += 1
        print(f'  [{i + 1}/{len(todo)}] {name}  ({time.time() - t0:.1f}s)', flush=True)

    total = time.time() - t_all
    print(f'[infer] done: {n_done} generated, {total:.1f}s total'
          + (f', {total / n_done:.2f}s/case' if n_done else '')
          + f'\n[infer] results in {args.output_dir}', flush=True)
    if torch.cuda.is_available():
        # Pass the device explicitly: max_memory_allocated() defaults to the current
        # device, which is cuda:0 and would report 0.00 GB for --device cuda:N.
        peak = torch.cuda.max_memory_allocated(device=args.device) / 1024 ** 3
        print(f'[infer] peak GPU memory: {peak:.2f} GB', flush=True)


if __name__ == '__main__':
    main()
