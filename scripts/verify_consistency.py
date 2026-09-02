"""Pixel-level diff between two output directories / 两个输出目录的逐像素比对.

Used for two purposes:
本脚本有两个用途:

  1. after installing, check that the bundled samples reproduce
     samples/reference_outputs/ exactly (scripts/infer_samples.sh does this);
     安装后检查内置样例能否精确复现 samples/reference_outputs/
     （scripts/infer_samples.sh 会自动调用）;
  2. when re-running the paper's evaluation set, check that this released code
     reproduces the results reported in the paper.
     重跑论文评测集时，检查本开源代码能否复现论文所报结果。

Diffusion sampling is deterministic given the same seed, so on identical hardware
and library versions the outputs are byte-identical. Different GPU architectures or
cuDNN/PyTorch versions may shift a few least-significant bits; the report therefore
also prints max/mean absolute deviation so a near-miss can be told apart from a real
regression. --tolerance sets the largest per-pixel deviation (0-255) still accepted.

给定相同随机种子，扩散采样是确定性的，因此在相同硬件与库版本下输出应逐字节一致。
不同 GPU 架构或 cuDNN/PyTorch 版本可能造成最低有效位的微小偏移，故报告同时给出
最大/平均绝对偏差，以区分数值抖动与真实回归。--tolerance 为可接受的单像素最大偏差
（0-255 量纲）。

Usage / 用法:
    python scripts/verify_consistency.py \
        --generated outputs/samples/inpaint_pics \
        --reference samples/reference_outputs
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

IMG_EXT = ('.png', '.jpg', '.jpeg')


def list_images(directory):
    return sorted(f for f in os.listdir(directory) if f.lower().endswith(IMG_EXT))


def compare(generated_dir, reference_dir, tolerance, name_map=None):
    """Return (rows, n_identical, n_within_tolerance, n_failed, n_missing)."""
    reference = list_images(reference_dir)
    rows, identical, within, failed, missing = [], 0, 0, 0, 0

    for ref_name in reference:
        gen_name = name_map.get(ref_name, ref_name) if name_map else ref_name
        gen_path = os.path.join(generated_dir, gen_name)
        if not os.path.exists(gen_path):
            rows.append({'name': ref_name, 'status': 'MISSING'})
            missing += 1
            continue

        ref_img = cv2.imread(os.path.join(reference_dir, ref_name))
        gen_img = cv2.imread(gen_path)
        if ref_img.shape != gen_img.shape:
            rows.append({'name': ref_name, 'status': 'SHAPE_MISMATCH',
                         'reference_shape': list(ref_img.shape), 'generated_shape': list(gen_img.shape)})
            failed += 1
            continue

        diff = np.abs(ref_img.astype(np.int16) - gen_img.astype(np.int16))
        max_abs, mean_abs = int(diff.max()), float(diff.mean())
        n_diff_px = int((diff.max(axis=2) > 0).sum())
        if max_abs == 0:
            status = 'IDENTICAL'
            identical += 1
        elif max_abs <= tolerance:
            status = 'WITHIN_TOLERANCE'
            within += 1
        else:
            status = 'MISMATCH'
            failed += 1
        rows.append({'name': ref_name, 'generated': gen_name, 'status': status,
                     'max_abs_diff': max_abs, 'mean_abs_diff': round(mean_abs, 6),
                     'differing_pixels': n_diff_px,
                     'total_pixels': int(ref_img.shape[0] * ref_img.shape[1])})

    return rows, identical, within, failed, missing


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--generated', required=True, help='Directory of freshly generated images.')
    p.add_argument('--reference', required=True, help='Directory of reference images.')
    p.add_argument('--tolerance', type=int, default=0,
                   help='Max accepted per-pixel absolute deviation, 0-255 (default 0 = byte-exact).')
    p.add_argument('--name_map', default=None,
                   help='Optional JSON file mapping reference file name -> generated file name.')
    p.add_argument('--save_json', default=None, help='Write the full report here.')
    args = p.parse_args()

    name_map = json.load(open(args.name_map)) if args.name_map else None
    rows, identical, within, failed, missing = compare(
        args.generated, args.reference, args.tolerance, name_map)

    width = max((len(r['name']) for r in rows), default=4)
    for r in rows:
        if r['status'] in ('MISSING', 'SHAPE_MISMATCH'):
            print(f'  {r["name"]:<{width}}  {r["status"]}')
        else:
            print(f'  {r["name"]:<{width}}  {r["status"]:<16} '
                  f'max={r["max_abs_diff"]:<4} mean={r["mean_abs_diff"]:.6f} '
                  f'diff_px={r["differing_pixels"]}/{r["total_pixels"]}')

    total = len(rows)
    print(f'\n{total} case(s): {identical} identical, {within} within tolerance '
          f'(<= {args.tolerance}), {failed} mismatched, {missing} missing')

    if args.save_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
        with open(args.save_json, 'w') as f:
            json.dump({'generated': os.path.abspath(args.generated),
                       'reference': os.path.abspath(args.reference),
                       'tolerance': args.tolerance,
                       'summary': {'total': total, 'identical': identical,
                                   'within_tolerance': within, 'mismatched': failed,
                                   'missing': missing},
                       'details': rows}, f, ensure_ascii=False, indent=2)
        print(f'report -> {args.save_json}')

    if failed or missing:
        print('FAILED: outputs do not match the reference.')
        sys.exit(1)
    print('PASSED: outputs match the reference.')


if __name__ == '__main__':
    main()
