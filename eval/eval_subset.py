"""Metric evaluation over an inference output directory / 对推理输出目录做指标评估.

Expects the layout produced by src/infer.py:
    <data_dir>/{raw_pics, mask_pics, inpaint_pics}/

All metrics are computed inside the repaint region only (use_mask=True), which is the
only fair comparison target: the rest of the image is copied verbatim by construction.
所有指标仅在重绘区域内计算（use_mask=True）——图像其余部分本就是原样复制的。

Results are merged incrementally into --save_json, so the cheap CPU metrics can run
while a GPU is still busy and the GPU metrics can be appended afterwards.
结果以增量方式合并进 --save_json，因此 CPU 指标可与 GPU 推理并行，GPU 指标随后补跑。

Usage / 用法:
    python eval/eval_subset.py --data_dir outputs/samples \
        --save_json outputs/samples/metrics.json \
        --metrics psnr,ssim,delta_e,edge,ocr          # CPU group
    python eval/eval_subset.py --data_dir outputs/samples \
        --save_json outputs/samples/metrics.json \
        --metrics lpips,fid                           # GPU group, merged in
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def run_metric(name, data_dir):
    if name == 'psnr':
        from metrics.compute_psnr import compute_psnr
        r = compute_psnr(data_dir, use_mask=True)
        return {'psnr': r['mean']}, ('psnr', r)
    if name == 'ssim':
        from metrics.compute_ssim import compute_ssim
        r = compute_ssim(data_dir, use_mask=True)
        return {'ssim': r['mean']}, ('ssim', r)
    if name == 'delta_e':
        from metrics.compute_delta_e import compute_delta_e
        r = compute_delta_e(data_dir, use_mask=True)
        return {'delta_e_mean': r['mean'], 'delta_e_median': r['median'],
                'delta_e_p90': r['p90'], 'delta_e_pct_below_5': r['pct_pixels_below_5']}, ('delta_e', r)
    if name == 'edge':
        from metrics.compute_edge_iou import compute_edge_iou
        r = compute_edge_iou(data_dir, use_mask=True)
        return {'edge_iou': r['edge_iou'], 'edge_f1': r['edge_f1']}, ('edge', r)
    if name == 'ocr':
        from metrics.compute_ocr_accuracy import compute_ocr_accuracy
        r = compute_ocr_accuracy(data_dir)
        return {'ocr_accuracy': r['accuracy'], 'ocr_char_acc': r['char_acc'],
                'ocr_ned': r['ned'],
                'ocr_confidence_correct': r['mean_confidence_correct'],
                'ocr_confidence_incorrect': r['mean_confidence_incorrect'],
                'ocr_confidence_gap': r['confidence_gap']}, ('ocr', r)
    if name == 'lpips':
        from metrics.compute_lpips import compute_lpips
        r = compute_lpips(data_dir, use_mask=True, net='alex')
        return {'lpips': r['mean']}, ('lpips', r)
    if name == 'fid':
        from metrics.compute_fid import compute_fid
        r = compute_fid(data_dir, batch_size=16, num_workers=0)
        return {'fid': r['fid']}, ('fid', r)
    raise ValueError(f'unknown metric: {name}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True)
    ap.add_argument('--save_json', required=True)
    ap.add_argument('--metrics', default='psnr,ssim,delta_e,edge,ocr')
    args = ap.parse_args()

    summary, details = {}, {}
    if os.path.exists(args.save_json):
        with open(args.save_json) as f:
            old = json.load(f)
        summary, details = old.get('summary', {}), old.get('details', {})

    for m in args.metrics.split(','):
        m = m.strip()
        print(f'[eval] {m} ...', flush=True)
        s, (k, r) = run_metric(m, args.data_dir)
        summary.update(s)
        details[k] = r
        print(f'[eval] {m} done: {s}', flush=True)

    with open(args.save_json, 'w') as f:
        json.dump({'summary': summary, 'details': details}, f, indent=2, default=float)
    print(f'[saved] {args.save_json}', flush=True)


if __name__ == '__main__':
    main()
