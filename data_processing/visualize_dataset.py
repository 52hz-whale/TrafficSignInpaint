"""从处理好的 dataset.jsonl 随机抽样, 生成六联可视化拼图供人工检查。

每行一个样本, 6 列:
  原图 raw | 矩形重绘mask(红色叠加) | 精确形状mask(红色叠加) | masked输入 | ip_adapter参考图 | controlnet条件图

用法:
    python visualize_dataset.py <dataset.jsonl> <svg_dir> <out_dir> [--num 12] [--seed 42]
"""
import os
import sys
import json
import random
import argparse

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from dataset import trafficsign_preprocess  # noqa: E402

# 中文类别 -> 英文标题 (cv2.putText 不支持 CJK)
TYPE_EN = {
    '最高限速': 'max_speed', '最低限速': 'min_speed', '解除限速': 'end_speed',
    '连续弯路': 'winding_road', '两侧变窄': 'narrow_both', '上陡坡': 'steep_up',
    '事故易发地段': 'accident_prone', '铁路道口（无人看守）': 'railway_unmanned',
    '铁路道口（有人看守）': 'railway_manned', '下陡坡': 'steep_down',
    '向右急弯路': 'sharp_right', '向左急弯路': 'sharp_left', '易滑': 'slippery',
    '右侧变窄': 'narrow_right', '右侧合流标志三角': 'merge_right', '注意村庄': 'village',
    '注意儿童': 'children', '注意横风': 'crosswind', '注意落石（右侧）': 'falling_rocks_r',
    '注意落石（左侧）': 'falling_rocks_l', '左侧变窄': 'narrow_left', '左侧合流标志三角': 'merge_left',
}


def overlay_mask(img_rgb, mask, color=(255, 0, 0), alpha=0.5):
    """把二值 mask 以半透明颜色叠加到图上。"""
    out = img_rgb.copy()
    layer = np.zeros_like(out)
    layer[mask > 127] = color
    idx = mask > 127
    out[idx] = (out[idx] * (1 - alpha) + layer[idx] * alpha).astype(np.uint8)
    return out


def put_title(img, text, max_width):
    """在图顶部加标题栏。"""
    bar = np.zeros((28, img.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, text, (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('jsonl')
    parser.add_argument('svg_dir')
    parser.add_argument('out_dir')
    parser.add_argument('--num', type=int, default=12)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cols_per_row', type=int, default=4, help='每张大拼图放几个样本行')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 索引全部行, 随机抽样 (限速/警告尽量各半)
    with open(args.jsonl) as f:
        lines = f.readlines()
    rng = random.Random(args.seed)
    idx_limit = [i for i, l in enumerate(lines) if '限速' in json.loads(json.loads(l)['caption'])['type']]
    idx_warn = [i for i, l in enumerate(lines) if '限速' not in json.loads(json.loads(l)['caption'])['type']]
    n_limit = min(args.num // 2, len(idx_limit))
    n_warn = min(args.num - n_limit, len(idx_warn))
    picked = rng.sample(idx_limit, n_limit) + rng.sample(idx_warn, n_warn)
    rng.shuffle(picked)
    print(f'总样本 {len(lines)} (限速 {len(idx_limit)} / 警告 {len(idx_warn)}), 抽取 {len(picked)} 个')

    tile = 256  # 每格显示尺寸
    rows = []
    for out_i, line_idx in enumerate(picked):
        predata = trafficsign_preprocess(line_idx, lines[line_idx], args.svg_dir)
        type_info = json.loads(predata['text'])
        en = TYPE_EN.get(type_info['type'], 'unknown')
        info = type_info.get('info', '')
        title = f"#{line_idx} {en} {info}".strip()

        raw = predata['raw_img']
        rect_ov = overlay_mask(raw, predata['inpaint_mask_img'])
        shape_ov = overlay_mask(raw, predata['shape_mask_img'], color=(0, 255, 0))
        masked = raw.copy()
        masked[predata['inpaint_mask_img'] > 127] = 128
        ip = predata['ip_adapter_img']
        cn = predata['controlnet_img']

        cells = [raw, rect_ov, shape_ov, masked, ip, cn]
        cells = [cv2.resize(c, (tile, tile), interpolation=cv2.INTER_NEAREST) for c in cells]
        labels = ['raw', 'rect_mask', 'shape_mask', 'masked_in', 'ip_adapter', 'controlnet']
        row = np.hstack([put_title(c, l, tile) for c, l in zip(cells, labels)])
        # 样本标题放最左
        row = put_title(row, title, row.shape[1])
        rows.append(row)

        if len(rows) == args.cols_per_row or out_i == len(picked) - 1:
            grid = np.vstack(rows)
            out_path = os.path.join(args.out_dir, f'vis_{out_i // args.cols_per_row:02d}.png')
            cv2.imwrite(out_path, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
            print(f'[saved] {out_path} ({len(rows)} 样本)')
            rows = []

    print('Done.')


if __name__ == '__main__':
    main()
