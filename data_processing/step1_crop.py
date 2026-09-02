"""Step 1 -- random square crop around each sign / 围绕标志随机方形裁剪.

The crop side is 3x the longer bbox edge and the position is randomised subject to a
half-bbox margin, so the sign never sits at a fixed place in the frame -- otherwise the
model would learn the crop geometry instead of the sign.

裁剪边长为 bbox 长边的 3 倍，位置在保证半个 bbox 边距的前提下随机，避免标志固定居中
——否则模型会去学习裁剪几何而非标志本身。

The crop is stored zlib-compressed and base64-encoded inside the .jsonl, which keeps
every stage of the pipeline a pure jsonl -> jsonl transform.
裁剪图以 zlib 压缩 + base64 编码内嵌于 .jsonl，使每一步都是纯 jsonl -> jsonl 变换。

Usage / 用法:
    python step1_crop.py <worker_id> <total_workers> <data_dir>
"""

import numpy as np
import cv2
import os
import random
import sys


from tools import encode_array_to_json, downloadImage
from tools import multi_process


def random_crop_around_bbox(img_cv2, bbox):
    """
    基于识别框从原图上随机裁剪一个正方形区域，边长为识别框长边的3倍。
    识别框距离裁剪边界至少半个识别框长度，超出原图部分补0。

    Args:
        img_cv2 : cv2.imread(image_path)
        bbox: dict, 格式如:
            {'xmin': 1580.0, 'ymin': 758.667, 'xmax': 1638.6667, 'ymax': 818.6667}

    Returns:
        crop_box: dict, 裁剪框在原图上的坐标
            {'xmin': int, 'ymin': int, 'xmax': int, 'ymax': int}
        bbox_in_crop: dict, 识别框在裁剪图上的坐标
            {'xmin': int, 'ymin': int, 'xmax': int, 'ymax': int}
        crop_img: np.ndarray, 裁剪后的图片 (crop_size x crop_size x C)
    """

    img_h, img_w = img_cv2.shape[:2]

    xmin, ymin = bbox['xmin'], bbox['ymin']
    xmax, ymax = bbox['xmax'], bbox['ymax']

    bbox_w = xmax - xmin
    bbox_h = ymax - ymin
    longer_side = max(bbox_w, bbox_h)

    crop_size = int(round(3 * longer_side))
    margin = 0.5 * longer_side

    # 裁剪框左上角的合法范围，保证识别框在内部且距边界至少 margin
    # 约束: crop_x <= xmin - margin  且  crop_x + crop_size >= xmax + margin
    crop_x_lo = xmax + margin - crop_size
    crop_x_hi = xmin - margin
    crop_y_lo = ymax + margin - crop_size
    crop_y_hi = ymin - margin

    # 随机采样裁剪框左上角
    crop_x = random.uniform(crop_x_lo, crop_x_hi)
    crop_y = random.uniform(crop_y_lo, crop_y_hi)

    crop_x = int(round(crop_x))
    crop_y = int(round(crop_y))

    # 计算原图上实际可取的像素区域
    src_x1 = max(0, crop_x)
    src_y1 = max(0, crop_y)
    src_x2 = min(img_w, crop_x + crop_size)
    src_y2 = min(img_h, crop_y + crop_size)

    # 对应在输出图上的位置
    dst_x1 = src_x1 - crop_x
    dst_y1 = src_y1 - crop_y
    dst_x2 = dst_x1 + (src_x2 - src_x1)
    dst_y2 = dst_y1 + (src_y2 - src_y1)

    # 创建零填充的输出图
    crop_img = np.zeros((crop_size, crop_size, 3), dtype=img_cv2.dtype)
    crop_img[dst_y1:dst_y2, dst_x1:dst_x2] = img_cv2[src_y1:src_y2, src_x1:src_x2]

    # 裁剪框在原图上的坐标
    crop_box = {
        'xmin': int(round(crop_x)),
        'ymin': int(round(crop_y)),
        'xmax': int(round(crop_x + crop_size)),
        'ymax': int(round(crop_y + crop_size)),
    }

    # 识别框在裁剪图上的坐标
    bbox_in_crop = {
        'xmin': int(round(xmin - crop_x)),
        'ymin': int(round(ymin - crop_y)),
        'xmax': int(round(xmax - crop_x)),
        'ymax': int(round(ymax - crop_y)),
    }

    return crop_box, bbox_in_crop, crop_img


def process(data):
    img_path = data['img_path']
    if img_path.startswith('http'):
        img = downloadImage(img_path)
    else:
        img = cv2.imread(img_path)

    if img is None:
        return None

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    crop_box, bbox_in_crop, crop_img = random_crop_around_bbox(img, data['bbox'])

    data['crop_box'] = crop_box
    data['bbox_in_crop'] = bbox_in_crop
    data['crop_img'] = encode_array_to_json(crop_img)

    return data


if __name__ == '__main__':
    worker_id = int(sys.argv[1])
    total_workers = int(sys.argv[2])
    data_dir = sys.argv[3]

    input_dir = os.path.join(data_dir, 'step0_input')
    assert os.path.exists(input_dir), input_dir

    output_dir = os.path.join(data_dir, 'step1_crop')
    os.makedirs(output_dir, exist_ok=True)

    multi_process(process, input_dir, output_dir, worker_id, total_workers)
