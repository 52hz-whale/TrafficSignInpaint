"""Step 4 -- measured dominant colours + digit orientation / 实测主导色与数字朝向.

Two things are extracted here, both of which the model cannot infer from a label:

  * `color_result`: per sign type, the 2-3 standard colours (black/white/red/yellow/
    blue) are matched to KMeans cluster centres inside the fitted silhouette, giving
    the colour *as actually observed* under the current illumination. This is what makes
    the appearance prior lighting-aware instead of textbook-coloured.
  * `best_angle` (speed-limit signs only): the ellipse is rectified to a circle and the
    in-plane rotation of the digits is estimated from the minimum-area orientation of
    the digit pixels, so the template can be rotated to match.

此步提取两项标签中不存在的量：`color_result` 为拟合轮廓内 KMeans 聚类中心与该类标准
配色的匹配结果，即当前光照下的实测颜色，使外观先验感知光照而非照搬标准色；
`best_angle`（仅限速类）为椭圆矫正为正圆后由数字像素最小面积朝向估计的面内旋转角。

Samples whose orientation estimate is not unimodal, or that have too few digit pixels,
are dropped.
朝向估计非单峰或数字像素过少的样本将被丢弃。

Usage / 用法:
    python step4_color.py <worker_id> <total_workers> <data_dir>
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"       # OpenMP (NumPy, SciPy)
os.environ["MKL_NUM_THREADS"] = "1"       # Intel MKL (NumPy)
os.environ["OPENBLAS_NUM_THREADS"] = "1"  # OpenBLAS (NumPy)
os.environ["NUMEXPR_NUM_THREADS"] = "1"   # NumExpr

import json
import cv2
import numpy as np
import os, sys


from tools import decode_array_from_json, ellipse_to_circle_by_major_axis, nums_rotate_estimate_by_area, is_unimodal, multi_process
from color_estimate import TYPE_MAP_COLORS, extract_sign_colors


def process(data):
    type_info = json.loads(data['caption'])
    is_triangle = type_info['info'] == ''

    crop_img = decode_array_from_json(data['crop_img'])
    crop_img = cv2.resize(crop_img, (512, 512), interpolation=cv2.INTER_LANCZOS4)

    fitting_mask = np.zeros((512, 512), dtype=np.uint8)
    if is_triangle:
        # 三角形警示，只需要颜色即可
        triange = data['mask_param']
        triange = np.array([[int(round(x)), int(round(y))] for x, y in triange], dtype=np.int32)
        cv2.fillPoly(fitting_mask, [triange], color=255)

        color_result, _ = extract_sign_colors(crop_img, fitting_mask, TYPE_MAP_COLORS['警示'])
        if color_result is None:
            return None
        data['color_result'] = color_result
        return data
    
    # 限速类，还要根据文字矫正方向
    ellipse = data['mask_param']
    cv2.ellipse(fitting_mask, ellipse, color=255, thickness=-1)

    # 椭圆矫正到正圆
    mask_crop_img = crop_img.copy()
    mask_crop_img[fitting_mask == 0] = 0
    circle_img = ellipse_to_circle_by_major_axis(mask_crop_img, ellipse)
    circle_img = cv2.resize(circle_img, (256, 256), interpolation=cv2.INTER_LANCZOS4)

    h, w = circle_img.shape[:2]
    radius = h // 2
    circle_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(circle_mask, (radius, radius), radius, 255, -1)

    # 提取颜色和内部数字
    color_result, nums_positions = extract_sign_colors(circle_img, circle_mask, TYPE_MAP_COLORS[type_info["type"]])
    if color_result is None:
        return None

    # 对内部数字做处理
    if type_info['type'] == '最高限速':
        radius_threshold = radius * 0.75
        open_iterations = 1
    else:
        radius_threshold = radius * 0.65
        open_iterations = 2
    
    nums_positions = np.array([[_[1], -_[0]] for _ in nums_positions if np.sqrt((_[0] - radius)**2 + (_[1] - radius)**2) < radius_threshold])
    if len(nums_positions) < 100:
        return None
    nums_mask = np.zeros((h, w), dtype=np.uint8)
    nums_mask[nums_positions[:, 0], nums_positions[:, 1]] = 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eroded = cv2.morphologyEx(nums_mask, cv2.MORPH_OPEN, kernel, iterations=open_iterations)

    ys, xs = np.where(eroded > 0)
    nums_positions = np.column_stack((ys, xs))
    if len(nums_positions) < 100:
        return None
    
    # 最小矩形求旋转角
    best_angle, scores = nums_rotate_estimate_by_area(nums_positions)
    if best_angle is None or not is_unimodal(scores):
        return None
    
    data['color_result'] = color_result
    data['best_angle'] = best_angle

    return data


if __name__ == '__main__':
    worker_id = int(sys.argv[1])
    total_workers = int(sys.argv[2])
    data_dir = sys.argv[3]

    input_dir = os.path.join(data_dir, 'step3_fit')
    assert os.path.exists(input_dir), input_dir

    output_dir = os.path.join(data_dir, 'step4_color')
    os.makedirs(output_dir, exist_ok=True)

    multi_process(process, input_dir, output_dir, worker_id, total_workers)
