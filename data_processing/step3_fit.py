"""Step 3 -- fit an analytic shape to the SAM 2 mask / 用解析形状拟合 SAM 2 掩码.

Warning signs are fitted with a triangle recovered from Hough line intersections;
prohibitory / mandatory signs with `cv2.fitEllipse`. The fit is the geometry prior:
three vertices, or (centre, axes, angle), fully describe how perspective projected the
sign into this image.

警告类用霍夫直线交点还原三角形，禁令/指示类用 cv2.fitEllipse 拟合椭圆。拟合结果即
几何先验：三顶点或（中心、长短轴、倾角）完整描述了透视投影的结果。

Samples whose fit does not agree with the mask (IoU < 0.90 for triangles, < 0.93 for
ellipses) are dropped rather than kept with a wrong prior -- a wrong geometry prior is
worse than one sample less.
拟合与掩码不一致的样本（三角形 IoU < 0.90、椭圆 < 0.93）直接丢弃：错误的几何先验比
少一个样本更糟。

Usage / 用法:
    python step3_fit.py <worker_id> <total_workers> <data_dir>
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


from tools import decode_array_from_json, find_all_triangles_from_houghlines, iou_two_mask, multi_process


def process(data):
    type_info = json.loads(data['caption'])
    is_triangle = type_info['info'] == ''
    
    sam_mask = decode_array_from_json(data['sam_mask'])
    crop_img = decode_array_from_json(data['crop_img'])  # RGB顺序

    sam_mask = cv2.resize(sam_mask, (512, 512), interpolation=cv2.INTER_NEAREST)
    crop_img = cv2.resize(crop_img, (512, 512), interpolation=cv2.INTER_LANCZOS4)

    # 外轮廓mask
    contours, _ = cv2.findContours(sam_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [cv2.approxPolyDP(contour, epsilon=0.005 * cv2.arcLength(contour, True), closed=True) for contour in contours]
    contours = sorted(contours, key=lambda x: cv2.contourArea(x), reverse=True)
    if len(contours) == 0:
        return None
    contour = contours[0]
    contour_mask = cv2.drawContours(np.zeros_like(sam_mask), [contour], -1, 255, thickness=-1)

    # 拟合mask
    fitting_param = None
    fitting_mask = np.zeros_like(contour_mask)
    if is_triangle:
        # 三角拟合mask
        edges = cv2.Canny(contour_mask.astype(np.uint8), 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=25, minLineLength=50, maxLineGap=35)
        all_triangle = find_all_triangles_from_houghlines(lines)
        
        iou = -1
        for triange in all_triangle:
            draw = np.zeros_like(contour_mask)
            pts = np.array([[int(round(x)), int(round(y))] for x, y in triange], dtype=np.int32)
            cv2.fillPoly(draw, [pts], color=255)
            cur_iou = iou_two_mask(contour_mask, draw)
            if cur_iou > iou:
                iou = cur_iou
                fitting_param = triange
                fitting_mask = draw

        if iou < 0.90:
            return None
    else:
        # 椭圆拟合mask
        if len(contour) < 5:
            return None
        fitting_param = cv2.fitEllipse(contour)
        cv2.ellipse(fitting_mask, fitting_param, color=255, thickness=-1)
        iou = iou_two_mask(contour_mask, fitting_mask)
        
        if iou < 0.93:
            return None

    data['mask_param'] = fitting_param

    return data


if __name__ == '__main__':
    worker_id = int(sys.argv[1])
    total_workers = int(sys.argv[2])
    data_dir = sys.argv[3]

    input_dir = os.path.join(data_dir, 'step2_sam')
    assert os.path.exists(input_dir), input_dir

    output_dir = os.path.join(data_dir, 'step3_fit')
    os.makedirs(output_dir, exist_ok=True)

    multi_process(process, input_dir, output_dir, worker_id, total_workers)
