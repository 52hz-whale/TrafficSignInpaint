import numpy as np
import zlib
import base64, os, json, glob
import cv2
from itertools import combinations
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
from tqdm import tqdm
import urllib, urllib.request, time, os
import sys, fileinput, glob


TYPES_WARNING = {
    'w24': '连续弯路',
    'w8': '两侧变窄',
    'w31': '上陡坡', 
    'w34': '事故易发地段', 
    'w40': '铁路道口（无人看守）', 
    'w46': '铁路道口（有人看守）', 
    'w41': '下陡坡', 
    'w42': '向右急弯路', 
    'w43': '向左急弯路', 
    'w44': '易滑', 
    'w47': '右侧变窄', 
    'w59': '右侧合流标志三角', 
    'w3': '注意村庄', 
    'w55': '注意儿童', 
    'w60': '注意横风', 
    'w9': '注意落石（右侧）', 
    'w62': '注意落石（左侧）', 
    'w18': '左侧变窄', 
    'w58': '左侧合流标志三角',
}


TYPES_LIMIT_PREFIX = {
    'pl': '最高限速',
    'pr': '解除限速',
    'il': '最低限速',
}


TYPES_LIMIT_VALUES = {
    '最高限速': [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120],
    '解除限速': [20, 30, 40, 50, 60, 70, 80],
    '最低限速': [40, 50, 60],
}


def encode_array_to_json(arr):
    arr = np.asarray(arr)
    compressed = zlib.compress(arr.tobytes())
    return {
        'dtype': str(arr.dtype),
        'shape': arr.shape,
        'data': base64.b64encode(compressed).decode('utf-8')
    }


def decode_array_from_json(obj):
    data = zlib.decompress(base64.b64decode(obj['data']))
    arr = np.frombuffer(data, dtype=np.dtype(obj['dtype'])).reshape(obj['shape'])
    return arr


def downloadImage(img_src):
    try_time = 0
    while True:
        if try_time >= 3:
            break
        try:
            img_src = img_src.replace('-internal.aliyuncs.com', '.aliyuncs.com')
            resp = urllib.request.urlopen(img_src, timeout=5)
            img_data = np.frombuffer(resp.read(), np.uint8)
            image = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
            return image
        except:
            time.sleep(0.5)
        try_time += 1

    return None


def multi_process(process, input_file_dir, ouput_file_dir, work_no, total_works):
    os.makedirs(ouput_file_dir, exist_ok=True)
    ouput_file = os.path.join(ouput_file_dir, f'{work_no}.jsonl')

    input_num, success_num = 0, 0
    t0 = time.time()

    files = glob.glob(f'{input_file_dir}/*.jsonl')
    files.sort()
    with open(ouput_file, 'w') as fw:
        for idx, line in enumerate(fileinput.input(files)):
            if idx % total_works != work_no:
                continue
            if idx % 1000 == 0:
                print(f'process: {idx}, time: {time.time() - t0:.1f}')
                sys.stdout.flush()
            input_num += 1

            data = process(json.loads(line))
            if data is None:
                continue
            
            fw.write(json.dumps(data, ensure_ascii=False) + '\n')
            success_num += 1

    print(f'worker: {work_no}, input_num: {input_num}, success_num: {success_num}\t')


def iou_two_mask(mask1, mask2):
    assert mask1.shape == mask2.shape and mask1.ndim == 2

    mask1_binary = mask1 > 0
    mask2_binary = mask2 > 0
    intersection = np.logical_and(mask1_binary, mask2_binary)
    union = np.logical_or(mask1_binary, mask2_binary)
    iou = np.sum(intersection) / np.sum(union)
    return iou


def is_unimodal(arr, window=5):
    arr = np.asarray(arr, dtype=float)
    smooth = uniform_filter1d(arr, size=window, mode='nearest')
    peaks, _ = find_peaks(smooth)
    return len(peaks) == 1


def sort_triangle_points(points):
    """
    将三角形三个点排序为：
    [顶点, 右下角, 左下角]
    """
    assert len(points) == 3

    points = sorted(points, key=lambda p: p[1])
    top = points[0]
    bottom_two = sorted(points[1:], key=lambda p: p[0])
    left_bottom = bottom_two[0]
    right_bottom = bottom_two[1]

    return np.float32([top, right_bottom, left_bottom])


def line_intersection(p1, p2, p3, p4):
    """
    求两条直线的交点。
    直线1过 p1, p2；直线2过 p3, p4。
    返回交点 (x, y)，若平行则返回 None。
    """
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-8:
        return None

    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    px = x1 + t * (x2 - x1)
    py = y1 + t * (y2 - y1)
    return (px, py)


def find_all_triangles_from_houghlines(lines):
    """
    从 HoughLinesP 的输出中，暴力枚举所有 3 条线段的组合，
    将线段延长为直线，求 3 个交点构成三角形。

    Args:
        lines: cv2.HoughLinesP 的返回值，shape (N, 1, 4)，
               每条线段为 [x1, y1, x2, y2]

    Returns:
        list of list: 每个元素是 3 个顶点 [(x1,y1), (x2,y2), (x3,y3)]，
                      表示一个可能的三角形。
    """
    if lines is None or len(lines) < 3:
        return []

    segs = lines.reshape(-1, 4)
    n = len(segs)

    triangles = []

    for i, j, k in combinations(range(n), 3):
        a1, a2 = (segs[i][0], segs[i][1]), (segs[i][2], segs[i][3])
        b1, b2 = (segs[j][0], segs[j][1]), (segs[j][2], segs[j][3])
        c1, c2 = (segs[k][0], segs[k][1]), (segs[k][2], segs[k][3])

        p_ab = line_intersection(a1, a2, b1, b2)
        p_ac = line_intersection(a1, a2, c1, c2)
        p_bc = line_intersection(b1, b2, c1, c2)

        if p_ab is None or p_ac is None or p_bc is None:
            continue

        area = abs(
            p_ab[0] * (p_ac[1] - p_bc[1])
            + p_ac[0] * (p_bc[1] - p_ab[1])
            + p_bc[0] * (p_ab[1] - p_ac[1])
        ) / 2.0

        if area < 1e-4:
            continue

        triangles.append([p_ab, p_ac, p_bc])

    return np.array(triangles).tolist()


def ellipse_to_circle_by_major_axis(img, ellipse):
    """
    将 fitEllipse 得到的旋转椭圆，通过沿长轴方向压缩，变成圆。
    保持椭圆中心位置不变。

    ellipse: ((cx, cy), (w, h), angle)
             OpenCV fitEllipse 返回格式
    """
    (cx, cy), (w, h), angle = ellipse

    # 保证 w 是长轴，h 是短轴
    if h > w:
        w, h = h, w
        angle += 90.0

    a = w / 2.0  # 长半轴
    b = h / 2.0  # 短半轴

    # 沿长轴方向压缩比例
    s = b / a

    theta = np.deg2rad(angle)
    c = np.cos(theta)
    s_theta = np.sin(theta)

    # 旋转矩阵
    R = np.array([
        [c, -s_theta],
        [s_theta,  c]
    ], dtype=np.float32)

    # 在主轴坐标系中，仅压缩长轴方向
    S = np.array([
        [s, 0],
        [0, 1]
    ], dtype=np.float32)

    # 合成 2x2 线性变换矩阵
    A = R @ S @ R.T

    # 为了让中心点 (cx, cy) 保持不动：
    # x' = A x + t
    # 要满足 center' = center
    center = np.array([cx, cy], dtype=np.float32)
    t = center - A @ center

    # 构造 warpAffine 的 2x3 矩阵
    M = np.hstack([A, t.reshape(2, 1)])

    H, W = img.shape[:2]
    warped = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR)

    # 去掉边缘
    radius = min(a, b)
    warped = warped[round(cy-radius):round(cy+radius), round(cx-radius):round(cx+radius)]

    return warped


def nums_rotate_estimate_by_area(pts_xy, angle_step=1.0):
    center = pts_xy.mean(axis=0)
    pts = pts_xy - center

    best_area = -np.inf
    best_angle = None
    stats_ls = []

    for deg in np.arange(-30, 30, angle_step):
        theta = np.deg2rad(deg)
        c, s = np.cos(theta), np.sin(theta)

        R = np.array([
            [c, -s],
            [s,  c]
        ], dtype=np.float32)

        rot = pts @ R.T
        xs = rot[:, 0]
        ys = rot[:, 1]

        cur_area = -(xs.max() - xs.min()) * (ys.max() - ys.min())
        stats_ls.append(cur_area)

        if cur_area > best_area:
            best_area = cur_area
            best_angle = deg


    if best_angle is not None and abs(best_angle) > 25:
        best_angle = None

    return best_angle, stats_ls

def concat_json_files(json_dir, out_file):
    pattern_json = os.path.join(json_dir, "*.json")
    files = glob.glob(pattern_json)
    if not files:
        print(f"Warning: No .json files found in {json_dir}")
        return

    files.sort()
    
    print(f"Found {len(files)} files to concatenate.")
    print(f"Outputting to: {out_file}")

    line_count = 0
    with open(out_file, 'w', encoding='utf-8') as fout:
        for filepath in tqdm(files):
            with open(filepath, 'r', encoding='utf-8') as fin:
                for line in fin:
                    line = line.strip()
                    if line:  # 跳过空行
                        fout.write(line + '\n')
                        line_count += 1
                
    print(f"✅ Concatenation complete. Total lines: {line_count}")
