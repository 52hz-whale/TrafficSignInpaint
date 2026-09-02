import numpy as np
import cv2
from sklearn.cluster import KMeans


TYPE_MAP_COLORS = {
    "警示": ("黑", "黄"),
    "最高限速": ("黑", "白", "红"),
    "最低限速": ("蓝", "白"),
    "解除限速": ("黑", "白"),
}


COLOR_CHINESE_MAP_RGB = {
    '黑': (0, 0, 0),
    '白': (255, 255, 255),
    '红': (255, 0, 0),
    '黄': (255, 255, 0),
    '蓝': (0, 0, 255),
}


COLOR_CHINESE_MAP_LAB = {}
for k, v in COLOR_CHINESE_MAP_RGB.items():
    COLOR_CHINESE_MAP_LAB[k] = cv2.cvtColor(np.float32([[v]]) / 255.0, cv2.COLOR_RGB2LAB).flatten().astype(np.float32)


def extract_sign_colors(img_rgb_uint8, mask_uint8, color_scheme):
    # ---------- 参数校验 ----------
    assert img_rgb_uint8.ndim == 3 and mask_uint8.ndim == 2
    assert set(color_scheme) in [set(v) for k, v in TYPE_MAP_COLORS.items()]

    # ---------- K-Means 过聚类 ----------
    img_lab = cv2.cvtColor(np.float32(img_rgb_uint8) / 255.0, cv2.COLOR_RGB2LAB)
    ys, xs = np.where(mask_uint8 > 127)
    all_pixels = img_lab[ys, xs].astype(np.float32)

    # 下采样
    sample_idx = np.arange(len(all_pixels))  # [::4]
    pixels = all_pixels[sample_idx]
    sample_ys = ys[sample_idx]
    sample_xs = xs[sample_idx]

    n_colors = len(color_scheme)

    kmeans = KMeans(n_clusters=n_colors, n_init=20, random_state=42)
    kmeans.fit(pixels)
    labels = kmeans.labels_

    centers = kmeans.cluster_centers_

    # ---------- 子聚类 → 目标颜色 ----------
    nums_positions = None
    result = {}
    has_matched = set()
    for c in color_scheme:
        dis = [[idx, np.linalg.norm(np.array(COLOR_CHINESE_MAP_LAB[c]) - v)] for idx, v in enumerate(centers)]
        dis = sorted(dis, key=lambda x: x[1])
        match_idx = dis[0][0]
        match_color = centers[match_idx]

        if match_idx in has_matched:
            return None, None
        has_matched.add(match_idx)

        match_rgb = cv2.cvtColor(np.float32([[match_color]]), cv2.COLOR_LAB2RGB).flatten() * 255.0
        r, g, b = np.clip(match_rgb, 0, 255).astype(int)

        result[c] = {
            "rgb": (int(r), int(g), int(b)),
            "hex": f"#{int(r):02X}{int(g):02X}{int(b):02X}",
        }

        # 提取数字位置
        if (set(color_scheme) == set(["黑", "白", "红"]) and c == '黑') or \
            (set(color_scheme) == set(["黑", "白"]) and c == '黑') or \
            (set(color_scheme) == set(["蓝", "白"]) and c == '白'):
            nums_positions = np.column_stack((sample_ys[labels == match_idx], sample_xs[labels == match_idx]))

    return result, nums_positions