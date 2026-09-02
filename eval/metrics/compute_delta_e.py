"""
Compute CIEDE2000 (Delta E 2000) color difference between ground truth and
inpainted images, restricted to the masked region.

CIEDE2000 is the industry-standard perceptually-uniform color difference
formula (Sharma et al., 2005). Interpretation guide:
  dE00 < 1   : difference not perceptible by human eyes
  dE00 1-2   : perceptible through close observation
  dE00 2-10  : perceptible at a glance
  dE00 11-49 : colors are more similar than opposite
  dE00 100   : colors are exact opposite

RGB -> Lab conversion uses OpenCV (8-bit Lab rescaled to standard ranges:
L in [0, 100], a/b in [-128, 127]).

Requires: opencv-python, numpy (no colormath dependency).
"""

import os
import glob
import numpy as np
import cv2
from PIL import Image


# ============================================================
# CIEDE2000 core (vectorized)
# ============================================================

def _rgb_to_lab(rgb_uint8: np.ndarray) -> np.ndarray:
    """
    Convert uint8 RGB image (H, W, 3) to standard Lab float32.
    OpenCV 8-bit Lab: L in [0, 255] -> [0, 100]; a, b in [0, 255] -> [-128, 127].
    """
    lab = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] = lab[..., 0] * (100.0 / 255.0)
    lab[..., 1] = lab[..., 1] - 128.0
    lab[..., 2] = lab[..., 2] - 128.0
    return lab


def delta_e_2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """
    Vectorized CIEDE2000 between two Lab arrays of shape (..., 3).
    Returns array of shape (...) with dE00 values.
    kL = kC = kH = 1 (standard conditions).
    """
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.sqrt(a1 ** 2 + b1 ** 2)
    C2 = np.sqrt(a2 ** 2 + b2 ** 2)
    C_bar = (C1 + C2) / 2.0

    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.sqrt(a1p ** 2 + b1 ** 2)
    C2p = np.sqrt(a2p ** 2 + b2 ** 2)
    C_bar_p = (C1p + C2p) / 2.0

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dLp = L2 - L1
    dCp = C2p - C1p

    # delta h'
    dh = h2p - h1p
    dh = np.where(dh > 180.0, dh - 360.0, dh)
    dh = np.where(dh < -180.0, dh + 360.0, dh)
    dh = np.where(C1p * C2p == 0.0, 0.0, dh)
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2.0))

    L_bar_p = (L1 + L2) / 2.0

    # h_bar'
    h_abs_diff = np.abs(h1p - h2p)
    h_sum = h1p + h2p
    h_bar = np.where(h_abs_diff <= 180.0, h_sum / 2.0,
                     np.where(h_sum < 360.0, (h_sum + 360.0) / 2.0,
                              (h_sum - 360.0) / 2.0))
    h_bar = np.where(C1p * C2p == 0.0, h_sum, h_bar)

    T = (1.0
         - 0.17 * np.cos(np.radians(h_bar - 30.0))
         + 0.24 * np.cos(np.radians(2.0 * h_bar))
         + 0.32 * np.cos(np.radians(3.0 * h_bar + 6.0))
         - 0.20 * np.cos(np.radians(4.0 * h_bar - 63.0)))

    d_theta = 30.0 * np.exp(-(((h_bar - 275.0) / 25.0) ** 2))
    C_bar_p7 = C_bar_p ** 7
    R_C = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + 25.0 ** 7))
    S_L = 1.0 + (0.015 * (L_bar_p - 50.0) ** 2) / np.sqrt(20.0 + (L_bar_p - 50.0) ** 2)
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T
    R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C

    dE = np.sqrt(
        (dLp / S_L) ** 2
        + (dCp / S_C) ** 2
        + (dHp / S_H) ** 2
        + R_T * (dCp / S_C) * (dHp / S_H)
    )
    return dE


# ============================================================
# IO helpers (same conventions as compute_psnr.py)
# ============================================================

def _load_image(path: str) -> np.ndarray:
    """Load image as uint8 RGB numpy array."""
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def _load_mask(path: str, shape: tuple) -> np.ndarray:
    """Load mask as boolean array. Non-zero pixels are treated as mask region."""
    mask = Image.open(path).convert("L")
    mask = mask.resize((shape[1], shape[0]), Image.NEAREST)
    return np.asarray(mask) > 0


def _find_mask(mask_dir: str, fname: str, extensions: set):
    """Find a mask file matching fname (same name or same stem)."""
    mask_path = os.path.join(mask_dir, fname)
    if os.path.exists(mask_path):
        return mask_path
    stem = os.path.splitext(fname)[0]
    candidates = glob.glob(os.path.join(mask_dir, stem + ".*"))
    candidates = [c for c in candidates
                  if os.path.splitext(c)[1].lower() in extensions]
    return candidates[0] if candidates else None


# ============================================================
# Main entry
# ============================================================

def compute_delta_e(
    data_dir: str,
    use_mask: bool = True,
    histogram_bins: int = 20,
) -> dict:
    """
    Compute CIEDE2000 color difference between GT and inpainted images.

    Args:
        data_dir: Root folder containing subfolders:
                  - raw_pics/      (ground truth images)
                  - inpaint_pics/  (inpainted result images)
                  - mask_pics/     (mask images, used when use_mask=True)
        use_mask: Whether to restrict computation to the mask region.
        histogram_bins: Number of bins for the dE00 distribution histogram.

    Returns:
        dict with keys:
            - "mean": mean per-image dE00 (primary metric, lower is better).
            - "median": median per-image dE00.
            - "p90": 90th percentile of per-image dE00.
            - "std": std of per-image dE00.
            - "pct_pixels_below_5": percentage of masked pixels with dE00 < 5
              (below ~just-noticeable difference at a glance).
            - "histogram": {"bin_edges": [...], "counts": [...]} over per-image means.
            - "per_image": list of {filename, delta_e_mean, delta_e_median,
              delta_e_p90, pct_below_5}.
    """
    gt_dir = os.path.join(data_dir, "raw_pics")
    result_dir = os.path.join(data_dir, "inpaint_pics")
    mask_dir = os.path.join(data_dir, "mask_pics") if use_mask else None
    if mask_dir and not os.path.isdir(mask_dir):
        print("[DeltaE] Warning: mask_pics/ not found, computing on full images.")
        mask_dir = None

    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
    gt_paths = sorted([
        os.path.join(gt_dir, f)
        for f in os.listdir(gt_dir)
        if os.path.splitext(f)[1].lower() in extensions
    ])

    if not gt_paths:
        raise FileNotFoundError(f"No images found in {gt_dir}")

    per_image = []
    all_masked_de = []  # pixel-level dE values across dataset (sampled)

    for gt_path in gt_paths:
        fname = os.path.basename(gt_path)
        result_path = os.path.join(result_dir, fname)
        if not os.path.exists(result_path):
            candidates = glob.glob(
                os.path.join(result_dir, os.path.splitext(fname)[0] + ".*"))
            candidates = [c for c in candidates
                          if os.path.splitext(c)[1].lower() in extensions]
            if not candidates:
                print(f"[DeltaE] Warning: no matching result for {fname}, skipping.")
                continue
            result_path = candidates[0]

        gt_img = _load_image(gt_path)
        result_img = _load_image(result_path)
        if result_img.shape != gt_img.shape:
            result_img = np.asarray(
                Image.fromarray(result_img).resize((gt_img.shape[1], gt_img.shape[0]),
                                                   Image.LANCZOS),
                dtype=np.uint8,
            )

        if mask_dir is not None:
            mask_path = _find_mask(mask_dir, fname, extensions)
            if mask_path is None:
                print(f"[DeltaE] Warning: no matching mask for {fname}, using full image.")
                mask = np.ones(gt_img.shape[:2], dtype=bool)
            else:
                mask = _load_mask(mask_path, gt_img.shape[:2])
        else:
            mask = np.ones(gt_img.shape[:2], dtype=bool)

        gt_lab = _rgb_to_lab(gt_img)
        res_lab = _rgb_to_lab(result_img)
        de_map = delta_e_2000(gt_lab, res_lab)

        de_vals = de_map[mask]
        if de_vals.size == 0:
            print(f"[DeltaE] Warning: empty mask for {fname}, skipping.")
            continue

        per_image.append({
            "filename": fname,
            "delta_e_mean": round(float(np.mean(de_vals)), 4),
            "delta_e_median": round(float(np.median(de_vals)), 4),
            "delta_e_p90": round(float(np.percentile(de_vals, 90)), 4),
            "pct_below_5": round(float(np.mean(de_vals < 5.0)), 4),
        })
        # Subsample pixel-level values to bound memory on large sets
        if de_vals.size > 20000:
            idx = np.random.RandomState(0).choice(de_vals.size, 20000, replace=False)
            de_vals = de_vals[idx]
        all_masked_de.append(de_vals)

    if not per_image:
        raise RuntimeError("No valid image pairs found for Delta E computation.")

    means = np.array([r["delta_e_mean"] for r in per_image])
    all_de = np.concatenate(all_masked_de)

    counts, bin_edges = np.histogram(means, bins=histogram_bins)

    return {
        "mean": round(float(np.mean(means)), 4),
        "median": round(float(np.median(means)), 4),
        "p90": round(float(np.percentile(means, 90)), 4),
        "std": round(float(np.std(means)), 4),
        "pct_pixels_below_5": round(float(np.mean(all_de < 5.0)), 4),
        "histogram": {
            "bin_edges": [round(float(x), 2) for x in bin_edges],
            "counts": [int(x) for x in counts],
        },
        "per_image": per_image,
    }


def _self_check():
    """
    Validate against Sharma et al. (2005) published CIEDE2000 test data.
    Expected max |error| << 0.01.
    """
    pairs = [
        ((50.0000, 2.6772, -79.7751), (50.0000, 0.0000, -82.7485), 2.0425),
        ((50.0000, 3.1571, -77.2803), (50.0000, 0.0000, -82.7485), 2.8615),
        ((50.0000, 2.8361, -74.0200), (50.0000, 0.0000, -82.7485), 3.4412),
        ((50.0000, -1.3802, -84.2814), (50.0000, 0.0000, -82.7485), 1.0000),
        ((50.0000, -1.1848, -84.8006), (50.0000, 0.0000, -82.7485), 1.0000),
        ((50.0000, 0.0000, 0.0000), (50.0000, -1.0000, 2.0000), 2.3669),
        ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0009), 7.1792),
    ]
    max_err = 0.0
    for lab1, lab2, expected in pairs:
        got = float(delta_e_2000(np.array(lab1, dtype=np.float64),
                                 np.array(lab2, dtype=np.float64)))
        err = abs(got - expected)
        max_err = max(max_err, err)
        assert err < 0.01, f"CIEDE2000 self-check failed: {lab1} vs {lab2}: got {got}, expected {expected}"
    print(f"[DeltaE] CIEDE2000 self-check passed (max err {max_err:.5f}).")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compute CIEDE2000 Delta E for inpainting evaluation.")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Root folder with raw_pics/, inpaint_pics/, mask_pics/.")
    parser.add_argument("--no_mask", action="store_true", help="Disable mask-based computation.")
    parser.add_argument("--self_check", action="store_true",
                        help="Run formula self-check against published test data.")
    args = parser.parse_args()

    if args.self_check or args.data_dir is None:
        _self_check()

    if args.data_dir:
        result = compute_delta_e(args.data_dir, use_mask=not args.no_mask)
        print(f"Delta E 2000 (mean):  {result['mean']:.4f}")
        print(f"Delta E 2000 (median): {result['median']:.4f}")
        print(f"Delta E 2000 (p90):    {result['p90']:.4f}")
        print(f"Pixels dE<5:           {result['pct_pixels_below_5'] * 100:.2f}%")
