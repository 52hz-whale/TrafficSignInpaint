"""
Compute edge structure consistency (IoU / F1) between ground truth and
inpainted images, restricted to the masked region.

Edge maps are extracted with Canny on grayscale images with identical fixed
thresholds for both images, binarized, and compared only inside the mask
region. This mirrors the Sobel structure loss used in training and measures
whether the generated sign keeps sharp, correctly-placed edges (sign outline,
digit strokes, symbol shapes).

Reports:
  - Edge IoU  = |E_res ∩ E_gt| / |E_res ∪ E_gt|   (within mask)
  - Edge F1   = 2|E_res ∩ E_gt| / (|E_res| + |E_gt|)  (Dice, within mask)

Requires: opencv-python, numpy.
"""

import os
import glob
import numpy as np
import cv2
from PIL import Image


CANNY_LOW = 50
CANNY_HIGH = 150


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
    mask_path = os.path.join(mask_dir, fname)
    if os.path.exists(mask_path):
        return mask_path
    stem = os.path.splitext(fname)[0]
    candidates = glob.glob(os.path.join(mask_dir, stem + ".*"))
    candidates = [c for c in candidates
                  if os.path.splitext(c)[1].lower() in extensions]
    return candidates[0] if candidates else None


def _edge_map(rgb_uint8: np.ndarray) -> np.ndarray:
    """Canny edge map as boolean array."""
    gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
    return edges > 0


def compute_edge_iou(
    data_dir: str,
    use_mask: bool = True,
) -> dict:
    """
    Compute edge IoU / F1 between GT and inpainted images.

    Args:
        data_dir: Root folder containing subfolders:
                  - raw_pics/      (ground truth images)
                  - inpaint_pics/  (inpainted result images)
                  - mask_pics/     (mask images, used when use_mask=True)
        use_mask: Whether to restrict computation to the mask region.

    Returns:
        dict with keys:
            - "edge_iou": mean per-image edge IoU (higher is better).
            - "edge_f1": mean per-image edge F1 / Dice (higher is better).
            - "per_image": list of {filename, edge_iou, edge_f1}.
    """
    gt_dir = os.path.join(data_dir, "raw_pics")
    result_dir = os.path.join(data_dir, "inpaint_pics")
    mask_dir = os.path.join(data_dir, "mask_pics") if use_mask else None
    if mask_dir and not os.path.isdir(mask_dir):
        print("[Edge] Warning: mask_pics/ not found, computing on full images.")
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

    for gt_path in gt_paths:
        fname = os.path.basename(gt_path)
        result_path = os.path.join(result_dir, fname)
        if not os.path.exists(result_path):
            candidates = glob.glob(
                os.path.join(result_dir, os.path.splitext(fname)[0] + ".*"))
            candidates = [c for c in candidates
                          if os.path.splitext(c)[1].lower() in extensions]
            if not candidates:
                print(f"[Edge] Warning: no matching result for {fname}, skipping.")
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
                print(f"[Edge] Warning: no matching mask for {fname}, using full image.")
                mask = np.ones(gt_img.shape[:2], dtype=bool)
            else:
                mask = _load_mask(mask_path, gt_img.shape[:2])
        else:
            mask = np.ones(gt_img.shape[:2], dtype=bool)

        e_gt = _edge_map(gt_img) & mask
        e_res = _edge_map(result_img) & mask

        inter = int(np.logical_and(e_res, e_gt).sum())
        union = int(np.logical_or(e_res, e_gt).sum())
        n_res = int(e_res.sum())
        n_gt = int(e_gt.sum())

        iou = inter / union if union > 0 else 1.0
        f1 = (2.0 * inter) / (n_res + n_gt) if (n_res + n_gt) > 0 else 1.0

        per_image.append({
            "filename": fname,
            "edge_iou": round(iou, 4),
            "edge_f1": round(f1, 4),
        })

    if not per_image:
        raise RuntimeError("No valid image pairs found for edge metric computation.")

    return {
        "edge_iou": round(float(np.mean([r["edge_iou"] for r in per_image])), 4),
        "edge_f1": round(float(np.mean([r["edge_f1"] for r in per_image])), 4),
        "per_image": per_image,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compute edge IoU/F1 for inpainting evaluation.")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Root folder with raw_pics/, inpaint_pics/, mask_pics/.")
    parser.add_argument("--no_mask", action="store_true", help="Disable mask-based computation.")
    args = parser.parse_args()

    result = compute_edge_iou(args.data_dir, use_mask=not args.no_mask)
    print(f"Edge IoU: {result['edge_iou']:.4f}")
    print(f"Edge F1:  {result['edge_f1']:.4f}")
