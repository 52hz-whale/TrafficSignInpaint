"""
Compute SSIM (Structural Similarity Index) between ground truth and inpainted images.

When a mask folder is provided, only the masked region (mask > 0) is used:
the SSIM map is computed on the full image, then averaged only over masked pixels.
This avoids artifacts from window-based computation on incomplete regions.

Requires: scikit-image (pip install scikit-image)
"""

import os
import glob
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


def _load_image(path: str) -> np.ndarray:
    """Load image as float64 numpy array in [0, 1]."""
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.float64) / 255.0


def _load_mask(path: str, shape: tuple) -> np.ndarray:
    """Load mask as boolean array. Non-zero pixels are treated as mask region."""
    mask = Image.open(path).convert("L")
    mask = mask.resize((shape[1], shape[0]), Image.NEAREST)
    return np.asarray(mask) > 0


def compute_ssim(
    data_dir: str,
    use_mask: bool = True,
) -> dict:
    """
    Compute SSIM between ground truth and inpainted result images.

    Args:
        data_dir: Root folder containing subfolders:
                  - raw_pics/      (ground truth images)
                  - inpaint_pics/  (inpainted result images)
                  - mask_pics/     (mask images, used when use_mask=True)
        use_mask: Whether to use masks. If True and mask_pics/ exists,
                  the SSIM map is computed on the full image but averaged
                  only over the masked region. Default True.

    Returns:
        dict with keys:
            - "per_image": dict mapping filename to its SSIM value.
            - "mean": mean SSIM across all images.
    """
    gt_dir = os.path.join(data_dir, "raw_pics")
    result_dir = os.path.join(data_dir, "inpaint_pics")
    mask_dir = os.path.join(data_dir, "mask_pics") if use_mask else None
    if mask_dir and not os.path.isdir(mask_dir):
        print("[SSIM] Warning: mask_pics/ not found, computing without mask.")
        mask_dir = None

    gt_paths = sorted(glob.glob(os.path.join(gt_dir, "*")))
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
    gt_paths = [p for p in gt_paths if os.path.splitext(p)[1].lower() in extensions]

    if not gt_paths:
        raise FileNotFoundError(f"No images found in {gt_dir}")

    per_image = {}

    for gt_path in gt_paths:
        fname = os.path.basename(gt_path)
        name_no_ext = os.path.splitext(fname)[0]

        result_path = os.path.join(result_dir, fname)
        if not os.path.exists(result_path):
            candidates = glob.glob(os.path.join(result_dir, name_no_ext + ".*"))
            candidates = [c for c in candidates if os.path.splitext(c)[1].lower() in extensions]
            if not candidates:
                print(f"[SSIM] Warning: no matching result for {fname}, skipping.")
                continue
            result_path = candidates[0]

        gt_img = _load_image(gt_path)
        result_img = _load_image(result_path)

        # Resize result to match GT if needed
        if gt_img.shape != result_img.shape:
            result_pil = Image.open(result_path).convert("RGB")
            result_pil = result_pil.resize((gt_img.shape[1], gt_img.shape[0]), Image.LANCZOS)
            result_img = np.asarray(result_pil, dtype=np.float64) / 255.0

        if mask_dir is not None:
            mask_path = os.path.join(mask_dir, fname)
            if not os.path.exists(mask_path):
                candidates = glob.glob(os.path.join(mask_dir, name_no_ext + ".*"))
                candidates = [c for c in candidates if os.path.splitext(c)[1].lower() in extensions]
                if not candidates:
                    print(f"[SSIM] Warning: no matching mask for {fname}, skipping.")
                    continue
                mask_path = candidates[0]

            mask = _load_mask(mask_path, gt_img.shape[:2])

            if not mask.any():
                print(f"[SSIM] Warning: mask is empty for {fname}, skipping.")
                continue

            # Compute full SSIM map, then average over masked region
            ssim_val, ssim_map = structural_similarity(
                gt_img, result_img,
                data_range=1.0,
                channel_axis=2,
                full=True,
            )
            # ssim_map shape: (H, W, C) -> average over channels first
            ssim_map_mean = ssim_map.mean(axis=2)
            ssim_val = ssim_map_mean[mask].mean()
        else:
            ssim_val = structural_similarity(
                gt_img, result_img,
                data_range=1.0,
                channel_axis=2,
            )

        per_image[fname] = float(ssim_val)

    mean_ssim = np.mean(list(per_image.values())) if per_image else 0.0

    return {
        "per_image": per_image,
        "mean": float(mean_ssim),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compute SSIM for inpainting evaluation.")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Root folder with raw_pics/, inpaint_pics/, mask_pics/ subfolders.")
    parser.add_argument("--no_mask", action="store_true", help="Disable mask-based computation.")
    args = parser.parse_args()

    result = compute_ssim(args.data_dir, use_mask=not args.no_mask)
    print(f"Mean SSIM: {result['mean']:.6f}")
    # for fname, val in sorted(result["per_image"].items()):
    #     print(f"  {fname}: {val:.6f}")
