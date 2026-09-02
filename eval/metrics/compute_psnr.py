"""
Compute PSNR (Peak Signal-to-Noise Ratio) between ground truth and inpainted images.

When a mask folder is provided, only pixels within the mask region (mask > 0)
are used for computation, which is standard for inpainting evaluation.
"""

import os
import glob
import numpy as np
from PIL import Image


def _load_image(path: str) -> np.ndarray:
    """Load image as float64 numpy array in [0, 255]."""
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.float64)


def _load_mask(path: str, shape: tuple) -> np.ndarray:
    """Load mask as boolean array. Non-zero pixels are treated as mask region."""
    mask = Image.open(path).convert("L")
    mask = mask.resize((shape[1], shape[0]), Image.NEAREST)
    return np.asarray(mask) > 0


def compute_psnr(
    data_dir: str,
    use_mask: bool = True,
) -> dict:
    """
    Compute PSNR between ground truth and inpainted result images.

    Args:
        data_dir: Root folder containing subfolders:
                  - raw_pics/      (ground truth images)
                  - inpaint_pics/  (inpainted result images)
                  - mask_pics/     (mask images, used when use_mask=True)
        use_mask: Whether to use masks. If True and mask_pics/ exists,
                  only masked pixels (mask > 0) are used. Default True.

    Returns:
        dict with keys:
            - "per_image": dict mapping filename to its PSNR value (dB).
            - "mean": mean PSNR across all images.
    """
    gt_dir = os.path.join(data_dir, "raw_pics")
    result_dir = os.path.join(data_dir, "inpaint_pics")
    mask_dir = os.path.join(data_dir, "mask_pics") if use_mask else None
    if mask_dir and not os.path.isdir(mask_dir):
        print("[PSNR] Warning: mask_pics/ not found, computing without mask.")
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

        # Find matching result image (try same filename first, then match by stem)
        result_path = os.path.join(result_dir, fname)
        if not os.path.exists(result_path):
            # Try to find a file with the same stem but different extension
            candidates = glob.glob(os.path.join(result_dir, name_no_ext + ".*"))
            candidates = [c for c in candidates if os.path.splitext(c)[1].lower() in extensions]
            if not candidates:
                print(f"[PSNR] Warning: no matching result for {fname}, skipping.")
                continue
            result_path = candidates[0]

        gt_img = _load_image(gt_path)
        result_img = _load_image(result_path)

        # Resize result to match GT if needed
        if gt_img.shape != result_img.shape:
            result_pil = Image.open(result_path).convert("RGB")
            result_pil = result_pil.resize((gt_img.shape[1], gt_img.shape[0]), Image.LANCZOS)
            result_img = np.asarray(result_pil, dtype=np.float64)

        if mask_dir is not None:
            # Find mask file
            mask_path = os.path.join(mask_dir, fname)
            if not os.path.exists(mask_path):
                candidates = glob.glob(os.path.join(mask_dir, name_no_ext + ".*"))
                candidates = [c for c in candidates if os.path.splitext(c)[1].lower() in extensions]
                if not candidates:
                    print(f"[PSNR] Warning: no matching mask for {fname}, skipping.")
                    continue
                mask_path = candidates[0]

            mask = _load_mask(mask_path, gt_img.shape[:2])
            # Expand mask to 3 channels
            mask_3c = np.stack([mask] * 3, axis=-1)
            gt_masked = gt_img[mask_3c]
            result_masked = result_img[mask_3c]

            if gt_masked.size == 0:
                print(f"[PSNR] Warning: mask is empty for {fname}, skipping.")
                continue

            mse = np.mean((gt_masked - result_masked) ** 2)
        else:
            mse = np.mean((gt_img - result_img) ** 2)

        if mse == 0:
            psnr_val = float("inf")
        else:
            psnr_val = 10.0 * np.log10(255.0 ** 2 / mse)

        per_image[fname] = psnr_val

    mean_psnr = np.mean(list(per_image.values())) if per_image else 0.0

    return {
        "per_image": per_image,
        "mean": float(mean_psnr),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compute PSNR for inpainting evaluation.")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Root folder with raw_pics/, inpaint_pics/, mask_pics/ subfolders.")
    parser.add_argument("--no_mask", action="store_true", help="Disable mask-based computation.")
    args = parser.parse_args()

    result = compute_psnr(args.data_dir, use_mask=not args.no_mask)
    print(f"Mean PSNR: {result['mean']:.4f} dB")
    # for fname, val in sorted(result["per_image"].items()):
    #     print(f"  {fname}: {val:.4f} dB")
