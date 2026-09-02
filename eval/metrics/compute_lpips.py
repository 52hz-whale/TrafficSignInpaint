"""
Compute LPIPS (Learned Perceptual Image Patch Similarity) between ground truth
and inpainted images.

When a mask folder is provided, non-mask regions in both GT and result images
are set to the same value (GT pixels), so LPIPS only reflects perceptual
difference in the inpainted region.

Requires: lpips, torch (pip install lpips torch torchvision)
"""

import os
import glob
import numpy as np
from PIL import Image

import torch
import lpips


def _load_image_tensor(path: str, device: torch.device) -> torch.Tensor:
    """Load image as torch tensor in [-1, 1], shape (1, 3, H, W)."""
    img = Image.open(path).convert("RGB")
    img = np.asarray(img, dtype=np.float32) / 255.0
    # Normalize to [-1, 1]
    img = img * 2.0 - 1.0
    # HWC -> CHW -> BCHW
    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device)


def _load_mask_tensor(path: str, shape: tuple, device: torch.device) -> torch.Tensor:
    """Load mask as float tensor (1, 1, H, W). 1 = mask region, 0 = background."""
    mask = Image.open(path).convert("L")
    mask = mask.resize((shape[1], shape[0]), Image.NEAREST)
    mask = np.asarray(mask, dtype=np.float32)
    mask = (mask > 0).astype(np.float32)
    tensor = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0)
    return tensor.to(device)


def compute_lpips(
    data_dir: str,
    use_mask: bool = True,
    net: str = "alex",
) -> dict:
    """
    Compute LPIPS between ground truth and inpainted result images.

    Args:
        data_dir: Root folder containing subfolders:
                  - raw_pics/      (ground truth images)
                  - inpaint_pics/  (inpainted result images)
                  - mask_pics/     (mask images, used when use_mask=True)
        use_mask: Whether to use masks. If True and mask_pics/ exists,
                  non-mask regions are replaced with GT pixels so LPIPS
                  only measures perceptual difference in the inpainted area.
                  Default True.
        net: Backbone network for LPIPS ("alex" or "vgg"). Default "alex".

    Returns:
        dict with keys:
            - "per_image": dict mapping filename to its LPIPS distance.
            - "mean": mean LPIPS across all images.
    """
    gt_dir = os.path.join(data_dir, "raw_pics")
    result_dir = os.path.join(data_dir, "inpaint_pics")
    mask_dir = os.path.join(data_dir, "mask_pics") if use_mask else None
    if mask_dir and not os.path.isdir(mask_dir):
        print("[LPIPS] Warning: mask_pics/ not found, computing without mask.")
        mask_dir = None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loss_fn = lpips.LPIPS(net=net).to(device)
    loss_fn.eval()

    gt_paths = sorted(glob.glob(os.path.join(gt_dir, "*")))
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
    gt_paths = [p for p in gt_paths if os.path.splitext(p)[1].lower() in extensions]

    if not gt_paths:
        raise FileNotFoundError(f"No images found in {gt_dir}")

    per_image = {}

    with torch.no_grad():
        for gt_path in gt_paths:
            fname = os.path.basename(gt_path)
            name_no_ext = os.path.splitext(fname)[0]

            result_path = os.path.join(result_dir, fname)
            if not os.path.exists(result_path):
                candidates = glob.glob(os.path.join(result_dir, name_no_ext + ".*"))
                candidates = [c for c in candidates if os.path.splitext(c)[1].lower() in extensions]
                if not candidates:
                    print(f"[LPIPS] Warning: no matching result for {fname}, skipping.")
                    continue
                result_path = candidates[0]

            gt_tensor = _load_image_tensor(gt_path, device)
            result_tensor = _load_image_tensor(result_path, device)

            # Resize result to match GT if needed
            if gt_tensor.shape != result_tensor.shape:
                result_tensor = torch.nn.functional.interpolate(
                    result_tensor, size=gt_tensor.shape[2:], mode="bilinear", align_corners=False
                )

            if mask_dir is not None:
                mask_path = os.path.join(mask_dir, fname)
                if not os.path.exists(mask_path):
                    candidates = glob.glob(os.path.join(mask_dir, name_no_ext + ".*"))
                    candidates = [c for c in candidates if os.path.splitext(c)[1].lower() in extensions]
                    if not candidates:
                        print(f"[LPIPS] Warning: no matching mask for {fname}, skipping.")
                        continue
                    mask_path = candidates[0]

                mask_tensor = _load_mask_tensor(mask_path, gt_tensor.shape[2:], device)

                if mask_tensor.sum() == 0:
                    print(f"[LPIPS] Warning: mask is empty for {fname}, skipping.")
                    continue

                # Set non-mask region to GT in both images
                result_tensor = result_tensor * mask_tensor + gt_tensor * (1 - mask_tensor)

            dist = loss_fn(gt_tensor, result_tensor).item()
            per_image[fname] = dist

    mean_lpips = np.mean(list(per_image.values())) if per_image else 0.0

    return {
        "per_image": per_image,
        "mean": float(mean_lpips),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compute LPIPS for inpainting evaluation.")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Root folder with raw_pics/, inpaint_pics/, mask_pics/ subfolders.")
    parser.add_argument("--no_mask", action="store_true", help="Disable mask-based computation.")
    parser.add_argument("--net", type=str, default="alex", choices=["alex", "vgg"],
                        help="LPIPS backbone (default: alex).")
    args = parser.parse_args()

    result = compute_lpips(args.data_dir, use_mask=not args.no_mask, net=args.net)
    print(f"Mean LPIPS: {result['mean']:.6f}")
    # for fname, val in sorted(result["per_image"].items()):
    #     print(f"  {fname}: {val:.6f}")
