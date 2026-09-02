"""
Compute FID (Frechet Inception Distance) between ground truth and inpainted
image distributions.

FID is a distribution-level metric that measures the distance between feature
distributions of two image sets using Inception-v3. Mask is not applicable
for FID as it measures overall image quality distribution.

The mask_dir parameter is accepted for API consistency but ignored with a warning.

Requires: torch, torchvision, scipy (pip install torch torchvision scipy)
"""

import os
import glob
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import inception_v3
from scipy import linalg


class _ImageFolderDataset(Dataset):
    """Simple dataset that loads images from a folder."""

    EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}

    def __init__(self, folder: str, transform=None):
        self.paths = sorted([
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if os.path.splitext(f)[1].lower() in self.EXTENSIONS
        ])
        if not self.paths:
            raise FileNotFoundError(f"No images found in {folder}")
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img


class _InceptionFeatureExtractor(nn.Module):
    """Wraps Inception-v3 to extract the 2048-dim pool3 features."""

    def __init__(self, device: torch.device):
        super().__init__()
        # Load pretrained Inception-v3
        self.model = inception_v3(pretrained=True, transform_input=False)
        self.model.fc = nn.Identity()  # Remove final FC layer
        self.model.eval()
        self.model.to(device)
        self.device = device

    @torch.no_grad()
    def extract(self, dataloader: DataLoader) -> np.ndarray:
        features = []
        for batch in dataloader:
            batch = batch.to(self.device)
            feat = self.model(batch)
            features.append(feat.cpu().numpy())
        return np.concatenate(features, axis=0)


def _compute_statistics(features: np.ndarray):
    """Compute mean and covariance of features."""
    mu = np.mean(features, axis=0)
    sigma = np.cov(features, rowvar=False)
    return mu, sigma


def _compute_fid(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Compute Frechet distance between two multivariate Gaussians."""
    diff = mu1 - mu2

    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)

    # Numerical stability
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))

    # Handle imaginary components from numerical errors
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError(f"Imaginary component too large: {m}")
        covmean = covmean.real

    fid = diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean)
    return float(fid)


def compute_fid(
    data_dir: str,
    batch_size: int = 16,
    num_workers: int = 0,
) -> dict:
    """
    Compute FID between ground truth and inpainted result image distributions.

    Args:
        data_dir: Root folder containing subfolders:
                  - raw_pics/      (ground truth images)
                  - inpaint_pics/  (inpainted result images)
                  (mask_pics/ is not used for FID)
        batch_size: Batch size for feature extraction. Default 16.
        num_workers: DataLoader workers. Default 0 (fork 的 worker 进程与 CUDA 拆卸冲突会导致 segfault, 不建议调大).

    Returns:
        dict with keys:
            - "fid": the FID score (lower is better).
    """
    gt_dir = os.path.join(data_dir, "raw_pics")
    result_dir = os.path.join(data_dir, "inpaint_pics")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Inception-v3 expects 299x299 input, normalized to [-1, 1]
    transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    gt_dataset = _ImageFolderDataset(gt_dir, transform=transform)
    result_dataset = _ImageFolderDataset(result_dir, transform=transform)

    gt_loader = DataLoader(gt_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    result_loader = DataLoader(result_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    extractor = _InceptionFeatureExtractor(device)

    print(f"[FID] Extracting features from GT ({len(gt_dataset)} images)...")
    gt_features = extractor.extract(gt_loader)
    print(f"[FID] Extracting features from results ({len(result_dataset)} images)...")
    result_features = extractor.extract(result_loader)

    mu_gt, sigma_gt = _compute_statistics(gt_features)
    mu_result, sigma_result = _compute_statistics(result_features)

    fid_score = _compute_fid(mu_gt, sigma_gt, mu_result, sigma_result)

    return {
        "fid": fid_score,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compute FID for inpainting evaluation.")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Root folder with raw_pics/, inpaint_pics/ subfolders.")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size (default: 16).")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers (default: 0).")
    args = parser.parse_args()

    result = compute_fid(args.data_dir, args.batch_size, args.num_workers)
    print(f"FID: {result['fid']:.4f}")
