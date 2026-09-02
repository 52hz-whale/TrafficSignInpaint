"""Training objectives / 训练目标.

Three terms (paper Sec. 3.4):
  * min-SNR weighted epsilon MSE  -- the standard diffusion objective
  * CIELAB chroma L1 on (a, b)    -- colour consistency, mirrors the DeltaE2000 metric
  * Sobel gradient L1 on L        -- edge structure, mirrors the edge IoU/F1 metric

Each auxiliary term is deliberately paired with an external evaluation metric, so
the "loss <-> metric" loop closes and no term can improve without being observable.
The two auxiliary terms are only evaluated on low-noise timesteps and restricted to
the exact sign silhouette by `masks`.

两个辅助项各自对应一个外部评测指标，形成「损失—指标」闭环；二者仅在低噪声时间步上
计算，并由 masks 限定在标志精确轮廓内。
"""

import torch
import torch.nn.functional as F
from diffusers.training_utils import compute_snr
import kornia.color as K
import kornia.filters as KF


def pred_original_sample_train(noise_scheduler, model_output, timesteps, sample):
    """
    由预测的 noise 计算 predicted x_0（epsilon 模式，DDPM 公式 12）。
    原实现位于本地 diffusers fork 的 DDIMScheduler.pred_original_sample_train，
    移植到这里以兼容 PyPI 版 diffusers。

    model_output/sample: [B, 4, 64, 64]；timesteps: [B] 的 LongTensor
    """
    assert noise_scheduler.config.prediction_type == "epsilon"
    alphas_cumprod = noise_scheduler.alphas_cumprod.to(device=sample.device, dtype=sample.dtype)
    alpha_prod_t = alphas_cumprod[timesteps]                      # [B]
    beta_prod_t = 1.0 - alpha_prod_t                              # [B]
    target_shape = [alpha_prod_t.shape[0]] + [1] * (sample.dim() - 1)
    alpha_prod_t = alpha_prod_t.view(target_shape)
    beta_prod_t = beta_prod_t.view(target_shape)
    pred_original_sample = (sample - beta_prod_t ** 0.5 * model_output) / alpha_prod_t ** 0.5
    return pred_original_sample


def snr_weighted_mse_loss(
    model_pred: torch.Tensor,
    target: torch.Tensor,
    timesteps: torch.Tensor,
    noise_scheduler,
    min_snr_gamma: float = 5.0,
) -> torch.Tensor:
    """
    基于 SNR 加权的 MSE Loss, Diffusion 模型的 epsilon 模式。
    
    Args:
        model_pred: 模型预测输出, shape (B, C, H, W)
        target: 真实目标值, shape 同 model_pred
        timesteps: 当前步数, shape (B,) 的 LongTensor
        noise_scheduler: 扩散调度器对象
        min_snr_gamma: SNR 权重截断阈值，默认 5.0
        
    Returns:
        loss: 标量 Tensor, 已进行 batch 平均
    """
    model_pred = model_pred.float()
    target = target.float()

    snr = compute_snr(noise_scheduler, timesteps)
    snr = snr.to(device=model_pred.device, dtype=model_pred.dtype)

    mse_loss_weights = torch.minimum(snr, torch.full_like(snr, min_snr_gamma))
    mse_loss_weights = torch.where(snr > 0, mse_loss_weights / snr, torch.zeros_like(snr))

    loss = F.mse_loss(model_pred, target, reduction="none")
    loss_per_sample = loss.flatten(1).mean(dim=1) * mse_loss_weights

    return loss_per_sample.mean()


def combined_edge_color_loss(pred_original_imgs, raw_imgs, masks):
    """
    pred_original_imgs, raw_imgs: torch.Size([B, 3, 512, 512]) 范围 -1 ~ +1
    masks: [B, 1, 512, 512], 1 表示计算权重的位置
    """
    # 1. 归一化到 [0, 1] 并转 fp32（kornia rgb_to_lab 含立方根/分段函数，fp16 下量化噪声过大）
    pred_rgb = ((pred_original_imgs + 1.0) / 2.0).float()
    tgt_rgb  = ((raw_imgs + 1.0) / 2.0).float()
    masks = masks.float()
    
    # 2. 转换到 Lab 空间（可微分，GPU 加速）
    pred_lab = K.rgb_to_lab(pred_rgb)
    tgt_lab  = K.rgb_to_lab(tgt_rgb)
    
    # 3. 颜色损失只计算色度通道 (a, b) 的 L1 损失
    pred_ab = pred_lab[:, 1:, :, :]  # [B, 2, H, W]
    tgt_ab  = tgt_lab[:, 1:, :, :]

    mask_ab = masks.expand_as(pred_ab)
    color_loss = F.l1_loss(pred_ab, tgt_ab, reduction='none')
    color_loss = (color_loss * mask_ab).sum() / (mask_ab.sum() + 1e-6)

    # 4. 边缘损失只计算亮度通道 (l) 的 L1 损失
    pred_l = pred_lab[:, :1, :, :]  # [B, 1, H, W]
    tgt_l = tgt_lab[:, :1, :, :]

    pred_mag = KF.sobel(pred_l)
    target_mag = KF.sobel(tgt_l)

    sobel_loss = F.l1_loss(pred_mag, target_mag, reduction='none')
    sobel_loss = (sobel_loss * masks).sum() / (masks.sum() + 1e-6)

    return color_loss, sobel_loss
