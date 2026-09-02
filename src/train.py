#!/usr/bin/env python
# coding=utf-8
#
# Self-supervised reconstruction training for structured-prior guided traffic sign
# inpainting / 结构化先验引导交通标志补全的自监督重建训练.
#
# UNet and ControlNet are trained jointly; VAE, CLIP text encoder and CLIP image
# encoder stay frozen. See docs/en/03_training.md (docs/zh/03_training.md) for the
# full recipe and the hardware notes.
#
# Adapted from the HuggingFace diffusers ControlNet training example.
# Copyright 2025 The HuggingFace Inc. team. Licensed under the Apache License 2.0.

import config  # noqa: F401  -- sets HF env vars before transformers/diffusers load

import argparse
import itertools
import logging
import os
from pathlib import Path

import diffusers
import torch
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers.optimization import get_scheduler
from diffusers.utils import check_min_version
from tqdm.auto import tqdm

import bitsandbytes as bnb

from dataset import TrafficSignDataset, collate_fn
from loss import combined_edge_color_loss, pred_original_sample_train, snr_weighted_mse_loss
from model import get_models

logging.getLogger("httpx").setLevel(logging.WARNING)

check_min_version("0.36.0")

logger = get_logger(__name__)


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(
        description="Train the structured-prior guided traffic sign inpainting model.")

    # --- data (defaults come from config.py / TSI_* env vars) --------------------
    parser.add_argument("--data_file", type=str, default=config.DATA_FILE,
                        help="Preprocessed dataset .jsonl produced by data_processing/.")
    parser.add_argument("--embedding_file", type=str, default=config.TEXT_2_EMBEDDING_MAP_FILE,
                        help="Pickle mapping the JSON prompt to its CLIP text embedding.")
    parser.add_argument("--svg_dir", type=str, default=config.SVG_DIR,
                        help="Root of the SVG template library.")

    # --- base models -------------------------------------------------------------
    parser.add_argument("--pretrained_model_name_or_path", type=str, default=config.MODEL_BASE,
                        help="SD1.5 inpainting base model (repo id or local path).")
    parser.add_argument("--controlnet_model_name_or_path", type=str, default=config.MODEL_CONTROLNET,
                        help="ControlNet used to initialise the geometry branch.")

    # --- optimisation ------------------------------------------------------------
    parser.add_argument("--output_dir", type=str, default="checkpoints/full_v2")
    parser.add_argument("--seed", type=int, default=None, help="Seed for reproducible training.")
    parser.add_argument("--train_batch_size", type=int, default=1, help="Batch size per device.")
    parser.add_argument("--max_train_steps", type=int, required=True, help="Total optimiser steps.")
    parser.add_argument("--checkpointing_steps", type=int, default=10000)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None,
                        help='A path saved by --checkpointing_steps, or "latest".')
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--lr_scheduler", type=str, default="constant",
                        help='One of linear, cosine, cosine_with_restarts, polynomial, '
                             'constant, constant_with_warmup.')
    parser.add_argument("--lr_warmup_steps", type=int, default=500)
    parser.add_argument("--lr_num_cycles", type=int, default=1)
    parser.add_argument("--lr_power", type=float, default=1.0)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_epsilon", type=float, default=1e-08)
    parser.add_argument("--max_grad_norm", default=1.0, type=float)
    parser.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"],
                        help="Autocast dtype. The VAE and the dual-loss path stay fp32 regardless.")
    parser.add_argument("--dataloader_num_workers", type=int, default=0)

    # --- loss weights ------------------------------------------------------------
    parser.add_argument("--color_loss_weight", type=float, default=config.color_loss_weight)
    parser.add_argument("--sobel_loss_weight", type=float, default=config.sobel_loss_weight)

    # --- logging -----------------------------------------------------------------
    parser.add_argument("--logging_dir", type=str, default="logs")
    parser.add_argument("--report_to", type=str, default="tensorboard",
                        help='"tensorboard" (default), "wandb", "comet_ml" or "all".')
    parser.add_argument("--tracker_project_name", type=str, default="trafficsign_inpaint")

    return parser.parse_args(input_args) if input_args is not None else parser.parse_args()


def main(args):
    config.check_digit_font()

    logging_dir = Path(args.output_dir, args.logging_dir)
    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
    )

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    if args.seed is not None:
        set_seed(args.seed)

    if accelerator.is_main_process and args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    # --- models: train UNet + ControlNet, freeze the encoders --------------------
    noise_scheduler, tokenizer, text_encoder, vae, unet, image_encoder, controlnet = get_models(
        model_base=args.pretrained_model_name_or_path,
        model_controlnet=args.controlnet_model_name_or_path,
    )
    vae.requires_grad_(False)
    image_encoder.requires_grad_(False)
    unet.requires_grad_(True)
    controlnet.requires_grad_(True)

    # 8-bit AdamW: two full models in the optimiser would otherwise not fit on a 32GB V100
    params_to_optimize = itertools.chain(unet.parameters(), controlnet.parameters())
    optimizer = bnb.optim.AdamW8bit(
        params_to_optimize,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    # --- data -------------------------------------------------------------------
    train_dataset = TrafficSignDataset(args.data_file, args.embedding_file, args.svg_dir)
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=False,          # IterableDataset: the .jsonl is shuffled once at step5
        collate_fn=collate_fn,
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
        drop_last=True,
        pin_memory=True,
    )

    # See https://github.com/huggingface/diffusers/pull/8312 for the scaling rationale.
    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
        num_cycles=args.lr_num_cycles,
        power=args.lr_power,
    )

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # The VAE stays fp32: the dual-loss path (decode -> Lab / Sobel) is dominated by
    # fp16 quantisation noise otherwise, which is exactly what broke v1.
    # VAE 固定 fp32：双损失路径在 fp16 下量化噪声主导梯度（v1 的缺陷所在）。
    vae.to(accelerator.device, dtype=torch.float32)
    image_encoder.to(accelerator.device, dtype=weight_dtype)

    unet.to(dtype=torch.float32)
    controlnet.to(dtype=torch.float32)
    unet, controlnet, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        unet, controlnet, optimizer, train_dataloader, lr_scheduler
    )

    if accelerator.is_main_process:
        accelerator.init_trackers(args.tracker_project_name, config=dict(vars(args)))

    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimisation steps = {args.max_train_steps}")

    global_step = 0
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            dirs = [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new run.")
            args.resume_from_checkpoint = None
            initial_global_step = 0
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(args.output_dir, path))
            global_step = int(path.split("-")[1])
            initial_global_step = global_step
    else:
        initial_global_step = 0

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        disable=not accelerator.is_local_main_process,
    )

    while True:
        for step, batch in enumerate(train_dataloader):
            # Sanity check that every rank receives a different slice of the shard.
            if step < 3:
                print(f"step: {step} | GPU {accelerator.process_index} | idxs: {batch['idxs']} \t")

            with accelerator.accumulate(unet, controlnet):
                # Inpainting UNet input: [noisy latents | mask | masked image latents]
                mask = torch.nn.functional.interpolate(batch["inpaint_mask_imgs"], size=(64, 64))
                masked_image = batch["raw_imgs"] * (batch["inpaint_mask_imgs"] < 0.5)
                masked_image_latents = vae.encode(masked_image.float()).latent_dist.sample()
                masked_image_latents = (masked_image_latents * vae.config.scaling_factor).to(weight_dtype)

                latents = vae.encode(batch["raw_imgs"].float()).latent_dist.sample()
                latents = (latents * vae.config.scaling_factor).to(weight_dtype)

                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps).to(weight_dtype)

                # c_sem: precomputed CLIP text embedding of the JSON prompt
                encoder_hidden_states = batch["text_embeddings"].to(accelerator.device, dtype=weight_dtype)
                input_latents = torch.cat([noisy_latents, mask, masked_image_latents], dim=1).to(weight_dtype)

                # c_app: front-view template -> CLIP image embedding -> IP-Adapter
                image_embeds = image_encoder(
                    batch["ip_adapter_imgs"].to(accelerator.device, dtype=weight_dtype)  # [B, 3, 224, 224]
                ).image_embeds                                                            # [B, 1024]

                # c_geo: affine-aligned template -> ControlNet residuals
                controlnet_image = batch["controlnet_imgs"].to(dtype=weight_dtype)
                down_block_res_samples, mid_block_res_sample = controlnet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    controlnet_cond=controlnet_image,
                    conditioning_scale=1.0,
                    return_dict=False,
                )

                model_pred = unet(
                    input_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    added_cond_kwargs={"image_embeds": [image_embeds[:, None, :]]},
                    down_block_additional_residuals=[
                        sample.to(dtype=weight_dtype) for sample in down_block_res_samples
                    ],
                    mid_block_additional_residual=mid_block_res_sample.to(dtype=weight_dtype),
                    return_dict=False,
                )[0]

                if noise_scheduler.config.prediction_type == "epsilon":
                    target = noise
                elif noise_scheduler.config.prediction_type == "v_prediction":
                    target = noise_scheduler.get_velocity(latents, noise, timesteps)
                else:
                    raise ValueError(f"Unknown prediction type {noise_scheduler.config.prediction_type}")

                L1_loss = snr_weighted_mse_loss(
                    model_pred, target, timesteps, noise_scheduler, config.MIN_SNR_GAMMA)
                color_loss = torch.tensor(0.0, device=L1_loss.device)
                sobel_loss = torch.tensor(0.0, device=L1_loss.device)

                # Dual loss on low-noise steps only: decode predicted x0 back to pixels
                # and compare colour / edges inside the exact sign silhouette.
                valid_loss_idxes = timesteps < config.DUAL_LOSS_TIMESTEP_THRESHOLD
                if valid_loss_idxes.any():
                    pred_x0_valid = pred_original_sample_train(
                        noise_scheduler,
                        model_pred[valid_loss_idxes],
                        timesteps[valid_loss_idxes],
                        noisy_latents[valid_loss_idxes],
                    )
                    pred_imgs_valid = vae.decode(
                        pred_x0_valid.float() / vae.config.scaling_factor, return_dict=False)[0]
                    pred_imgs_valid = torch.clamp(pred_imgs_valid, -1.0, 1.0)

                    color_loss, sobel_loss = combined_edge_color_loss(
                        pred_imgs_valid,
                        batch["raw_imgs"][valid_loss_idxes],
                        batch["shape_mask_imgs"][valid_loss_idxes],
                    )

                loss = L1_loss + args.color_loss_weight * color_loss + args.sobel_loss_weight * sobel_loss

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(params_to_optimize, args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                if accelerator.is_main_process and global_step % args.checkpointing_steps == 0:
                    save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    accelerator.save_state(save_path)
                    logger.info(f"Saved state to {save_path}")

            logs = {
                "loss": loss.detach().item(),
                "L1": L1_loss.detach().item(),
                "color": color_loss.detach().item(),
                "sobel": sobel_loss.detach().item(),
            }
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)

            if global_step >= args.max_train_steps:
                break

        if global_step >= args.max_train_steps:
            break

    accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == "__main__":
    main(parse_args())
