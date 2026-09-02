# 4. Training

## What gets trained

| Component | Source | Trained |
|---|---|---|
| UNet (9-channel input) | `stable-diffusion-v1-5/stable-diffusion-inpainting` | ✅ fully fine-tuned |
| ControlNet | initialised from `lllyasviel/sd-controlnet-canny` | ✅ fully fine-tuned |
| IP-Adapter (image projection + decoupled cross-attention) | `h94/IP-Adapter`, SD1.5 version | ✅ trained with the UNet |
| VAE | SD1.5 Inpainting | ❄️ frozen |
| CLIP text encoder | SD1.5 Inpainting | ❄️ frozen, embeddings precomputed offline |
| CLIP image encoder | shipped with IP-Adapter | ❄️ frozen |

Two files are saved per checkpoint, in `accelerate` order:

```
checkpoint-50000/model.safetensors     UNet + IP-Adapter, 3.53 GB
checkpoint-50000/model_1.safetensors   ControlNet, 1.45 GB
checkpoint-50000/optimizer.bin         2.53 GB, only needed to resume
```

## Command

```bash
bash scripts/train.sh <dataset.jsonl> <text_2_embedding.pkl> [output_dir]
```

Defaults to 4 GPUs; override:

```bash
NUM_GPUS=8 GPUS=0,1,2,3,4,5,6,7 bash scripts/train.sh data.jsonl emb.pkl runs/my_run
```

**If you change `NUM_GPUS`, adjust `--gradient_accumulation_steps` to keep the effective
batch at 16** (`train_batch_size 1 × grad_accum × NUM_GPUS`). Silently training at a
different effective batch is the easiest way to get numbers that do not match the paper.

Smoke test on the bundled 8-sample set, single GPU, a handful of steps:

```bash
cd src && python train.py \
    --data_file ../samples/samples.jsonl \
    --embedding_file ../samples/text_2_embedding.pkl \
    --output_dir /tmp/smoke --max_train_steps 20 --checkpointing_steps 20
```

This only proves the plumbing works — 8 records cannot train anything.

## Hyperparameters (the paper's configuration)

| Item | Value |
|---|---|
| Optimiser | 8-bit AdamW, β=(0.9, 0.999), weight decay 1e-2, eps 1e-8 |
| Learning rate | 1e-5, constant |
| Gradient clipping | `max_grad_norm = 1.0` |
| Mixed precision | fp16 (dual-loss path forced to fp32) |
| Parallelism | 4× V100-32GB data parallel via `accelerate` |
| Batch | 1 per device × grad accum 4 → effective 16 |
| Steps | 50 000 (≈ 800k samples seen) |
| Checkpointing | every 10 000 steps |
| Resolution | 512×512 |
| Noise schedule | SD1.5 default (1000 steps, ε-prediction) |
| Base loss weighting | min-SNR-γ, γ = 5 |
| Dual loss weights | λ_lab = λ_sobel = 3e-3 |
| Dual loss window | t < 200 |
| Dual loss scope | the analytically fitted shape mask |

`scripts/train.sh` encodes all of this. The knobs are in `src/config.py`
(`color_loss_weight`, `sobel_loss_weight`, `DUAL_LOSS_TIMESTEP_THRESHOLD`,
`MIN_SNR_GAMMA`) and as CLI flags on `train.py`.

Measured: 10 000 steps ≈ 20 h on 4× V100-32GB, so a full 50k run is about 4 days.

## The loss

Three terms, in `src/loss.py`:

```
L = L_minSNR-MSE  +  λ_lab · L_lab  +  λ_sobel · L_sobel
```

**`L_minSNR-MSE`** — the standard ε-prediction MSE, weighted by
`min(SNR(t), γ) / SNR(t)` with γ=5. Without this the high-SNR (low-noise) steps dominate
the gradient and the fine detail that actually matters here trains slowest.

**`L_lab`** — L1 on the CIELAB chroma channels `(a, b)` of the decoded `x̂₀` against the
target. Lightness `L` is deliberately excluded: shading is scene information the model
should keep free, chroma is the regulated quantity. Mirrors the ΔE2000 metric.

**`L_sobel`** — L1 on the Sobel gradient magnitude of the `L` channel. Mirrors the
Edge IoU / F1 metrics.

Two design decisions are load-bearing:

- **Both auxiliary terms only fire on `t < 200`.** Above that, the decoded `x̂₀` is still
  mostly noise; a colour or edge loss on it is gradient noise pointed at nothing.
- **Both are masked by the exact fitted silhouette**, not the rectangular repaint box.
  Constraining the background inside the box would fight the reconstruction objective.

Each auxiliary term is deliberately paired with an external evaluation metric, so no term
can improve without that improvement being observable in the reported numbers. See the
paper's ablation for the isolated contribution of each.

Weight calibration: on low-noise steps the min-SNR L1 term sits around 0.01–0.05, while
raw `L_lab ≈ 2.7` and `L_sobel ≈ 1.1`. At 3e-3 their contributions land at ~0.008 and
~0.003 — same order of magnitude, so neither dominates nor vanishes.

## Precision: read this before "optimising" it

**The VAE stays fp32, always.** On V100 the fp16 path overflows in `AdaLayerNorm` and
produces NaNs. This is hard-coded in `src/model.py` and is not a conservatism to be tuned
away — the rest of the model runs in fp16 as configured, and the VAE is a small fraction
of the compute.

Inference likewise runs the whole pipeline in fp32; see [05_inference.md](05_inference.md).

`bitsandbytes` AdamW8bit is what makes the optimiser state fit alongside a fully
fine-tuned UNet *and* ControlNet on a 32 GB card. On an 80 GB card you can switch to
regular AdamW, but expect slightly different numerics.

## Resuming

```bash
cd src && python train.py ... --resume_from_checkpoint /path/to/checkpoint-30000
```

Needs `optimizer.bin`, which the release does not ship (2.53 GB, and useless without the
in-house corpus). Resuming only works from checkpoints you produced yourself.

## Logging

TensorBoard by default, under `<output_dir>/logs`:

```bash
tensorboard --logdir <output_dir>/logs
```

Switch with `--report_to wandb`. The three loss terms are logged separately — watch them
individually, because a rising `L_sobel` under a falling total is a real failure mode
(the model trading edge fidelity for background reconstruction) that the total hides.

## Training on your own data

1. Build the dataset — [03_dataset.md](03_dataset.md).
2. Confirm `step5` produced `text_2_embedding.pkl` covering every prompt in your data.
   A missing key raises at load time, not at step 40 000.
3. Sanity-check the priors visually with `visualize_dataset.py`.
4. Start from the released `full_v2` weights rather than the SD1.5 base if your domain is
   at all close — `--pretrained_model_name_or_path` takes the base repo, and you load
   `full_v2` on top the same way `infer.py` does.
