# 1. Installation and environment

## Hardware

| | Minimum | Reference (what the paper used) |
|---|---|---|
| Inference | 1 CUDA GPU, ~10 GB | 1× Tesla V100-32GB — 8.81 s/case, 8.67 GB peak |
| Training | 1 CUDA GPU, 32 GB | 4× Tesla V100-32GB, ~4 days for 50k steps (10k steps ≈ 20 h) |
| Data pipeline | 1 CUDA GPU (SAM 2) + many CPU cores | 4 GPUs / 32 CPU workers |

Peak memory figures are `torch.cuda.max_memory_allocated`, which runs about 3 GB below
what `nvidia-smi` reports for the process (CUDA context + allocator cache). Do not mix
the two when comparing against other methods.

## System packages

```bash
# Debian / Ubuntu
apt install -y libcairo2 fonts-dejavu-core

# RHEL / CentOS / Fedora
dnf install -y cairo dejavu-sans-fonts
```

Both are load-bearing:

- **libcairo2** is what `cairosvg` rasterises the SVG templates with. Without it the
  import fails outright.
- **fonts-dejavu-core** provides `DejaVu Sans`, which the 22 speed-limit templates name
  explicitly in their `font-family`. If fontconfig has to fall back to a different face,
  the digit outlines shift by a pixel or two, both the appearance and the geometry prior
  change, and your outputs **will not match** the released reference images. This is not
  hypothetical — it is exactly the discrepancy we hit while preparing this release; see
  [06_svg_templates.md](06_svg_templates.md) and [08_reproducibility.md](08_reproducibility.md).

`src/config.py` checks this at startup (`check_digit_font()`) and prints a warning if
fontconfig does not resolve `DejaVu Sans` to itself. Verify manually with:

```bash
fc-match "DejaVu Sans:bold"      # should print a DejaVuSans-Bold.ttf
```

## Python packages

Install torch first, matched to your CUDA version, then the rest:

```bash
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

For the evaluation metrics (optional — only needed if you run `eval/`):

```bash
pip install -r requirements-eval.txt
```

Reference environment: Python 3.11.15, CUDA 12.8, torch 2.10.0, diffusers 0.39.0,
transformers 5.0.0, accelerate 1.12.0, bitsandbytes 0.50.0, kornia 0.8.2,
opencv 4.10.0, cairosvg 2.9.0, numpy 2.3.5.

`diffusers` and `transformers` are pinned to exact versions because the IP-Adapter
attention-processor API and the `StableDiffusionControlNetInpaintPipeline` signature have
both moved between releases.

The data pipeline additionally needs [SAM 2](https://github.com/facebookresearch/sam2),
which is not on PyPI — see [03_dataset.md](03_dataset.md). It is **not** needed for
inference, training, or evaluation.

## Base models from the Hub

On first run, three public repos are fetched into `$HF_HOME` (default `<repo>/hf_cache`).
Only the parts that are actually used get downloaded, so inference and training differ:

| Repo | Used for | Downloaded by |
|---|---|---|
| `stable-diffusion-v1-5/stable-diffusion-inpainting` | VAE, CLIP text encoder, tokenizer, scheduler config | inference + training |
| | 9-channel UNet weights (3.4 GB) — the training initialisation | training only |
| `h94/IP-Adapter` | CLIP image encoder (2.5 GB) + `ip-adapter_sd15.bin` | inference + training |
| `lllyasviel/sd-controlnet-canny` | ControlNet weights (1.4 GB) — the training initialisation | training only |

Inference pulls roughly 3.4 GB. It does **not** need the base UNet or the Canny ControlNet
weights, because our checkpoint supplies 100 % of both models; only their `config.json` is
read, and the modules are materialised straight from `weights/full_v2/`. Training adds
about 5 GB, since there those two files *are* the initialisation. See
[05_inference.md](05_inference.md) for how the pipeline is assembled.

## Environment variables

All of these are read by `src/config.py`; none are mandatory.

| Variable | Default | Purpose |
|---|---|---|
| `HF_HOME` | `<repo>/hf_cache` | Where the base models are cached |
| `HF_ENDPOINT` | — | Set to `https://hf-mirror.com` if the Hub is slow for you |
| `TSI_OFFLINE` | `0` | `1` → sets `HF_HUB_OFFLINE` + `TRANSFORMERS_OFFLINE`; use on air-gapped machines after the cache is warm |
| `TSI_CKPT` | `<repo>/weights/full_v2` | Directory holding `model.safetensors` + `model_1.safetensors` |
| `TSI_DATA_FILE` | `<repo>/samples/samples.jsonl` | Dataset `.jsonl` |
| `TSI_EMBEDDING_FILE` | `<repo>/samples/text_2_embedding.pkl` | Cached prompt embeddings (training only) |
| `TSI_SVG_DIR` | `<repo>/svg` | Template library root |

On a machine with no outbound network, warm the cache elsewhere, copy `hf_cache/` over,
then always run with `TSI_OFFLINE=1`. Without it `huggingface_hub` will try to reach the
Hub and fail with `RuntimeError: Cannot send a request, as the client has been closed.`

## Verifying the install

```bash
bash scripts/download_weights.sh
bash scripts/infer_samples.sh
```

A clean run ends with `PASSED: outputs match the reference.` If it does not, go to
[08_reproducibility.md](08_reproducibility.md) — it lists the failure modes we have
actually seen and how to tell them apart.
