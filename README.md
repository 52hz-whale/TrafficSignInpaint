# Structured-Prior-Guided Diffusion Inpainting with Physical Consistency for Traffic Sign Augmentation

Official implementation of *"面向交通标志数据增强的结构化先验引导物理一致性扩散补全"*
(**Structured Prior guided Diffusion Inpainting with Physical Consistency for Traffic Sign Augmentation**).

**[English](README.md) | [中文](README_zh.md)**

---

## What this is

General-purpose inpainting models fail on traffic-sign regions in a very specific way:
the digits come out garbled, the shape does not follow the perspective of the scene, and
the colour drifts. The root cause is a mismatch of abstraction level — a text prompt
cannot express *this* sign's geometry under *this* camera pose and *this* illumination.

This repository injects that missing information as three **orthogonal** priors into a
Stable Diffusion 1.5 Inpainting backbone:

| Prior | Carrier | Injection path |
|---|---|---|
| `c_sem` — semantics | JSON prompt, e.g. `{"type": "最高限速", "info": "60"}` | frozen CLIP text encoder → cross-attention |
| `c_app` — appearance | front-facing SVG template **filled with the colours measured in the target image** | CLIP **image** encoder → IP-Adapter decoupled cross-attention |
| `c_geo` — geometry | the same SVG template **affine-warped onto the fitted silhouette** | ControlNet branch |

plus a **physical-consistency dual loss** that closes the loop with the evaluation
metrics: CIELAB chroma `(a, b)` L1 for colour and Sobel-gradient L1 for edge structure,
both restricted to the analytically fitted shape mask and applied only on low-noise
timesteps (`t < 200`).

Trained self-supervised (reconstruction) on 1.67M in-house Amap street images, then
evaluated **zero-shot across data sources** on TT100K-2021 sign regions.

## Results

Released checkpoint `full_v2`, full TT100K-2021 test protocol (5182 cases; OCR on the
4601 speed-limit cases), all metrics computed **inside the repaint region only**:

| PSNR↑ | SSIM↑ | LPIPS↓ | FID↓ | ΔE2000↓ | EdgeIoU↑ | EdgeF1↑ | OCR exact↑ | CharAcc↑ | NED↑ |
|---|---|---|---|---|---|---|---|---|---|
| 15.53 | 0.5342 | 0.0393 | 4.22 | 12.40 | 0.0869 | 0.1441 | **91.09%** | 92.68% | 0.9273 |

For reference, the paper's ground-truth OCR ceiling on the same crop protocol is 97.75%,
and the paper reports 44.2% OCR exact-match for the strongest baseline (FLUX.1 Fill [dev],
12B) at 14× the inference cost. See the paper for the full 7-baseline comparison and the
leave-one-out ablation over the three priors and two loss terms.

At ~1.4B parameters the model runs in **8.81 s / case at 8.67 GB peak** on a single
V100-32GB (20 UniPC steps).

## Quick start

model files:   [www.modelscope.cn/models/whalewhale/TrafficSignInpaint](https://www.modelscope.cn/models/whalewhale/TrafficSignInpaint)

Needs one CUDA GPU with ≥10 GB. Three commands from a fresh clone:

```bash
# 1. system + python deps (read the header of requirements.txt first --
#    fonts-dejavu-core is NOT optional, see docs/en/06_svg_templates.md)
apt install -y libcairo2 fonts-dejavu-core
pip install -r requirements.txt

# 2. fetch the full_v2 weights into weights/full_v2/
bash scripts/download_weights.sh

# 3. run the 8 bundled samples and diff them against the reference outputs
bash scripts/infer_samples.sh
```

Step 3 prints a per-image pixel diff and exits non-zero if anything drifts:

```
  0_20.png   IDENTICAL        max=0    mean=0.000000 diff_px=0/262144
  ...
8 case(s): 8 identical, 0 within tolerance (<= 0), 0 mismatched, 0 missing
PASSED: outputs match the reference.
```

`samples/reference_outputs/` are the *actual archived outputs behind the paper's numbers*,
not a re-render, so a clean pass means your install reproduces the paper bit-for-bit.
See [docs/en/08_reproducibility.md](docs/en/08_reproducibility.md).

### The 8 bundled samples

Self-contained: the cropped image, the SAM 2 mask and the fitted shape are all embedded
in `samples/samples.jsonl`, so **no TT100K download is needed** to run them.

| Output | Sign type | Value | Shape | TT100K source (provenance only) |
|---|---|---|---|---|
| `0_20.png` | 最高限速 (speed limit) | 20 | ellipse | `test/46070.jpg` |
| `1.png` | 注意儿童 (children crossing) | – | triangle | `train/88700.jpg` |
| `2_40.png` | 解除限速 (end of limit) | 40 | ellipse | `train/29619.jpg` |
| `3_100.png` | 最高限速 | 100 | ellipse | `test/1642.jpg` |
| `4_120.png` | 最高限速 | 120 | ellipse | `train/10286.jpg` |
| `5.png` | 向右急弯路 (sharp curve right) | – | triangle | `other/72868.jpg` |
| `6_60.png` | 最低限速 (minimum speed) | 60 | ellipse | `train/3523.jpg` |
| `7.png` | 右侧合流标志三角 (merge from right) | – | triangle | `test/79937.jpg` |

Three triangles and five speed-limit ellipses, chosen to cover both shape branches and
all three speed-limit template families (`pl` / `pr` / `il`).

## Repository layout

```
src/                    training and inference (the final model only, no ablations)
  config.py               all paths, env vars, and the locked inference protocol
  dataset.py              jsonl record -> (image, mask, control image, IP-Adapter image)
  model.py                SD1.5-Inpainting + ControlNet + IP-Adapter assembly
  loss.py                 min-SNR MSE + CIELAB chroma L1 + Sobel L1
  train.py / infer.py
data_processing/        TT100K -> training .jsonl, step0..step5 + parallel drivers
svg/                    41 vector templates + the generator for the 22 speed-limit ones
eval/                   PSNR / SSIM / LPIPS / FID / ΔE2000 / EdgeIoU-F1 / OCR
samples/                8 ready-to-run cases + archived reference outputs
scripts/                download_weights.sh, infer_samples.sh, train.sh, verify_consistency.py
docs/en, docs/zh        full bilingual documentation
```

## Documentation

| | English | 中文 |
|---|---|---|
| Installation & environment | [01_installation](docs/en/01_installation.md) | [01_installation](docs/zh/01_installation.md) |
| Quick start & the 8 samples | [02_quickstart](docs/en/02_quickstart.md) | [02_quickstart](docs/zh/02_quickstart.md) |
| Dataset construction pipeline | [03_dataset](docs/en/03_dataset.md) | [03_dataset](docs/zh/03_dataset.md) |
| Training | [04_training](docs/en/04_training.md) | [04_training](docs/zh/04_training.md) |
| Inference | [05_inference](docs/en/05_inference.md) | [05_inference](docs/zh/05_inference.md) |
| SVG templates & the font trap | [06_svg_templates](docs/en/06_svg_templates.md) | [06_svg_templates](docs/zh/06_svg_templates.md) |
| Evaluation | [07_evaluation](docs/en/07_evaluation.md) | [07_evaluation](docs/zh/07_evaluation.md) |
| Reproducibility report | [08_reproducibility](docs/en/08_reproducibility.md) | [08_reproducibility](docs/zh/08_reproducibility.md) |

## Scope of this release

Released: the final training and inference code, the full data-processing pipeline, the
complete SVG template library with its generator, the evaluation metrics, the `full_v2`
weights, and 8 self-contained samples with archived reference outputs.

Not released: the baseline-comparison harness (each baseline has its own upstream repo
and licence), the ablation variants and their checkpoints, and the 1.67M-image in-house
training corpus. The pipeline in `data_processing/` reproduces the same record format
from any bbox-annotated sign dataset, and `scripts/train.sh` trains on it end to end.

## Citation

```bibtex
@article{li2026trafficsigninpaint,
  title   = {Structured Prior guided Diffusion Inpainting with Physical Consistency
             for Traffic Sign Augmentation},
  author  = {Li, Luo and Huang, Chongchong and Jia, Jun and Gao, Qiang and
             Liu, Xinlong and Yang, Gui and Cao, Liang},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License and acknowledgements

Code in this repository is released under [Apache-2.0](LICENSE).

Downstream components keep their own licences, which govern your use of them:
Stable Diffusion 1.5 Inpainting (CreativeML Open RAIL-M), IP-Adapter (Apache-2.0),
`sd-controlnet-canny` (CreativeML Open RAIL-M), SAM 2 (Apache-2.0, data pipeline only),
TT100K-2021 (research use per its own terms).

The SVG templates in `svg/` are **not our original artwork**: they are derived from the
"China road sign" set on Wikimedia Commons (most files still carry the upstream filename in
their `sodipodi:docname` attribute for traceability), and the shapes and colours they
depict are those specified by the Chinese national standard GB 5768.2 for road traffic
signs. Our contribution is the curation into 41 classes, the digit-injection generator,
and the runtime colour substitution. Verify the licence of the specific Commons files you
rely on before redistributing them. See
[docs/en/06_svg_templates.md](docs/en/06_svg_templates.md).

Built on [diffusers](https://github.com/huggingface/diffusers),
[IP-Adapter](https://github.com/tencent-ailab/IP-Adapter),
[ControlNet](https://github.com/lllyasviel/ControlNet) and
[SAM 2](https://github.com/facebookresearch/sam2).
