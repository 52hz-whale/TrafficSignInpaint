# 7. Evaluation

## Command

```bash
# CPU metrics — can run while a GPU is still busy generating
python eval/eval_subset.py --data_dir outputs/samples \
    --save_json outputs/samples/metrics.json \
    --metrics psnr,ssim,delta_e,edge,ocr

# GPU metrics — merged into the same JSON afterwards
python eval/eval_subset.py --data_dir outputs/samples \
    --save_json outputs/samples/metrics.json \
    --metrics lpips,fid
```

`--data_dir` is an inference output directory, i.e. `{raw_pics, mask_pics, inpaint_pics}` —
exactly what `src/infer.py` writes, no conversion step. Results are **merged** into
`--save_json`, never overwritten, so the two groups above can run in either order, and a
single expensive metric can be re-run without redoing the rest.

Extra dependencies: `pip install -r requirements-eval.txt` (scikit-image, lpips,
paddleocr + paddlepaddle). Only the OCR metric needs Paddle; skip it and the rest works
without.

## Everything is scored inside the mask

Every metric except FID takes `use_mask=True`: pixels are selected where
`mask_pics/<name>.png > 0`, which is the repaint region.

This is the only honest comparison target. Outside the mask the image is a reconstruction
of pixels the model was given, so including it inflates every metric — on the 8 bundled
samples, PSNR reads 17.05 dB inside the mask and 36.7 dB outside it. If you compare against
numbers from another paper, check which region they scored before concluding anything.

The mask used is the annotation box dilated by 5 px (rectangular), *not* the exact fitted
silhouette. The silhouette is used by the training loss; evaluation deliberately keeps the
looser box so that the seam between generated sign and surrounding scene is also scored.

## The seven metrics

| Metric | Implementation | What it is for |
|---|---|---|
| PSNR ↑ | `compute_psnr.py`, MSE over masked pixels | pixel fidelity |
| SSIM ↑ | `compute_ssim.py`, SSIM map over the full image, averaged over masked pixels only | structural similarity without window artefacts at the mask border |
| LPIPS ↓ | `compute_lpips.py`, AlexNet backbone; non-mask pixels of both images are replaced by GT so only the repaint region contributes | perceptual distance |
| FID ↓ | `compute_fid.py`, Inception-v3 pool3, `raw_pics` vs `inpaint_pics` | distribution realism; **mask not applicable**, and it is a set-level number that is meaningless on a handful of images |
| ΔE2000 ↓ | `compute_delta_e.py`, vectorised CIEDE2000 in Lab | colour fidelity — pairs with the `L_lab` training term |
| Edge IoU / F1 ↑ | `compute_edge_iou.py`, Canny (50, 150) on both images, compared inside the mask | structural fidelity — pairs with the `L_sobel` training term |
| OCR accuracy ↑ | `compute_ocr_accuracy.py`, PaddleOCR | the task-level question: is the sign *readable and correct* |

The last three exist because PSNR/SSIM/LPIPS/FID cannot answer the question this paper is
about. A sign whose digits read `80` instead of `60` is a *worse-than-useless* training
sample for a downstream detector, but it costs almost nothing in PSNR. ΔE2000, Edge IoU and
OCR accuracy are each paired with a training term, which is what closes the loop between
what the loss optimises and what the evaluation reports.

Absolute values need context: PSNR ~15 dB and Edge IoU ~0.09 look poor by inpainting
standards, but they are computed on a hard masked region where the model must *synthesise*
a sign, not copy one — the meaningful comparison is against the baselines under the same
protocol, not against a mental scale calibrated on whole-image inpainting.

## The OCR protocol

Worth reading before you trust or compare the number.

- **Ground truth comes from the filename.** `{idx}_{value}.png` → `value`. Files with no
  `_value` suffix (warning signs) are skipped, so OCR is reported over speed-limit cases
  only — 4601 of the 5182 test cases for the released model.
- **The crop is the mask bounding box + 10 px**, not the full image. Without this the OCR
  engine reads any text in the scene.
- **Digit-only, match-any.** Every recognised line is split into tokens, non-numeric
  characters are stripped, `"5.0"` normalises to `"5"`, and the case counts as correct if
  the ground-truth number appears among the numeric tokens. Char accuracy and NED use the
  numeric token with the smallest edit distance to the ground truth.

The match-any rule is not leniency, it is a fix. The earlier protocol concatenated all
recognised text before matching, so a correct generation was scored wrong whenever an
adjacent sign or background text entered the crop. Measured on *real* TT100K photographs,
that protocol capped out at **71.9%** — you could not have scored above it with a perfect
generator. Under the digit-only protocol the same real-image ceiling is **97.75%**, so the
metric now measures the generator rather than the OCR engine's tolerance for clutter.

Report the ceiling alongside the score. `91.09%` against a `97.75%` real-photo ceiling is a
different claim from `91.09%` against 100%.

## Released model, full TT100K-2021 test set

`weights/full_v2`, 5182 cases (OCR over the 4601 speed-limit ones):

| PSNR↑ | SSIM↑ | LPIPS↓ | FID↓ | ΔE2000↓ | EdgeIoU↑ | EdgeF1↑ | OCR↑ | CharAcc↑ | NED↑ |
|---|---|---|---|---|---|---|---|---|---|
| 15.53 | 0.5342 | 0.0393 | 4.22 | 12.40 | 0.0869 | 0.1441 | **91.09%** | 92.68% | 0.9273 |

## Verifying your evaluation setup

The 8 bundled samples are a subset of that test set, so you can check the evaluation path
end to end without the full dataset:

```bash
bash scripts/infer_samples.sh outputs/samples
python eval/eval_subset.py --data_dir outputs/samples \
    --save_json outputs/samples/metrics.json --metrics psnr,ssim,delta_e,edge
```

Expected on the 8 samples (V100, DejaVu Sans installed):

```
psnr    17.0541
ssim     0.6114
delta_e 10.7677   (median 9.7703, p90 15.2889)
edge_iou 0.0790   edge_f1 0.1451
```

These are 8-case numbers and differ from the full-set table above — that is expected. What
should match *exactly* is per-image values, which we verified against the paper's archived
`metrics.json`:

| case | PSNR (this code) | PSNR (paper archive) | SSIM (this code) | SSIM (paper archive) |
|---|---|---|---|---|
| `0_20.png` | 15.6597 | 15.6597 | 0.5841 | 0.5841 |
| `1.png` | 15.2800 | 15.2800 | 0.6379 | 0.6379 |
| `2_40.png` | 11.3279 | 11.3279 | 0.2995 | 0.2995 |
| `3_100.png` | 19.3787 | 19.3787 | 0.5952 | 0.5952 |
| `4_120.png` | 17.7388 | 17.7388 | 0.5306 | 0.5306 |
| `5.png` | 17.3134 | 17.3134 | 0.6717 | 0.6717 |
| `6_60.png` | 20.6830 | 20.6830 | 0.8379 | 0.8379 |
| `7.png` | 19.0517 | 19.0517 | 0.7345 | 0.7345 |

All 8 cases agree to four decimals — see [08_reproducibility.md](08_reproducibility.md) for
the full evidence chain, including the byte-exact image comparison.

Do not evaluate FID on 8 images. It needs thousands of samples per set to mean anything;
on 8 it will return a number, and that number will be noise.

## Baselines

The comparison code for the baseline models is **not** part of this release — those are
third-party models with their own licences and weights, and reproducing our numbers for
them means running their code, not ours. The paper's Table 2 documents the settings used.
Everything you need to evaluate *this* model under the exact protocol is here.
