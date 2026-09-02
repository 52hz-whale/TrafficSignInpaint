# 8. Reproducibility

## What we verified, and how

Diffusion sampling is deterministic given a seed, so "reproducible" here means something
stronger than "similar numbers": on the same hardware and library versions, this released
code produces the **byte-identical** images behind the paper's results.

`samples/reference_outputs/` is not a re-render made for this release. Those 8 PNGs were
copied out of the paper's evaluation archive (`ours_full_v2/inpaint_pics`, renamed to the
0..7 sample indices), so if your run matches them, your environment reproduces the paper.

We ran that check on all three output directories:

| Directory | Compared against | Result |
|---|---|---|
| `inpaint_pics/` | archived model outputs | 8/8 IDENTICAL, max abs diff 0 |
| `raw_pics/` | archived inputs | 8/8 IDENTICAL |
| `mask_pics/` | archived repaint masks | 8/8 IDENTICAL |

and then through the metric code:

| case | PSNR here | PSNR archive | SSIM here | SSIM archive |
|---|---|---|---|---|
| `0_20.png` | 15.6597 | 15.6597 | 0.5841 | 0.5841 |
| `1.png` | 15.2800 | 15.2800 | 0.6379 | 0.6379 |
| `2_40.png` | 11.3279 | 11.3279 | 0.2995 | 0.2995 |
| `3_100.png` | 19.3787 | 19.3787 | 0.5952 | 0.5952 |
| `4_120.png` | 17.7388 | 17.7388 | 0.5306 | 0.5306 |
| `5.png` | 17.3134 | 17.3134 | 0.6717 | 0.6717 |
| `6_60.png` | 20.6830 | 20.6830 | 0.8379 | 0.8379 |
| `7.png` | 19.0517 | 19.0517 | 0.7345 | 0.7345 |

So the chain is closed end to end: same inputs → same masks → same generated pixels → same
metric values as the paper reports.

`samples/consistency_report.json` is the machine-readable output of the image comparison.
The measured run: 8 cases, 45.0 s total, 5.6 s/case, 8.67 GB peak on a V100-SXM2-32GB.

## Running the check yourself

```bash
bash scripts/infer_samples.sh                 # infer + diff, exits non-zero on drift
```

or in two steps, which is what you want when investigating a mismatch:

```bash
python src/infer.py --output_dir outputs/check --overwrite
python scripts/verify_consistency.py \
    --generated outputs/check/inpaint_pics \
    --reference samples/reference_outputs \
    --save_json outputs/check/report.json
```

Per-image output looks like:

```
  0_20.png   IDENTICAL   max=0  mean=0.000000  diff_px=0/262144
```

Useful flags:

- `--tolerance N` — accept a per-pixel absolute deviation up to N (0–255). Default 0, i.e.
  byte-exact. Use this on different GPU architectures, where a handful of
  least-significant-bit differences are expected and harmless.
- `--name_map map.json` — a `{reference name: generated name}` mapping, for comparing
  against a directory that uses different filenames (this is how we matched the paper's
  archive indices to the sample indices).
- `--save_json` — write the full report.

Interpreting the numbers matters more than the pass/fail:

| Observation | Meaning |
|---|---|
| `max=0` | byte-exact, nothing to investigate |
| `max` ≤ 3, `diff_px` spread thinly over the image | numerical noise from a different GPU/cuDNN/PyTorch version |
| `max` large, `diff_px` concentrated on the sign's digits | a **conditioning** difference, almost always the font |
| `max` large, differences everywhere | wrong weights, wrong protocol, or a different scheduler |

A tolerance-based pass is a weaker claim than byte-exact. If you report reproduction, report
which one you got.

## Failure modes we actually hit

Every entry below is a real failure from preparing this release, not a hypothetical.

### 1. Font fallback — the subtle one

**Symptom.** 5 of 8 outputs mismatched. All 5 were speed-limit signs; all 3 warning signs
were byte-exact. The mismatching images looked completely fine.

**Cause.** The speed-limit templates draw digits as an SVG `<text>` node. The original
templates named `Arial`, which was never installed, so fontconfig fell back — at the time
the references were generated, to DejaVu Sans. Months later the machine had acquired
`liberation-fonts`, the fallback target changed to Liberation Sans, digit outlines shifted a
pixel or two, and both the appearance and geometry priors changed with them.

**Fix.** Templates now name `DejaVu Sans` explicitly, `config.check_digit_font()` warns at
startup, and `fonts-dejavu-core` is a documented dependency. See
[06_svg_templates.md](06_svg_templates.md).

**Diagnostic.** Warning-sign cases pass while speed-limit cases fail → it is the font.

```bash
fc-match "DejaVu Sans:bold"                                  # must resolve to DejaVu
grep -o 'font-family="[^"]*"' svg/limit_num_svg/最高限速_60.svg
```

### 2. Wrong Python interpreter

**Symptom.** `SyntaxError: Non-ASCII character '\xe6' in file infer.py on line 1`.

**Cause.** `python` on the machine was Python 2. The docstrings are UTF-8 bilingual.

**Fix.** Use the interpreter of the environment you installed into.
`scripts/infer_samples.sh` takes `PYTHON_BIN=/path/to/python`; `scripts/train.sh` goes
through `accelerate launch`, so activate the environment first and it picks up the right
interpreter itself.

### 3. `HF_HOME` not pointing at the cache

**Symptom.** `OSError: Cannot load model stable-diffusion-v1-5/stable-diffusion-inpainting:
model is not cached locally...`

**Cause.** `TSI_OFFLINE=1` forbids network access, and `HF_HOME` defaulted to an empty
`<repo>/hf_cache` rather than the directory that actually holds the base models.

**Fix.** `export HF_HOME=/path/to/real/cache`, or drop `TSI_OFFLINE=1` and let it download.

### 4. Mask semantics

**Symptom.** Metrics computed without error but wrong: PSNR ~36 dB instead of ~17 dB.

**Cause.** `mask_pics/` was being written as a *masked preview* (the crop with the repaint
region blacked out) instead of the binary mask. Every metric selects `mask > 0`, so this
silently inverted the region and scored the untouched background.

**Fix.** `infer.py` writes the binary mask (255 = repaint region), which is also what the
paper's archive contains — hence the `mask_pics` row in the verification table above.

**Diagnostic.** A suspiciously *good* PSNR is the tell. The mask should be ~11–18% non-zero
on these crops; if it is ~85%, it is inverted.

## What is and is not expected to be exact

| | Expectation |
|---|---|
| Same machine, same versions | byte-identical |
| Same GPU architecture, different PyTorch/cuDNN | typically byte-identical, occasionally max diff 1–2 |
| Different GPU architecture (A100 vs V100, etc.) | small LSB differences; use `--tolerance 2` and expect metric values to move in the 4th decimal |
| CPU inference | not tested, not supported |
| Different `guidance_scale` / steps / scheduler / seed | completely different images, by design |

Note the release ships a **checkpoint**, not a training run: retraining from scratch will
not reproduce these weights bit-for-bit (data order, cuDNN non-determinism, 8-bit optimiser
state). Reproducibility claims here are about inference from the released weights, which is
what the reported numbers depend on.

## Fixed seed, and its limits

`seed = 42` is fixed at the protocol level, and `infer.py` re-seeds the generator **per
case**, so a case's output does not depend on how many cases ran before it, or on whether it
was shard 0 of 1 or shard 3 of 4. That is what makes multi-GPU sharding safe to compare
against a single-GPU run.

The flip side: one seed is one sample from the model. Reported metrics are single-seed
numbers, and per-case appearance varies with the seed even though quality does not. If you
need error bars, run several seeds explicitly — do not read a single-seed difference of a
few hundredths as a real effect.
