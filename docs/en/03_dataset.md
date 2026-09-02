# 3. Dataset construction pipeline

The pipeline turns a bbox-annotated sign dataset into the `.jsonl` that `train.py` and
`infer.py` consume. Every stage is a pure `jsonl -> jsonl` transform, and image payloads
travel inside the records as zlib+base64 blobs — so any stage can be re-run, sharded, or
inspected in isolation without a side-channel of image files.

The paper trains on 1.67M in-house Amap images (not released) and evaluates on
TT100K-2021. The code here is written against TT100K's annotation format; use it as-is for
TT100K, or adapt `step0` for your own labels — everything downstream is format-agnostic.

## One command

```bash
export SAM2_CHECKPOINT=/path/to/sam2.1_hiera_large.pt
export PYTHONPATH=/path/to/sam2                       # SAM 2 source checkout
export HF_HOME=/path/to/hf_cache                      # optional

bash data_processing/run_all_tt100k.sh /path/to/tt100k_2021 /path/to/output
```

`tt100k_root` must contain `annotations_all.json` and the `train/` `test/` `other/` image
folders, as shipped by the official TT100K-2021 release.

Tune worker counts for your machine:

```bash
CPU_WORKERS=64 GPU_WORKERS=8 bash data_processing/run_all_tt100k.sh <root> <out>
```

Steps 1, 3 and 4 are CPU-bound and scale with cores; step 2 is GPU-bound and scales with
GPU memory. `run_parallel.sh` round-robins workers across all visible GPUs and kills the
whole group on Ctrl+C.

Final artefacts:

```
<output>/step5_final/dataset.jsonl          the training / inference dataset
<output>/step5_final/text_2_embedding.pkl   cached CLIP text embeddings (training only)
```

## Prerequisite: SAM 2

Not on PyPI. Clone and install per its own instructions, then point the pipeline at it:

```bash
git clone https://github.com/facebookresearch/sam2 && cd sam2 && pip install -e .
# download sam2.1_hiera_large.pt from the SAM 2 repo
export SAM2_CHECKPOINT=$PWD/checkpoints/sam2.1_hiera_large.pt
export SAM2_CONFIG=configs/sam2.1/sam2.1_hiera_l.yaml     # default, usually fine
```

SAM 2 is needed **only** for the data pipeline. Inference, training and evaluation do not
import it.

## The six stages

### step0 — annotations → one flat record per instance

```bash
python step0_format_input.py <annotations_all.json> <output_dir>
# -> <output_dir>/step0_input/input.jsonl   {caption, img_path, bbox}
```

Class filtering happens here, and it is strict: only the **41 classes that have an SVG
template** survive — 22 speed-limit variants (`pl`/`pr`/`il` + a value that is legal under
the national standard) and 19 triangular warning classes. Everything else is dropped,
including speed values that do not exist in GB 5768.2 (e.g. a `pl15` annotation).

This is a hard constraint of the method, not a convenience: without a template there is
no appearance prior and no geometry prior, and the prompt embedding was never trained.
The vocabulary lives in `TYPES_WARNING`, `TYPES_LIMIT_PREFIX` and `TYPES_LIMIT_VALUES` in
`data_processing/tools.py`.

`caption` is emitted as a JSON string, e.g. `{"type": "最高限速", "info": "60"}`. The
structure is the point — the `info` field carries the value in a slot the model can
attend to separately from the class.

### step1 — random square crop

```bash
bash run_parallel.sh step1_crop.py <data_dir> 32
```

Crop side = **3× the longer bbox edge**; the position is randomised subject to the bbox
staying at least half its long edge away from the crop border; out-of-frame area is
zero-padded.

Note the crop is stored at its **native** size (which therefore varies per sample, from
~100 px for a distant sign to several hundred). The resize to 512×512 happens later, at
load time in `src/dataset.py`. Two consequences worth knowing:

- the sign always occupies the same *relative* scale (~1/3 of the frame) regardless of its
  pixel size in the source image, so the model never has to generalise over framing;
- small signs are **upsampled** into the 512² working resolution, which is exactly what
  makes this usable as small-object augmentation — the model synthesises detail at a
  resolution the original crop never had.

Randomising the position matters. If the sign always sat dead centre, the model would
learn the crop geometry as a shortcut instead of learning the sign — and would then fail
on any real image where the sign is not centred.

### step2 — SAM 2 segmentation

```bash
bash run_parallel.sh step2_sam.py <data_dir> 8
```

The annotation bbox is used as a **box prompt** to SAM 2 (`sam2.1_hiera_large`). No manual
clicking, so the whole corpus runs unattended. Output is a binary mask of the sign face.

### step3 — fit an analytic shape

```bash
bash run_parallel.sh step3_fit.py <data_dir> 32
```

| Class | Fit | Stored as |
|---|---|---|
| Warning (triangular) | `cv2.HoughLinesP` (threshold 25, minLineLength 50, maxLineGap 35), enumerate line triples, intersect, keep the triangle with the highest IoU against the SAM mask | 3 vertices |
| Speed-limit (circular) | `cv2.fitEllipse` on the largest contour | `(centre, axes, angle)` |

**Samples whose fit disagrees with the mask are dropped** — IoU < 0.90 for triangles,
< 0.93 for ellipses. A wrong geometry prior actively teaches the model the wrong
projection; one sample fewer is cheaper than that.

This fit is the geometry prior. Three vertices, or (centre, axes, angle), fully describe
how perspective projected the sign into this image, which is precisely the information a
text prompt cannot carry.

### step4 — measured dominant colours + digit orientation

```bash
bash run_parallel.sh step4_color.py <data_dir> 32
```

Two quantities are extracted, neither of which is recoverable from the label:

- **`color_result`** — inside the fitted silhouette, K-Means in Lab space (`K` = the
  number of standard colours for that class, 2–3; `n_init=20`, fixed seed) produces
  cluster centres, which are then matched **bijectively** to the class's standard colour
  names. The result is the colour *as actually observed under this illumination*, which is
  what makes the appearance prior lighting-aware instead of textbook-coloured. Colour
  schemes are in `TYPE_MAP_COLORS` (`color_estimate.py`): 最高限速 = black/white/red,
  最低限速 = blue/white, 解除限速 = black/white, warning = black/yellow.
- **`best_angle`** (speed-limit only) — the ellipse is rectified to a circle and the
  in-plane rotation of the digits is estimated from the minimum-area orientation of the
  digit-cluster pixels, so the template can be counter-rotated to match.

Samples whose orientation estimate is not unimodal, or that have too few digit pixels,
are dropped.

### step5 — merge, shuffle, precompute prompt embeddings

```bash
python step5_concat_and_embedding.py <data_dir>
```

Merges the shards, shuffles globally (so a sequential `IterableDataset` read is already
i.i.d.), and computes the CLIP text embedding for **every prompt in the closed
vocabulary** once, caching them in `text_2_embedding.pkl`.

Because the vocabulary is closed, training never has to run the text encoder — it is
simply absent from the training-time memory budget. Inference does not need this pickle at
all (the released `samples/text_2_embedding.pkl` is bundled only so a training smoke test
works out of the box).

## Inspecting the result

```bash
python data_processing/visualize_dataset.py <data_dir>/step5_final/dataset.jsonl ./svg ./vis_out
```

Renders, per sampled record, six columns side by side: the crop, the rectangular repaint
mask, the exact shape mask, the masked input, the recoloured front-view template (`c_app`)
and the affine-warped template (`c_geo`). Run this before committing GPU-days to training:
a systematic geometry or colour error is obvious here and invisible in the loss curve.

## Record format

One JSON object per line. `<blob>` denotes `{"data": <base64 of zlib-compressed bytes>,
"dtype": ..., "shape": ...}`, decoded by `decode_array_from_json` in `src/dataset.py`.

| Field | Added in | Content |
|---|---|---|
| `caption` | step0 | JSON prompt string |
| `img_path` | step0 | source image path |
| `bbox` | step0 | `[x1, y1, x2, y2]` in the original image |
| `crop_box` | step1 | the crop window in the original image |
| `bbox_in_crop` | step1 | the bbox in crop coordinates (native crop size, **not** 512) |
| `crop_img` | step1 | `<blob>` S×S×3 uint8, S = 3× the longer bbox edge |
| `sam_mask` | step2 | `<blob>` S×S bool |
| `mask_param` | step3 | 3 vertices, or `[centre, axes, angle]` — in crop coordinates |
| `color_result` | step4 | `{standard colour name: measured RGB}` |
| `best_angle` | step4 | digit rotation in degrees (speed-limit only) |

`src/dataset.py::trafficsign_preprocess()` is the single consumer of this format; read it
if you are generating records by hand.

## Adapting to another dataset

Replace `step0_format_input.py` with something that emits `{caption, img_path, bbox}` and
keep the rest. Requirements on your labels:

1. An axis-aligned bbox per sign instance.
2. A class that maps onto one of the 41 supported templates — or add your own template to
   `svg/` and register it in `tools.py`. New classes need training; the released weights
   have never seen them.
3. Triangular or circular sign faces. `step3` has no other fitter; rectangular or
   octagonal signs need a new fit and a new affine map in `src/dataset.py`.
