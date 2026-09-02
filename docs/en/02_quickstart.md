# 2. Quick start and the 8 bundled samples

## Three commands

```bash
apt install -y libcairo2 fonts-dejavu-core     # see 01_installation.md
pip install -r requirements.txt
bash scripts/download_weights.sh               # -> weights/full_v2/
bash scripts/infer_samples.sh                  # infer + pixel-diff, exits non-zero on drift
```

Expected tail:

```
[infer] 8 case(s) | shard 0/1
[infer] protocol: gs=3.0 ip=1.0 cn=0.75 steps=20 scheduler=unipc seed=42
  [1/8] 0_20.png  (6.0s)
  ...
[infer] done: 8 generated, 44.1s total, 5.52s/case

===== consistency check against samples/reference_outputs/ =====
  0_20.png   IDENTICAL        max=0    mean=0.000000 diff_px=0/262144
  ...
8 case(s): 8 identical, 0 within tolerance (<= 0), 0 mismatched, 0 missing
PASSED: outputs match the reference.
```

Overrides:

```bash
CUDA_DEVICE=cuda:1 PYTHON_BIN=/path/to/python bash scripts/infer_samples.sh out/
TSI_CKPT=/path/to/checkpoint-50000 bash scripts/infer_samples.sh    # weights elsewhere
```

## What is in `samples/`

```
samples/
  samples.jsonl            8 records, self-contained (725 KB)
  manifest.json            per-sample metadata + the locked inference protocol
  text_2_embedding.pkl     cached CLIP text embeddings for all 41 prompts (9.7 MB)
  raw_pics/                the 512x512 crop fed to the model         (8 png)
  mask_pics/               binary repaint mask, 255 = repainted area  (8 png)
  reference_outputs/       archived model outputs behind the paper's numbers (8 png)
  consistency_report.json  our own verification run of the above
```

Each line of `samples.jsonl` is a complete, standalone case: the crop, the SAM 2 mask and
the fitted geometry are all embedded as zlib+base64 blobs. **No TT100K download is
required.** The `img_path` field is a relative path kept purely for provenance; nothing
reads it at inference time.

Crops are stored at their native size (3× the longer bbox edge, 108–304 px across these 8
cases) and resized to 512×512 at load time by `src/dataset.py`.

Fields per record:

| Field | Meaning |
|---|---|
| `caption` | the JSON prompt, e.g. `{"type": "最高限速", "info": "60"}` |
| `crop_img` | the crop, native size (zlib+base64) |
| `sam_mask` | SAM 2 binary mask of the sign (zlib+base64) |
| `bbox`, `crop_box`, `bbox_in_crop` | annotation box in the original image / crop window / box in crop coords |
| `mask_param` | the fit: 3 vertices for a triangle, `(centre, axes, angle)` for an ellipse |
| `color_result` | measured dominant colour per standard colour name |
| `best_angle` | in-plane rotation of the digits, speed-limit signs only |
| `img_path` | relative source path in TT100K, provenance only |

`manifest.json` additionally records, per sample, the mapping from our output filename to
the filename in the paper's archive (they differ because the 8 cases were re-indexed
0..7), the sign type, the value, the shape branch, and a one-line note in English and
Chinese.

## The 8 cases and why these 8

| Output | Paper archive | Sign type | Value | Shape | Template family |
|---|---|---|---|---|---|
| `0_20.png` | `0_20.png` | 最高限速 | 20 | ellipse | `pl` (max speed) |
| `1.png` | `1.png` | 注意儿童 | – | triangle | warning |
| `2_40.png` | `3_40.png` | 解除限速 | 40 | ellipse | `pr` (end of limit) |
| `3_100.png` | `5_100.png` | 最高限速 | 100 | ellipse | `pl`, 3 digits |
| `4_120.png` | `10_120.png` | 最高限速 | 120 | ellipse | `pl`, 3 digits |
| `5.png` | `15.png` | 向右急弯路 | – | triangle | warning, mirrored pair |
| `6_60.png` | `54_60.png` | 最低限速 | 60 | ellipse | `il` (min speed, white on blue) |
| `7.png` | `80.png` | 右侧合流标志三角 | – | triangle | warning, mirrored pair |

The set is deliberate, not random:

- **Both shape branches.** 3 triangles exercise the Hough-intersection fit and the
  three-vertex affine map; 5 ellipses exercise `fitEllipse` and the circle→ellipse map.
- **All three speed-limit template families.** `pl` 最高限速 (black digits / white face /
  red ring), `pr` 解除限速 (black / white, diagonal slash), `il` 最低限速 (white on blue)
  are separate base templates with different digit anchors and colour schemes — see
  `TYPE_MAP_COLORS` in `data_processing/color_estimate.py`.
- **1-, 2- and 3-digit values**, because `calc_fs()` shrinks the font by digit count and
  3-digit cases are where digit fidelity is hardest.
- **Two mirrored warning classes** (`向右急弯路`, `右侧合流`), whose left/right variants
  are distinct classes — a horizontal flip would silently change the semantics.

## Output layout

`src/infer.py` writes three parallel directories, the same layout `eval/` consumes:

```
<output_dir>/
  raw_pics/      <name>.png   the input crop (ground truth)
  mask_pics/     <name>.png   binary repaint mask, 255 = repainted region
  inpaint_pics/  <name>.png   the generated result
```

`mask_pics/` holds the mask itself, not a masked preview — every metric in `eval/`
treats its non-zero pixels as the region to score, so all numbers are computed inside the
repaint region only. The mask is the annotation box dilated by 5 px (`BBOX_SHIFT` in
`src/dataset.py`), i.e. rectangular; the *exact* silhouette is used by the training loss,
not by evaluation.

Filenames are `{line_index}.png`, or `{line_index}_{value}.png` for speed-limit signs.
The numeric suffix **is** the OCR ground truth — `eval/metrics/compute_ocr_accuracy.py`
parses it straight out of the filename, so do not rename these files.

## Running your own images

Two options:

1. **Full pipeline** (recommended, and what the paper does): put your images and a
   TT100K-style `annotations_all.json` through `data_processing/` — see
   [03_dataset.md](03_dataset.md) — then point `--data_file` at the resulting `.jsonl`.
2. **Hand-built records**: write your own `.jsonl` with the fields above. You need a
   binary sign mask and a shape fit; `data_processing/step2_sam.py` and `step3_fit.py`
   are the reference implementations for both. The class must be one of the 41 with a
   template in `svg/` (listed in `data_processing/tools.py`).

Either way the prompt vocabulary is closed. A class without a template has no appearance
or geometry prior, and the model has never seen its prompt embedding.
