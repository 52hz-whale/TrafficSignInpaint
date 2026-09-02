# 6. The SVG template library

## Why vectors

The template library is the artefact that makes the two visual priors possible. A raster
sign image would have to be resampled twice — once to the front-view canvas, once through
the affine warp onto the fitted geometry — and would arrive at the model with soft,
resampling-blurred digit strokes. Vector text is rasterised **once**, after the geometry is
known, so the edges the ControlNet sees are as sharp as the geometry allows at any sign
scale. That matters most exactly where the task is hardest: three-digit values on a sign
80 px wide in the source image.

```
svg/
  warning_svg/         19 triangular warning templates, one per class
  limit_svg/            3 base speed-limit templates, no digits
  limit_num_svg/       22 speed-limit templates, digits injected
  generate_limit_num_svg.py
```

41 templates total = 19 + 22, and 41 is exactly the class vocabulary the released model
supports (`TYPES_WARNING`, `TYPES_LIMIT_PREFIX` × `TYPES_LIMIT_VALUES` in
`data_processing/tools.py`). The file name **is** the lookup key: `src/dataset.py` resolves
`{"type": "最高限速", "info": "60"}` to `svg/limit_num_svg/最高限速_60.svg`, so renaming a
template silently removes a class.

## Generating the speed-limit templates

```bash
cd svg && python generate_limit_num_svg.py     # rewrites limit_num_svg/ in place
```

Three base templates → 22 files:

| Base | Values | Digit anchor (x, y) | Base font | Digit colour |
|---|---|---|---|---|
| `最高限速.svg` (max speed) | 10…120, step 10 | (150, 150) | 200 | `#000000` |
| `最低限速.svg` (min speed) | 40, 50, 60 | (20, 18) | 30 | `#ffffff` |
| `解除限速.svg` (end of limit) | 20…80, step 10 | (150, 150) | 210 | `#000000` |

The anchors and font sizes differ because the three base files come from different upstream
sources and therefore have different `viewBox` scales — they are not arbitrary and should
not be "unified".

Each base file ships with a placeholder glyph, removed by element id before injection
(`path5014`/`text5009`, `g2743`/`g2747`, `text1353`). The injected node is a single
`<text>` with `text-anchor="middle"`, `dominant-baseline="central"` and `font-weight="bold"`,
so the digits are centred by the renderer rather than by hand-computed offsets.

Font size shrinks with digit count, in `calc_fs()`: ×1.0 for one digit, ×0.85 for two,
×0.65 for three. Without this, `120` would overflow the red ring that `20` sits comfortably
inside.

The value list is not "every number" — it is the set legal under GB 5768.2. `pl15` exists
in some annotation files; it is not a real sign, so `step0` drops it rather than inventing
a template (see [03_dataset.md](03_dataset.md)).

## ⚠ The font is part of the model

The digits are an SVG `<text>` node, so **cairosvg does not draw them — fontconfig picks a
face and then cairosvg draws that**. A different face shifts digit outlines by a pixel or
two, and because the same template feeds *both* the appearance prior and the geometry
prior, that shift propagates through two conditioning paths and changes the generated
pixels.

This is not hypothetical. It is precisely the discrepancy we hit while preparing this
release: the reference results were produced on a machine where `Arial` (which was never
installed) fell back to DejaVu Sans. Months later the machine had acquired
`liberation-fonts`, the fallback target changed, and 5 of 8 sample outputs stopped matching
byte-for-byte — while still looking perfectly plausible to the eye.

Three defences are now in place:

1. `DIGIT_FONT_FAMILY = 'DejaVu Sans'` in `generate_limit_num_svg.py`, named explicitly
   rather than `sans-serif`, and written into every generated template.
2. `config.check_digit_font()` runs at the top of `infer.py` and `train.py` and prints a
   loud warning if `fc-match` does not resolve DejaVu Sans to itself.
3. `fonts-dejavu-core` is documented as a hard dependency in `requirements.txt` and
   [01_installation.md](01_installation.md).

Verify yours:

```bash
fc-match "DejaVu Sans:bold"      # must report a DejaVu face
grep -o 'font-family="[^"]*"' svg/limit_num_svg/最高限速_60.svg
```

If you regenerate the templates with a different font, you have changed the conditioning
distribution — the released weights were trained under DejaVu Sans, and your outputs will
not reproduce the reference images or the reported metrics.

## From template to the two priors

Both priors come from the same file, in `src/dataset.py`:

**`render_svg_to_img(svg_file, color_replace)`** → the appearance prior `c_app`:

1. Read the SVG as bytes and substitute colours **as text**, before rasterising: the
   standard hex literals (`#000000`, `#FFFFFF`, `#FF0000`, `#0000FF`, `#FFFF00`) are
   replaced with the colours K-Means actually measured in this image (`color_result` from
   `step4`, keyed by Chinese colour name 黑/白/红/蓝/黄).
2. `cairosvg.svg2png(scale=2.0)`, then crop to the alpha bounding box and resize to
   512×512, zeroing everything outside the silhouette.

Substituting in the source text rather than recolouring the raster is what keeps
anti-aliased boundaries correct — a raster hue shift would leave halos of the original
colour along every edge. The result is a template that carries *this scene's* illumination,
which is why the appearance prior is lighting-aware rather than textbook-coloured.

**Affine alignment** → the geometry prior `c_geo`:

| Shape | Map |
|---|---|
| Triangle | `cv2.getAffineTransform` from the canonical apex/BR/BL corners `(256,0) (512,512) (0,512)` to the three fitted vertices |
| Ellipse | rotate the front view by `-best_angle` about the centre, then map the circle onto the fitted ellipse via its major axis |

The ellipse path needs `best_angle` because a circle has no orientation: the fitted ellipse
tells you the projection but not the in-plane rotation of the digits, which `step4`
estimates separately.

Inspect both, per record, with:

```bash
python data_processing/visualize_dataset.py <dataset.jsonl> ./svg ./vis_out
```

## Adding a class

1. Draw or obtain the SVG. Use the standard hex literals above for the regulated colours,
   or colour substitution will not find them.
2. Name it `<type>.svg` (warning) or `<type>_<value>.svg` (speed-limit) and put it in the
   matching directory.
3. Register the class in `data_processing/tools.py` so `step0` stops dropping it.
4. If the face is neither triangular nor elliptical, add a fitter in `step3_fit.py` and an
   affine map in `src/dataset.py`.
5. Retrain. The released weights have never seen the new prompt embedding, and inference
   will fail on the missing key rather than guess.

## Provenance and licence

These templates are **not our original artwork**. They are derived from the "China road
sign" set on Wikimedia Commons; most files still carry their upstream name in the
`sodipodi:docname` attribute (e.g. `China_road_sign_警_5a.svg` in `上陡坡.svg`) so the
source is traceable. The shapes and colour schemes themselves follow the Chinese national
standard GB 5768.2.

Our contribution is the curation into these 41 classes, the digit-injection generator, and
the runtime colour substitution — not the underlying drawings. Check the licence of the
specific Commons files you depend on before redistributing them as part of a derived work.
