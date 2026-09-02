# 5. Inference

## The locked protocol

Every number in the paper — and every image in `samples/reference_outputs/` — was produced
with exactly these settings. They are the defaults in `src/config.py`, and `infer.py`
prints them on every run so a log can always be traced back to a configuration:

| Setting | Value | Flag |
|---|---|---|
| Classifier-free guidance | 3.0 | `--guidance_scale` |
| IP-Adapter scale | 1.0 | `--ip_adapter_scale` |
| ControlNet conditioning scale | 0.75 | `--controlnet_conditioning_scale` |
| Sampler steps | 20 | `--num_inference_steps` |
| Scheduler | UniPC | `--scheduler` |
| Seed | 42 | `--seed` |
| Precision | fp32 throughout | — |

Two of these are worth understanding before you change them:

- **`guidance_scale = 3.0`** is low for SD1.5. It can be, because the appearance and
  geometry priors already pin down what to draw; pushing guidance higher mostly amplifies
  contrast and saturation away from the measured colours, which the ΔE2000 metric
  immediately punishes.
- **`controlnet_conditioning_scale = 0.75`, not 1.0.** At 1.0 the template edges are
  reproduced so literally that the sign looks pasted on rather than photographed — the
  synthesised sign stops inheriting the scene's blur, noise and lighting. 0.75 keeps the
  geometry while leaving the model room to integrate it.

Changing any of them is legitimate research, but the outputs will no longer match
`samples/reference_outputs/` and the reported metrics no longer apply. Say which values
you used when you report numbers.

## Command line

```bash
cd src && python infer.py [options]
```

| Flag | Default | Meaning |
|---|---|---|
| `--data_file` | `samples/samples.jsonl` | preprocessed `.jsonl` to run |
| `--svg_dir` | `svg/` | template library root |
| `--output_dir` | `outputs/samples` | where the three output dirs go |
| `--unet_weights` | `weights/full_v2/model.safetensors` | UNet + IP-Adapter weights |
| `--controlnet_weights` | `weights/full_v2/model_1.safetensors` | ControlNet weights |
| `--device` | `cuda:0` | torch device |
| `--line_indices` | – | run only these 0-based line numbers |
| `--limit` | – | run only the first N lines |
| `--shard_id` / `--num_shards` | `0` / `1` | data-parallel sharding |
| `--overwrite` | off | recompute cases whose output already exists |

Paths can also come from the environment (`TSI_DATA_FILE`, `TSI_SVG_DIR`, `TSI_CKPT`),
which is usually cleaner in a launcher script — see [01_installation.md](01_installation.md).

Without `--overwrite`, existing outputs are skipped. That makes an interrupted run
resumable by simply re-issuing the same command.

## Multi-GPU

Sharding is round-robin over the selected lines, one process per GPU:

```bash
for i in 0 1 2 3; do
    python infer.py --data_file data/dataset.jsonl --output_dir outputs/run1 \
        --device cuda:$i --shard_id $i --num_shards 4 &
done
wait
```

All four processes write into the *same* `--output_dir`; the filenames carry the line
index, so they cannot collide. Evaluation then runs once over the merged directory.

Note the ordering inside `infer.py`: `--line_indices` / `--limit` select first, then the
shard is taken. So `--limit 100 --num_shards 4` evaluates the same 100 cases as
`--limit 100` on a single GPU, split four ways — the subset does not silently change with
the shard count.

## Output

```
<output_dir>/
  raw_pics/      <name>.png   the input crop, i.e. the reconstruction target
  mask_pics/     <name>.png   binary repaint mask, 255 = repainted region
  inpaint_pics/  <name>.png   the generated image
```

`<name>` is `{line_index}.png`, or `{line_index}_{value}.png` for speed-limit signs. The
numeric suffix is the OCR ground truth, parsed straight out of the filename by
`eval/metrics/compute_ocr_accuracy.py` — **do not rename the outputs**.

This is exactly the layout `eval/eval_subset.py` expects, so evaluation needs no
intermediate step: `python eval/eval_subset.py --data_dir <output_dir> ...`
(see [07_evaluation.md](07_evaluation.md)).

## How the model is assembled

`src/model.py::build_inference_pipeline()` builds the pipeline from two sources, and it is
worth knowing which is which:

| Component | Comes from |
|---|---|
| UNet (with IP-Adapter projection + decoupled attention), ControlNet | **our checkpoint**, 100 % of the parameters |
| VAE, CLIP text encoder, tokenizer, scheduler config | the base SD1.5-Inpainting repo, unchanged and untrained |
| CLIP *image* encoder | the IP-Adapter repo, frozen |

Because our checkpoint covers every UNet and ControlNet parameter, the base UNet (3.4 GB)
and the Canny ControlNet (1.4 GB) weight files are never read: both models are built from
their *configs* on the meta device (`accelerate.init_empty_weights`) and materialised
directly from our `.safetensors` with `load_state_dict(..., strict=True, assign=True)`.
An inference-only clone therefore does not download those 4.8 GB at all, and assembly
takes 1.5 s instead of 4.7 s on a warm cache (measured on this machine).

`pipeline.load_ip_adapter(...)` is still called, but for its *architecture surgery* rather
than its weights: it installs `encoder_hid_proj` and swaps in the decoupled
cross-attention processors, taking the UNet from 686 to 722 state-dict keys. There is no
serialised form of that modification — `save_pretrained`/`from_pretrained` silently drops
all 36 IP-Adapter keys and warns only that they "were not used" — so the surgery has to be
replayed on every load, and a single self-contained `from_pretrained` release of this model
is not possible with diffusers today.

`strict=True` is the safety net: a key mismatch means the checkpoint and the architecture
disagree, and because the skeleton starts on the meta device it also proves every parameter
received a real tensor. An explicit post-load scan over all pipeline components raises if
anything is still on meta.

Training is different — `get_models()` reads the base UNet and ControlNet weights on
purpose, because there they *are* the initialisation.

## What happens per case

`src/dataset.py::trafficsign_preprocess()` builds five arrays from one `.jsonl` line, all
512×512:

1. `raw_img` — the crop, resized from its native size.
2. `inpaint_mask_img` — the annotation box dilated by 5 px, filled: the repaint region.
3. `shape_mask_img` — the exact fitted silhouette (triangle or ellipse). Training-only.
4. `ip_adapter_img` — the front-view template with the measured colours substituted → `c_app`.
5. `controlnet_img` — the same template affine-warped onto the fitted geometry → `c_geo`.

The prompt (`caption`) goes through the frozen CLIP text encoder as `c_sem`. The three
priors are orthogonal by construction: semantics in the text stream, appearance in the
image-embedding stream, geometry in the ControlNet branch. See
[06_svg_templates.md](06_svg_templates.md) for how 4 and 5 are produced.

## Controllable editing

The same machinery does controlled edits rather than reconstruction — keep the scene and
the geometry, change what the sign says. Edit `caption` (and the matching `color_result`
keys) in a copy of the record, then:

```bash
python infer.py --data_file my_edits.jsonl --line_indices 0 --output_dir outputs/edit
```

The new class must be one of the 41 with a template, and the shape must stay in the same
family: a triangular fit cannot host a round speed-limit sign, because `mask_param` is
three vertices and the affine map is built from them.

## Cost

| | Measured |
|---|---|
| Per case, V100-SXM2-32GB, 20 steps, fp32 | 5.5 s (the paper's appendix reports 8.81 s on its reference machine) |
| Peak GPU memory | 8.67 GB |

Both figures come from the bundled 8-sample run. Memory is dominated by the fp32 UNet +
ControlNet, not by the batch, so a bigger GPU buys throughput only through more parallel
processes. 10 GB is enough for one process.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `Weight file not found` | `scripts/download_weights.sh` not run, or `TSI_CKPT` points elsewhere |
| `model is not cached locally` | `TSI_OFFLINE=1` with an empty/incomplete `HF_HOME` cache |
| `[config] 'DejaVu Sans' is not installed` | missing `fonts-dejavu-core` — outputs will not match the references |
| Digits are wrong but the sign looks right | almost always the font, not the model — see [08_reproducibility.md](08_reproducibility.md) |
| `KeyError` on a prompt | the class has no template / no trained embedding |
