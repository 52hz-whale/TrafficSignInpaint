"""Step 2 -- SAM 2 segmentation of the sign region / SAM 2 分割标志区域.

The annotated bbox is used as a box prompt, so no manual clicking is needed and the
whole dataset can be processed unattended.

以标注 bbox 作为框提示，无需人工点选，整个数据集可无人值守处理。

Requires SAM 2 (https://github.com/facebookresearch/sam2) on PYTHONPATH.
Override the checkpoint path with $SAM2_CHECKPOINT / the config with $SAM2_CONFIG.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"       # OpenMP (NumPy, SciPy)
os.environ["MKL_NUM_THREADS"] = "1"       # Intel MKL (NumPy)
os.environ["OPENBLAS_NUM_THREADS"] = "1"  # OpenBLAS (NumPy)
os.environ["NUMEXPR_NUM_THREADS"] = "1"   # NumExpr

import numpy as np
import torch
import sys
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


from tools import encode_array_to_json, decode_array_from_json, multi_process


sam2_checkpoint = os.environ.get("SAM2_CHECKPOINT", "checkpoints/sam2.1_hiera_large.pt")
model_cfg = os.environ.get("SAM2_CONFIG", "configs/sam2.1/sam2.1_hiera_l.yaml")
assert os.path.exists(sam2_checkpoint), (
    f"SAM 2 checkpoint not found: {sam2_checkpoint}. "
    "Set $SAM2_CHECKPOINT to sam2.1_hiera_large.pt.")
sam2_model = build_sam2(model_cfg, sam2_checkpoint, device=torch.device(f"cuda"))
predictor = SAM2ImagePredictor(sam2_model)


def process(data):
    crop_img = decode_array_from_json(data['crop_img'])
    bbox = data['bbox_in_crop']

    input_box = np.array([bbox['xmin'], bbox['ymin'], bbox['xmax'], bbox['ymax']])
    predictor.set_image(crop_img.copy())
    masks, scores, _ = predictor.predict(
        point_coords=None,
        point_labels=None,
        box=input_box[None, :],
        multimask_output=False,
    )
    assert len(masks) == 1

    data['sam_mask'] = encode_array_to_json(masks[0].astype(np.uint8))

    return data


if __name__ == '__main__':
    worker_id = int(sys.argv[1])
    total_workers = int(sys.argv[2])
    data_dir = sys.argv[3]

    input_dir = os.path.join(data_dir, 'step1_crop')
    assert os.path.exists(input_dir), input_dir

    output_dir = os.path.join(data_dir, 'step2_sam')
    os.makedirs(output_dir, exist_ok=True)

    multi_process(process, input_dir, output_dir, worker_id, total_workers)
