"""Global configuration / 全局配置.

Environment variables are set here *before* transformers/diffusers get imported,
so any module that needs them only has to `import config` first.

环境变量在此处于 transformers/diffusers 导入之前设置，因此任何需要它们的模块
只需先 `import config` 即可。

Overridable environment variables / 可覆盖的环境变量
----------------------------------------------------
HF_HOME             HuggingFace cache dir. Default: <repo>/hf_cache
HF_ENDPOINT         Mirror endpoint (e.g. https://hf-mirror.com for users in CN)
TSI_OFFLINE         Set to 1 on machines without internet access: from_pretrained
                    then only reads the local cache and never hits the network.
TSI_DATA_FILE       Path of the training/inference dataset .jsonl
TSI_EMBEDDING_FILE  Path of the prompt -> CLIP embedding pickle
TSI_SVG_DIR         Root of the SVG template library
TSI_CKPT            Directory holding model.safetensors + model_1.safetensors
"""

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- HuggingFace cache & network -------------------------------------------------
# setdefault never overrides a variable that was already exported by the caller.
os.environ.setdefault('HF_HOME', os.path.join(PROJECT_ROOT, 'hf_cache'))
if os.environ.get('TSI_OFFLINE', '0') == '1':
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'

# --- Base models (downloaded from the Hub on first run) --------------------------
MODEL_BASE = 'stable-diffusion-v1-5/stable-diffusion-inpainting'
MODEL_IP_ADAPTER = 'h94/IP-Adapter'
MODEL_CONTROLNET = 'lllyasviel/sd-controlnet-canny'

# --- Fine-tuned weights (see scripts/download_weights.sh) ------------------------
CKPT_DIR = os.environ.get('TSI_CKPT', os.path.join(PROJECT_ROOT, 'weights', 'full_v2'))
UNET_WEIGHT_FILE = os.path.join(CKPT_DIR, 'model.safetensors')
CONTROLNET_WEIGHT_FILE = os.path.join(CKPT_DIR, 'model_1.safetensors')

# --- Data -----------------------------------------------------------------------
# Defaults point at the bundled 8-case sample set so that a fresh clone can run
# inference without preparing any dataset. Override via env vars for real runs.
SAMPLES_DIR = os.path.join(PROJECT_ROOT, 'samples')
DATA_FILE = os.environ.get('TSI_DATA_FILE', os.path.join(SAMPLES_DIR, 'samples.jsonl'))
TEXT_2_EMBEDDING_MAP_FILE = os.environ.get(
    'TSI_EMBEDDING_FILE', os.path.join(SAMPLES_DIR, 'text_2_embedding.pkl'))
SVG_DIR = os.environ.get('TSI_SVG_DIR', os.path.join(PROJECT_ROOT, 'svg'))
SVG_WARNING_PATH = os.path.join(SVG_DIR, 'warning_svg')
SVG_LIMIT_PATH = os.path.join(SVG_DIR, 'limit_num_svg')

# --- Physical-consistency dual loss (paper Sec. 3.4) ----------------------------
# Calibrated so that the two weighted terms land in the same order of magnitude as
# the min-SNR weighted L1 term on low-noise steps (t < 200), where L1 ~ 0.01-0.05:
# color ~ 2.7 and sobel ~ 1.1 give contributions of ~0.008 / ~0.003 at 3e-3.
color_loss_weight = 3e-3
sobel_loss_weight = 3e-3

# Dual loss is only applied on low-noise timesteps, where the decoded x0 is already
# structurally meaningful.
DUAL_LOSS_TIMESTEP_THRESHOLD = 200
MIN_SNR_GAMMA = 5.0

# --- Inference protocol (paper Sec. 4.2, locked for all reported results) --------
INFER_GUIDANCE_SCALE = 3.0
INFER_IP_ADAPTER_SCALE = 1.0
INFER_CONTROLNET_SCALE = 0.75
INFER_NUM_STEPS = 20
INFER_SCHEDULER = 'unipc'
INFER_SEED = 42

# --- Template rasterisation font ------------------------------------------------
# The speed-limit templates draw their digits as an SVG <text> node, so cairosvg
# rasterises them with whatever face fontconfig resolves. A different face shifts the
# digit outline by a pixel or two, which propagates through both priors and changes the
# generated image. Everything released here was produced with DejaVu Sans Bold.
#
# 限速模板的数字是 SVG <text> 节点，cairosvg 会用 fontconfig 解析到的字形栅格化。
# 换用其他字形会使数字轮廓偏移一两个像素，并经两路先验传导至最终生成结果。本项目
# 发布的一切内容均以 DejaVu Sans Bold 渲染。
DIGIT_FONT_FAMILY = 'DejaVu Sans'


def check_digit_font(strict=False):
    """Warn (or fail) if fontconfig does not resolve DIGIT_FONT_FAMILY to itself.

    若 fontconfig 未将 DIGIT_FONT_FAMILY 解析为其本身，则告警（strict=True 时报错）。
    Returns the resolved family name, or None when fc-match is unavailable.
    """
    import shutil
    import subprocess

    if shutil.which('fc-match') is None:
        return None
    resolved = subprocess.run(
        ['fc-match', '-f', '%{family}', f'{DIGIT_FONT_FAMILY}:bold'],
        capture_output=True, text=True).stdout.strip()
    if DIGIT_FONT_FAMILY.lower() not in resolved.lower():
        message = (
            f'[config] {DIGIT_FONT_FAMILY!r} is not installed: fontconfig resolves it to '
            f'{resolved!r}. Speed-limit digits will be rasterised with the wrong face and '
            f'the outputs will not match the released reference images. Install it with '
            f'`apt install fonts-dejavu-core` or `dnf install dejavu-sans-fonts`.')
        if strict:
            raise RuntimeError(message)
        print(message, flush=True)
    return resolved
