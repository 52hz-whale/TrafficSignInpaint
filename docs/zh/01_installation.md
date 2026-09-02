# 1. 安装与环境

## 硬件

| | 最低要求 | 参考配置（论文所用） |
|---|---|---|
| 推理 | 1 张 CUDA GPU，约 10 GB | 1× Tesla V100-32GB —— 8.81 s/例，峰值 8.67 GB |
| 训练 | 1 张 CUDA GPU，32 GB | 4× Tesla V100-32GB，50k 步约 4 天（10k 步 ≈ 20 h） |
| 数据流水线 | 1 张 CUDA GPU（SAM 2）+ 多核 CPU | 4 GPU / 32 个 CPU worker |

显存峰值均为 `torch.cuda.max_memory_allocated` 的读数，比 `nvidia-smi` 对该进程的报告
约低 3 GB（CUDA 上下文 + 分配器缓存）。与其他方法比较时请勿混用这两个口径。

## 系统包

```bash
# Debian / Ubuntu
apt install -y libcairo2 fonts-dejavu-core

# RHEL / CentOS / Fedora
dnf install -y cairo dejavu-sans-fonts
```

两者都不可缺：

- **libcairo2** 是 `cairosvg` 栅格化 SVG 模板的后端，缺失时 import 直接失败。
- **fonts-dejavu-core** 提供 `DejaVu Sans`，即 22 个限速模板在 `font-family` 中显式指定的
  字形。若 fontconfig 只能回退到别的字形，数字轮廓会偏移一两个像素，外观先验与几何先验
  同时改变，你的输出**将无法**与已发布的参考图一致。这不是假设——正是我们准备本次开源时
  实际踩到的问题，详见 [06_svg_templates.md](06_svg_templates.md) 与
  [08_reproducibility.md](08_reproducibility.md)。

`src/config.py` 在启动时会做检查（`check_digit_font()`），若 fontconfig 未将
`DejaVu Sans` 解析为其本身则打印告警。也可手动验证：

```bash
fc-match "DejaVu Sans:bold"      # 应输出 DejaVuSans-Bold.ttf
```

## Python 包

先按自己的 CUDA 版本安装 torch，再装其余依赖：

```bash
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

评测指标所需（可选，仅在运行 `eval/` 时需要）：

```bash
pip install -r requirements-eval.txt
```

参考环境：Python 3.11.15、CUDA 12.8、torch 2.10.0、diffusers 0.39.0、
transformers 5.0.0、accelerate 1.12.0、bitsandbytes 0.50.0、kornia 0.8.2、
opencv 4.10.0、cairosvg 2.9.0、numpy 2.3.5。

`diffusers` 与 `transformers` 锁定了精确版本，因为 IP-Adapter 的 attention processor
接口与 `StableDiffusionControlNetInpaintPipeline` 的签名在版本间都发生过变化。

数据流水线还需要 [SAM 2](https://github.com/facebookresearch/sam2)（不在 PyPI 上），
见 [03_dataset.md](03_dataset.md)。推理、训练、评测都**不**需要它。

## 从 Hub 拉取的基座模型

首次运行会向 `$HF_HOME`（默认 `<repo>/hf_cache`）拉取三个公开仓库。只会下载真正用到的
部分，因此推理与训练的下载量不同：

| 仓库 | 用途 | 谁会下载 |
|---|---|---|
| `stable-diffusion-v1-5/stable-diffusion-inpainting` | VAE、CLIP 文本编码器、tokenizer、scheduler 配置 | 推理 + 训练 |
| | 9 通道 UNet 权重（3.4 GB）——训练的初始化值 | 仅训练 |
| `h94/IP-Adapter` | CLIP 图像编码器（2.5 GB）+ `ip-adapter_sd15.bin` | 推理 + 训练 |
| `lllyasviel/sd-controlnet-canny` | ControlNet 权重（1.4 GB）——训练的初始化值 | 仅训练 |

推理约需下载 3.4 GB，**不**需要基座 UNet 与 Canny ControlNet 的权重：这两个模型 100% 的
参数都由我们的 checkpoint 提供，只读取它们的 `config.json`，模块直接由 `weights/full_v2/`
实体化。训练则要多下约 5 GB，因为在那里这两份文件**就是**初始化值。装配细节见
[05_inference.md](05_inference.md)。

## 环境变量

以下变量均由 `src/config.py` 读取，都不是必填项。

| 变量 | 默认值 | 作用 |
|---|---|---|
| `HF_HOME` | `<repo>/hf_cache` | 基座模型的缓存目录 |
| `HF_ENDPOINT` | — | 访问 Hub 缓慢时可设为 `https://hf-mirror.com` |
| `TSI_OFFLINE` | `0` | 置 `1` 时设置 `HF_HUB_OFFLINE` + `TRANSFORMERS_OFFLINE`；用于缓存已就绪的离线机器 |
| `TSI_CKPT` | `<repo>/weights/full_v2` | 存放 `model.safetensors` + `model_1.safetensors` 的目录 |
| `TSI_DATA_FILE` | `<repo>/samples/samples.jsonl` | 数据集 `.jsonl` |
| `TSI_EMBEDDING_FILE` | `<repo>/samples/text_2_embedding.pkl` | 预计算的提示词嵌入（仅训练需要） |
| `TSI_SVG_DIR` | `<repo>/svg` | 模板库根目录 |

在无外网的机器上：先在别处把缓存预热，拷贝 `hf_cache/` 过去，然后始终带
`TSI_OFFLINE=1` 运行。否则 `huggingface_hub` 会尝试访问 Hub 并报
`RuntimeError: Cannot send a request, as the client has been closed.`

## 验证安装

```bash
bash scripts/download_weights.sh
bash scripts/infer_samples.sh
```

正常结束时会输出 `PASSED: outputs match the reference.`。若未通过，请看
[08_reproducibility.md](08_reproducibility.md)——那里列出了我们实际遇到过的失败模式
以及如何区分它们。
