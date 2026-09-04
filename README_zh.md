# 面向交通标志数据增强的结构化先验引导物理一致性扩散补全

论文《面向交通标志数据增强的结构化先验引导物理一致性扩散补全》
（**Structured Prior guided Diffusion Inpainting with Physical Consistency for Traffic Sign Augmentation**）官方实现。

**[English](README.md) | [中文](README_zh.md)**

---

## 这是什么

通用图像补全模型在标志区域的失败方式非常一致：数字糊、形状不服从场景透视、颜色偏。
根源是条件信息的抽象层级不匹配——一句文本提示无法表达**这一块**标志在**这个**相机位姿、
**这种**光照下究竟长什么样。

本仓库把缺失的这部分信息，作为三路**正交**先验显式注入 Stable Diffusion 1.5 Inpainting：

| 先验 | 载体 | 注入通路 |
|---|---|---|
| `c_sem` 语义 | JSON 提示词，如 `{"type": "最高限速", "info": "60"}` | 冻结的 CLIP 文本编码器 → cross-attention |
| `c_app` 外观 | 用**目标图中实测的颜色**填充的正视 SVG 模板 | CLIP **图像**编码器 → IP-Adapter 解耦交叉注意力 |
| `c_geo` 几何 | 同一模板**仿射对齐到拟合出的轮廓** | ControlNet 分支 |

以及**物理一致性双损失**，把训练目标与评测指标接成闭环：CIELAB 色度 `(a, b)` L1 约束颜色，
Sobel 梯度 L1 约束边缘结构；两者都被限制在解析拟合的形状掩码内，且只在低噪声步
（`t < 200`）生效。

训练在 167 万张高德内部街景图上以自监督重建方式完成，随后在 TT100K-2021 标志区域上做
**跨数据源零样本**评测。

## 结果

发布的 `full_v2` 权重，TT100K-2021 全量测试协议（5182 case，OCR 在 4601 个限速 case 上统计），
所有指标**仅在重绘区域内**计算：

| PSNR↑ | SSIM↑ | LPIPS↓ | FID↓ | ΔE2000↓ | EdgeIoU↑ | EdgeF1↑ | OCR 完全匹配↑ | CharAcc↑ | NED↑ |
|---|---|---|---|---|---|---|---|---|---|
| 15.53 | 0.5342 | 0.0393 | 4.22 | 12.40 | 0.0869 | 0.1441 | **91.09%** | 92.68% | 0.9273 |

作为参照：同一裁剪协议下真值图的 OCR 天花板为 97.75%；论文中最强对标模型
FLUX.1 Fill [dev]（12B）的 OCR 完全匹配率为 44.2%，且推理耗时为本方法的 14 倍。
完整的 7 个对标模型对比表与三路先验、两个损失项的 leave-one-out 消融见论文。

模型约 1.4B 参数，单张 V100-32GB 上 **8.81 秒/例、峰值显存 8.67GB**（20 步 UniPC）。

## 快速开始

model files:   [www.modelscope.cn/models/whalewhale/TrafficSignInpaint](https://www.modelscope.cn/models/whalewhale/TrafficSignInpaint)

需要一张 ≥10GB 显存的 CUDA GPU。从全新 clone 出发三条命令：

```bash
# 1. 系统依赖 + Python 依赖（先读 requirements.txt 开头的说明——
#    fonts-dejavu-core 不是可选项，原因见 docs/zh/06_svg_templates.md）
apt install -y libcairo2 fonts-dejavu-core
pip install -r requirements.txt

# 2. 下载 full_v2 权重到 weights/full_v2/
bash scripts/download_weights.sh

# 3. 跑 8 个内置样例，并与参考输出逐像素比对
bash scripts/infer_samples.sh
```

第 3 步会逐图打印像素差异，任何漂移都会以非零退出码报出：

```
  0_20.png   IDENTICAL        max=0    mean=0.000000 diff_px=0/262144
  ...
8 case(s): 8 identical, 0 within tolerance (<= 0), 0 mismatched, 0 missing
PASSED: outputs match the reference.
```

`samples/reference_outputs/` 里放的是**支撑论文数据的原始归档输出**，不是事后重渲染的，
因此这一步全绿意味着你的环境逐字节复现了论文结果。详见
[docs/zh/08_reproducibility.md](docs/zh/08_reproducibility.md)。

### 8 个内置样例

自包含：裁剪图、SAM 2 掩码、拟合形状全部内嵌在 `samples/samples.jsonl` 中，
**无需下载 TT100K** 即可运行。

| 输出 | 标志类别 | 数值 | 形状 | TT100K 来源（仅溯源用） |
|---|---|---|---|---|
| `0_20.png` | 最高限速 | 20 | 椭圆 | `test/46070.jpg` |
| `1.png` | 注意儿童 | – | 三角 | `train/88700.jpg` |
| `2_40.png` | 解除限速 | 40 | 椭圆 | `train/29619.jpg` |
| `3_100.png` | 最高限速 | 100 | 椭圆 | `test/1642.jpg` |
| `4_120.png` | 最高限速 | 120 | 椭圆 | `train/10286.jpg` |
| `5.png` | 向右急弯路 | – | 三角 | `other/72868.jpg` |
| `6_60.png` | 最低限速 | 60 | 椭圆 | `train/3523.jpg` |
| `7.png` | 右侧合流标志三角 | – | 三角 | `test/79937.jpg` |

3 个三角 + 5 个限速椭圆，覆盖两条形状分支与三个限速模板族（`pl` / `pr` / `il`）。

## 目录结构

```
src/                    训练与推理（只含最终模型，无消融变体）
  config.py               全部路径、环境变量与锁定的推理协议
  dataset.py              jsonl 记录 -> (原图, 掩码, ControlNet 图, IP-Adapter 图)
  model.py                SD1.5-Inpainting + ControlNet + IP-Adapter 组装
  loss.py                 min-SNR MSE + CIELAB 色度 L1 + Sobel L1
  train.py / infer.py
data_processing/        TT100K -> 训练 jsonl，step0..step5 与并行驱动脚本
svg/                    41 个矢量模板 + 22 个限速模板的生成代码
eval/                   PSNR / SSIM / LPIPS / FID / ΔE2000 / EdgeIoU-F1 / OCR
samples/                8 个开箱即用样例 + 归档参考输出
scripts/                download_weights.sh、infer_samples.sh、train.sh、verify_consistency.py
docs/en, docs/zh        完整中英双语文档
```

## 文档

| | 中文 | English |
|---|---|---|
| 安装与环境 | [01_installation](docs/zh/01_installation.md) | [01_installation](docs/en/01_installation.md) |
| 快速开始与 8 个样例 | [02_quickstart](docs/zh/02_quickstart.md) | [02_quickstart](docs/en/02_quickstart.md) |
| 数据集构造流水线 | [03_dataset](docs/zh/03_dataset.md) | [03_dataset](docs/en/03_dataset.md) |
| 训练 | [04_training](docs/zh/04_training.md) | [04_training](docs/en/04_training.md) |
| 推理 | [05_inference](docs/zh/05_inference.md) | [05_inference](docs/en/05_inference.md) |
| SVG 模板与字体陷阱 | [06_svg_templates](docs/zh/06_svg_templates.md) | [06_svg_templates](docs/en/06_svg_templates.md) |
| 评测 | [07_evaluation](docs/zh/07_evaluation.md) | [07_evaluation](docs/en/07_evaluation.md) |
| 可复现性报告 | [08_reproducibility](docs/zh/08_reproducibility.md) | [08_reproducibility](docs/en/08_reproducibility.md) |

## 本次开源的范围

已开源：最终训练与推理代码、完整数据处理流水线、完整 SVG 模板库及其生成代码、
评测指标实现、`full_v2` 权重、8 个自包含样例及其归档参考输出。

未开源：对标模型的评测框架（各基线均有自己的上游仓库与许可）、消融变体及其检查点、
167 万张内部训练语料。`data_processing/` 中的流水线可以从任意带 bbox 标注的标志数据集
产出相同格式的记录，`scripts/train.sh` 可在其上端到端训练。

## 引用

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

## 许可与致谢

本仓库代码以 [Apache-2.0](LICENSE) 发布。

下游组件各自保留其许可，使用时以其许可为准：Stable Diffusion 1.5 Inpainting
（CreativeML Open RAIL-M）、IP-Adapter（Apache-2.0）、`sd-controlnet-canny`
（CreativeML Open RAIL-M）、SAM 2（Apache-2.0，仅数据流水线使用）、
TT100K-2021（按其自身条款用于研究）。

`svg/` 下的模板**并非我们原创的美术资源**：它们改自 Wikimedia Commons 上的
"China road sign" 系列（多数文件的 `sodipodi:docname` 属性仍保留上游文件名以便溯源），
所描绘的形状与配色为国标 GB 5768.2《道路交通标志和标线》所规定。我们的工作是筛选整理为
41 类、编写数字注入生成器、以及运行期的颜色替换。二次分发前请自行核实所依赖的具体
Commons 文件的许可。详见 [docs/zh/06_svg_templates.md](docs/zh/06_svg_templates.md)。

本工作构建于 [diffusers](https://github.com/huggingface/diffusers)、
[IP-Adapter](https://github.com/tencent-ailab/IP-Adapter)、
[ControlNet](https://github.com/lllyasviel/ControlNet) 与
[SAM 2](https://github.com/facebookresearch/sam2) 之上。
