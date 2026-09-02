# 4. 训练

## 哪些部分参与训练

| 组件 | 来源 | 是否训练 |
|---|---|---|
| UNet（9 通道输入） | `stable-diffusion-v1-5/stable-diffusion-inpainting` | ✅ 全量微调 |
| ControlNet | 由 `lllyasviel/sd-controlnet-canny` 初始化 | ✅ 全量微调 |
| IP-Adapter（图像投影 + 解耦交叉注意力） | `h94/IP-Adapter`，SD1.5 版本 | ✅ 与 UNet 一同训练 |
| VAE | SD1.5 Inpainting | ❄️ 冻结 |
| CLIP 文本编码器 | SD1.5 Inpainting | ❄️ 冻结，嵌入离线预计算 |
| CLIP 图像编码器 | 随 IP-Adapter 提供 | ❄️ 冻结 |

每个 checkpoint 按 `accelerate` 的顺序保存两个权重文件：

```
checkpoint-50000/model.safetensors     UNet + IP-Adapter，3.53 GB
checkpoint-50000/model_1.safetensors   ControlNet，1.45 GB
checkpoint-50000/optimizer.bin         2.53 GB，仅续训需要
```

## 命令

```bash
bash scripts/train.sh <dataset.jsonl> <text_2_embedding.pkl> [output_dir]
```

默认 4 卡，可覆盖：

```bash
NUM_GPUS=8 GPUS=0,1,2,3,4,5,6,7 bash scripts/train.sh data.jsonl emb.pkl runs/my_run
```

**改动 `NUM_GPUS` 时必须同步调整 `--gradient_accumulation_steps`，使有效 batch 保持
16**（`train_batch_size 1 × grad_accum × NUM_GPUS`）。在不同的有效 batch 下静默训练，
是最容易导致数字与论文对不上的原因。

用内置的 8 样例做冒烟测试（单卡，几步即可）：

```bash
cd src && python train.py \
    --data_file ../samples/samples.jsonl \
    --embedding_file ../samples/text_2_embedding.pkl \
    --output_dir /tmp/smoke --max_train_steps 20 --checkpointing_steps 20
```

这只能证明管路是通的——8 条记录训练不出任何东西。

## 超参数（论文所用配置）

| 项 | 取值 |
|---|---|
| 优化器 | 8-bit AdamW，β=(0.9, 0.999)，weight decay 1e-2，eps 1e-8 |
| 学习率 | 1e-5，常数 |
| 梯度裁剪 | `max_grad_norm = 1.0` |
| 混合精度 | fp16（双损失路径强制 fp32） |
| 并行 | 4× V100-32GB，`accelerate` 数据并行 |
| Batch | 每卡 1 × 梯度累积 4 → 有效 16 |
| 步数 | 50 000（约见过 800k 样本） |
| 存档 | 每 10 000 步 |
| 分辨率 | 512×512 |
| 噪声调度 | SD1.5 默认（1000 步，ε 预测） |
| 基础损失加权 | min-SNR-γ，γ = 5 |
| 双损失权重 | λ_lab = λ_sobel = 3e-3 |
| 双损失时间窗 | t < 200 |
| 双损失作用域 | 解析拟合得到的形状掩码 |

`scripts/train.sh` 已固化以上全部配置。可调项在 `src/config.py`
（`color_loss_weight`、`sobel_loss_weight`、`DUAL_LOSS_TIMESTEP_THRESHOLD`、
`MIN_SNR_GAMMA`），也都有 `train.py` 的命令行开关。

实测：4× V100-32GB 上 10 000 步约 20 小时，因此完整 50k 约 4 天。

## 损失函数

三项，位于 `src/loss.py`：

```
L = L_minSNR-MSE  +  λ_lab · L_lab  +  λ_sobel · L_sobel
```

**`L_minSNR-MSE`** —— 标准 ε 预测 MSE，按 `min(SNR(t), γ) / SNR(t)` 加权，γ=5。不加这项时，
高 SNR（低噪声）步会主导梯度，而这里真正重要的细节恰恰训练得最慢。

**`L_lab`** —— 对解码出的 `x̂₀` 与目标，在 CIELAB 色度通道 `(a, b)` 上取 L1。明度 `L` 被
**刻意排除**：明暗是场景信息，应当留给模型自由处理；色度才是被规范约束的量。这项与
ΔE2000 指标对应。

**`L_sobel`** —— 对 `L` 通道的 Sobel 梯度幅值取 L1。与 Edge IoU / F1 指标对应。

两个设计决策是承重的：

- **两个辅助项只在 `t < 200` 时生效。** 超过这个阈值，解码出的 `x̂₀` 基本还是噪声，
  在它上面算颜色或边缘损失，等于把梯度噪声指向虚空。
- **两者都用精确拟合轮廓做掩码**，而不是矩形重绘框。约束框内的背景会与重建目标相互对抗。

每个辅助项都刻意与一个外部评测指标配对，因此任何一项的改善都必然能在上报数字中被观测到。
各项的独立贡献见论文的消融实验。

权重标定：在低噪声步上 min-SNR L1 项约为 0.01–0.05，而原始 `L_lab ≈ 2.7`、
`L_sobel ≈ 1.1`。取 3e-3 后二者贡献落在约 0.008 与 0.003 —— 与主项同量级，
既不压制也不消失。

## 精度：动手"优化"之前请先读这段

**VAE 永远保持 fp32。** 在 V100 上 fp16 路径会在 `AdaLayerNorm` 中溢出并产生 NaN。
这一点在 `src/model.py` 中硬编码，不是可以调掉的保守设定——模型其余部分按配置跑 fp16，
而 VAE 只占很小一部分算力。

推理同样全程 fp32，见 [05_inference.md](05_inference.md)。

`bitsandbytes` 的 AdamW8bit 是让优化器状态能与全量微调的 UNet **和** ControlNet 一起
塞进 32 GB 卡的关键。80 GB 卡上可以换回普通 AdamW，但数值会略有不同。

## 续训

```bash
cd src && python train.py ... --resume_from_checkpoint /path/to/checkpoint-30000
```

需要 `optimizer.bin`，本次发布并未提供（2.53 GB，且脱离内部语料没有意义）。
续训只对你自己产出的 checkpoint 有效。

## 日志

默认 TensorBoard，位于 `<output_dir>/logs`：

```bash
tensorboard --logdir <output_dir>/logs
```

用 `--report_to wandb` 切换。三个损失项是分别记录的——请分开看，因为"总损失下降而
`L_sobel` 上升"是一个真实的失败模式（模型用边缘保真度换取背景重建），而总损失会掩盖它。

## 在自有数据上训练

1. 构建数据集 —— 见 [03_dataset.md](03_dataset.md)。
2. 确认 `step5` 产出的 `text_2_embedding.pkl` 覆盖了你数据里的每一个提示词。
   缺 key 会在加载时报错，而不是在第 40 000 步。
3. 用 `visualize_dataset.py` 目视校验先验。
4. 如果你的域与本文接近，建议从发布的 `full_v2` 权重起步而非 SD1.5 基座——
   `--pretrained_model_name_or_path` 传基座仓库，然后像 `infer.py` 那样在其之上加载
   `full_v2`。
