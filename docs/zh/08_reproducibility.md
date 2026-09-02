# 8. 可复现性

## 我们验证了什么，怎么验证的

给定种子后扩散采样是确定性的，因此这里说的"可复现"比"数字接近"要强得多：在相同硬件与
库版本下，本次发布的代码产生的是论文结果背后**逐字节一致**的图像。

`samples/reference_outputs/` 不是为本次开源重新渲染的。那 8 张 PNG 是从论文的评测归档
（`ours_full_v2/inpaint_pics`，重命名为 0..7 的样例序号）里拷出来的，所以如果你的运行结果
与它们一致，就说明你的环境复现了论文。

我们对三个输出目录都做了这项检查：

| 目录 | 比对对象 | 结果 |
|---|---|---|
| `inpaint_pics/` | 归档的模型输出 | 8/8 IDENTICAL，最大绝对差 0 |
| `raw_pics/` | 归档的输入 | 8/8 IDENTICAL |
| `mask_pics/` | 归档的重绘 mask | 8/8 IDENTICAL |

随后又过了一遍评测代码：

| 样例 | PSNR（此处） | PSNR（归档） | SSIM（此处） | SSIM（归档） |
|---|---|---|---|---|
| `0_20.png` | 15.6597 | 15.6597 | 0.5841 | 0.5841 |
| `1.png` | 15.2800 | 15.2800 | 0.6379 | 0.6379 |
| `2_40.png` | 11.3279 | 11.3279 | 0.2995 | 0.2995 |
| `3_100.png` | 19.3787 | 19.3787 | 0.5952 | 0.5952 |
| `4_120.png` | 17.7388 | 17.7388 | 0.5306 | 0.5306 |
| `5.png` | 17.3134 | 17.3134 | 0.6717 | 0.6717 |
| `6_60.png` | 20.6830 | 20.6830 | 0.8379 | 0.8379 |
| `7.png` | 19.0517 | 19.0517 | 0.7345 | 0.7345 |

于是这条链是端到端闭合的：相同输入 → 相同 mask → 相同生成像素 → 与论文所报相同的指标值。

`samples/consistency_report.json` 是图像比对的机器可读输出。实测那次运行：8 例、总计
45.0 s、5.6 s/例、V100-SXM2-32GB 上显存峰值 8.67 GB。

## 自己跑这项检查

```bash
bash scripts/infer_samples.sh                 # 推理 + 比对，一旦漂移即以非零码退出
```

或者分两步——排查不一致时你会想要这种方式：

```bash
python src/infer.py --output_dir outputs/check --overwrite
python scripts/verify_consistency.py \
    --generated outputs/check/inpaint_pics \
    --reference samples/reference_outputs \
    --save_json outputs/check/report.json
```

逐图输出形如：

```
  0_20.png   IDENTICAL   max=0  mean=0.000000  diff_px=0/262144
```

有用的开关：

- `--tolerance N` —— 允许逐像素绝对偏差不超过 N（0–255）。默认 0，即逐字节精确。在不同
  GPU 架构上使用它，那里出现少量最低有效位差异是预期的，也是无害的。
- `--name_map map.json` —— 一份 `{参考文件名: 生成文件名}` 映射，用于与使用不同文件名的
  目录比对（我们正是用它把论文归档的序号对上样例序号的）。
- `--save_json` —— 写出完整报告。

比"通过/失败"更重要的是读懂这些数字：

| 观察到的现象 | 含义 |
|---|---|
| `max=0` | 逐字节精确，无需排查 |
| `max` ≤ 3，`diff_px` 稀疏地散布全图 | 来自不同 GPU/cuDNN/PyTorch 版本的数值噪声 |
| `max` 很大，`diff_px` 集中在标志的数字上 | **条件输入**差异，几乎总是字体 |
| `max` 很大，且差异遍布各处 | 权重错、协议错，或调度器不同 |

基于容差的通过，是比逐字节精确更弱的论断。若要上报复现结果，请说明你得到的是哪一种。

## 我们实际踩过的失败模式

以下每一条都是准备本次开源时真实发生过的，不是假设。

### 1. 字体回退 —— 最隐蔽的那个

**现象。** 8 个输出中有 5 个不一致。这 5 个全是限速标志；3 个警告标志全部逐字节精确。
不一致的那些图像看上去完全正常。

**原因。** 限速模板把数字画成 SVG `<text>` 节点。原始模板指名 `Arial`，而它从未被安装，
于是 fontconfig 回退——在参考图生成的那个时点，回退到了 DejaVu Sans。数月后该机器装上了
`liberation-fonts`，回退目标变成 Liberation Sans，数字轮廓偏移了一两个像素，
外观先验与几何先验随之一同改变。

**修复。** 模板现在显式指名 `DejaVu Sans`，`config.check_digit_font()` 在启动时告警，
并把 `fonts-dejavu-core` 记为文档化的依赖项。见 [06_svg_templates.md](06_svg_templates.md)。

**诊断法。** 警告标志的样例通过、而限速样例失败 → 就是字体问题。

```bash
fc-match "DejaVu Sans:bold"                                  # 必须解析到 DejaVu
grep -o 'font-family="[^"]*"' svg/limit_num_svg/最高限速_60.svg
```

### 2. Python 解释器不对

**现象。** `SyntaxError: Non-ASCII character '\xe6' in file infer.py on line 1`。

**原因。** 机器上的 `python` 是 Python 2。而文档字符串是 UTF-8 中英双语的。

**修复。** 使用你安装依赖的那个环境的解释器。`scripts/infer_samples.sh` 接受
`PYTHON_BIN=/path/to/python`；`scripts/train.sh` 走 `accelerate launch`，先激活环境即可，
它会自行取到正确的解释器。

### 3. `HF_HOME` 没指向缓存

**现象。** `OSError: Cannot load model stable-diffusion-v1-5/stable-diffusion-inpainting:
model is not cached locally...`

**原因。** `TSI_OFFLINE=1` 禁止了网络访问，而 `HF_HOME` 取的是默认值——一个空的
`<repo>/hf_cache`，而非真正存放基座模型的目录。

**修复。** `export HF_HOME=/path/to/real/cache`，或者去掉 `TSI_OFFLINE=1` 让它自行下载。

### 4. mask 语义

**现象。** 指标算出来没报错，但是错的：PSNR 约 36 dB 而不是约 17 dB。

**原因。** `mask_pics/` 被写成了**遮挡预览图**（把重绘区涂黑的裁剪图），而不是二值 mask。
每个指标都选 `mask > 0`，于是区域被静默地反转，评分对象变成了未被改动的背景。

**修复。** `infer.py` 现在写出二值 mask（255 = 重绘区域），这也正是论文归档中的内容——
因此上面的验证表里才会有 `mask_pics` 那一行。

**诊断法。** PSNR **好得可疑**就是信号。在这些裁剪图上 mask 的非零占比应为约 11–18%；
若是约 85%，那就是反了。

## 哪些该精确一致，哪些不该

| | 预期 |
|---|---|
| 同一台机器、同一批版本 | 逐字节一致 |
| 同 GPU 架构、不同 PyTorch/cuDNN | 通常逐字节一致，偶尔最大差 1–2 |
| 不同 GPU 架构（A100 vs V100 等） | 少量最低有效位差异；用 `--tolerance 2`，并预期指标值在第 4 位小数上变动 |
| CPU 推理 | 未测试，不支持 |
| 不同的 `guidance_scale` / 步数 / 调度器 / 种子 | 图像完全不同，这是设计使然 |

请注意本次发布提供的是一个 **checkpoint**，而不是一次训练过程：从头重训不会逐比特复现
这份权重（数据顺序、cuDNN 非确定性、8-bit 优化器状态）。这里的可复现性论断针对的是
从发布权重出发的推理，而所报数字依赖的正是它。

## 固定种子及其局限

`seed = 42` 在协议层面固定，且 `infer.py` **逐例**重新设置生成器种子，因此某一例的输出
不依赖于它之前跑了多少例，也不依赖于它属于 1 分片中的第 0 片还是 4 分片中的第 3 片。
这正是多卡分片结果可以与单卡运行放心对比的原因。

另一面是：一个种子只是模型的一次采样。所报指标是单种子数字，逐例外观会随种子变化，
尽管质量不会。若你需要误差棒，请显式跑多个种子——不要把单种子下几个百分之一的差异
读作真实效应。
