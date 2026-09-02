# 7. 评测

## 命令

```bash
# CPU 指标 —— 可以在 GPU 还在生成时并行跑
python eval/eval_subset.py --data_dir outputs/samples \
    --save_json outputs/samples/metrics.json \
    --metrics psnr,ssim,delta_e,edge,ocr

# GPU 指标 —— 事后合并进同一个 JSON
python eval/eval_subset.py --data_dir outputs/samples \
    --save_json outputs/samples/metrics.json \
    --metrics lpips,fid
```

`--data_dir` 就是一个推理输出目录，即 `{raw_pics, mask_pics, inpaint_pics}`——正是
`src/infer.py` 写出的布局，无需任何转换。结果会**合并**进 `--save_json` 而非覆盖，
因此上面两组命令的先后顺序任意，且单个昂贵指标可以单独重跑而不必重算其余。

额外依赖：`pip install -r requirements-eval.txt`（scikit-image、lpips、
paddleocr + paddlepaddle）。只有 OCR 指标需要 Paddle；跳过它，其余照常工作。

## 所有指标都只在 mask 内计算

除 FID 外的每个指标都取 `use_mask=True`：选中 `mask_pics/<name>.png > 0` 的像素，
也就是重绘区域。

这是唯一诚实的比较口径。mask 之外的图像是对模型本就拿到的像素的重建，把它算进来会
虚高所有指标——在内置的 8 个样例上，mask 内 PSNR 是 17.05 dB，mask 外是 36.7 dB。
若要与其他论文的数字比较，请先确认他们在哪个区域评分，再下任何结论。

所用 mask 是标注框外扩 5 px（矩形），**不是**精确拟合轮廓。轮廓由训练损失使用；
评测刻意保留更宽松的矩形框，好让生成标志与周围场景之间的接缝也被纳入评分。

## 七个指标

| 指标 | 实现 | 用途 |
|---|---|---|
| PSNR ↑ | `compute_psnr.py`，在 mask 像素上算 MSE | 像素保真度 |
| SSIM ↑ | `compute_ssim.py`，先在全图上算 SSIM map，再只对 mask 像素求均值 | 结构相似度，同时避免 mask 边界处的窗口伪影 |
| LPIPS ↓ | `compute_lpips.py`，AlexNet 主干；两张图的非 mask 像素都替换为 GT，因此只有重绘区贡献 | 感知距离 |
| FID ↓ | `compute_fid.py`，Inception-v3 pool3，`raw_pics` vs `inpaint_pics` | 分布真实性；**不适用 mask**，且它是集合级数字，在少量图像上没有意义 |
| ΔE2000 ↓ | `compute_delta_e.py`，Lab 空间的向量化 CIEDE2000 | 颜色保真度 —— 与训练项 `L_lab` 配对 |
| Edge IoU / F1 ↑ | `compute_edge_iou.py`，两张图都做 Canny (50, 150)，在 mask 内比较 | 结构保真度 —— 与训练项 `L_sobel` 配对 |
| OCR 准确率 ↑ | `compute_ocr_accuracy.py`，PaddleOCR | 任务级问题：这个标志**能读、读对了吗** |

后三个指标存在的理由是：PSNR/SSIM/LPIPS/FID 回答不了本文关心的问题。一个数字被生成为
`80` 而非 `60` 的标志，作为下游检测器的训练样本是**比无用更糟**的，但它在 PSNR 上几乎
不付代价。ΔE2000、Edge IoU、OCR 准确率各自与一个训练项配对，正是这一点闭合了
"损失在优化什么"与"评测在上报什么"之间的回路。

绝对值需要语境：PSNR 约 15 dB、Edge IoU 约 0.09，按 inpainting 的常规标尺看很差，
但它们是在一个困难的 mask 区域上算的，模型必须**合成**一个标志而不是复制一个——
有意义的比较对象是同协议下的各基线，而不是一个按整图 inpainting 校准出来的心理标尺。

## OCR 协议

在信任或比较这个数字之前，值得先读一读。

- **真值来自文件名。** `{idx}_{value}.png` → `value`。没有 `_value` 后缀的文件（警告标志）
  被跳过，因此 OCR 只在限速类样例上上报——发布模型是 5182 个测试样例中的 4601 个。
- **裁剪范围是 mask 包围盒 + 10 px**，而非整图。不这样做，OCR 引擎会把场景里的任何文字
  都读进来。
- **仅数字、match-any。** 每条识别结果被切成 token，剔除非数字字符，`"5.0"` 归一为 `"5"`；
  只要真值数字出现在这些数字 token 之中，该样例即判为正确。字符准确率与 NED 使用与真值
  编辑距离最小的那个数字 token。

match-any 规则不是宽松，而是修正。早先的协议在匹配前把所有识别文本拼接起来，于是只要
相邻标志或背景文字进入裁剪范围，一个正确的生成结果就会被判错。在**真实**的 TT100K
照片上实测，该协议的上限只有 **71.9%**——即便有一个完美的生成器，你也不可能超过它。
在仅数字协议下，同样的真实图像天花板是 **97.75%**，因此这个指标现在衡量的是生成器，
而不是 OCR 引擎对杂乱背景的容忍度。

上报分数时请同时给出天花板。`91.09%` 对应 `97.75%` 的真实照片天花板，
与 `91.09%` 对应 100%，是完全不同的两个论断。

## 发布模型，TT100K-2021 完整测试集

`weights/full_v2`，5182 个样例（OCR 在其中 4601 个限速样例上）：

| PSNR↑ | SSIM↑ | LPIPS↓ | FID↓ | ΔE2000↓ | EdgeIoU↑ | EdgeF1↑ | OCR↑ | CharAcc↑ | NED↑ |
|---|---|---|---|---|---|---|---|---|---|
| 15.53 | 0.5342 | 0.0393 | 4.22 | 12.40 | 0.0869 | 0.1441 | **91.09%** | 92.68% | 0.9273 |

## 验证你的评测环境

内置的 8 个样例是该测试集的子集，因此无需完整数据集也能端到端检查评测通路：

```bash
bash scripts/infer_samples.sh outputs/samples
python eval/eval_subset.py --data_dir outputs/samples \
    --save_json outputs/samples/metrics.json --metrics psnr,ssim,delta_e,edge
```

8 样例上的预期结果（V100，已安装 DejaVu Sans）：

```
psnr    17.0541
ssim     0.6114
delta_e 10.7677   (median 9.7703, p90 15.2889)
edge_iou 0.0790   edge_f1 0.1451
```

这些是 8 例的数字，与上面的全量表格不同——这是预期行为。应当**精确**吻合的是逐图数值，
我们已与论文归档的 `metrics.json` 逐一核对：

| 样例 | PSNR（本代码） | PSNR（论文归档） | SSIM（本代码） | SSIM（论文归档） |
|---|---|---|---|---|
| `0_20.png` | 15.6597 | 15.6597 | 0.5841 | 0.5841 |
| `1.png` | 15.2800 | 15.2800 | 0.6379 | 0.6379 |
| `2_40.png` | 11.3279 | 11.3279 | 0.2995 | 0.2995 |
| `3_100.png` | 19.3787 | 19.3787 | 0.5952 | 0.5952 |
| `4_120.png` | 17.7388 | 17.7388 | 0.5306 | 0.5306 |
| `5.png` | 17.3134 | 17.3134 | 0.6717 | 0.6717 |
| `6_60.png` | 20.6830 | 20.6830 | 0.8379 | 0.8379 |
| `7.png` | 19.0517 | 19.0517 | 0.7345 | 0.7345 |

8 例全部四位小数一致 —— 完整证据链（含逐字节图像比对）见
[08_reproducibility.md](08_reproducibility.md)。

不要在 8 张图上算 FID。它需要每个集合数千个样本才有意义；8 张图上它会返回一个数字，
而那个数字是噪声。

## 对标模型

各基线模型的比较代码**不在**本次发布范围内——它们是第三方模型，各有自己的许可与权重，
且为它们复现我们的数字意味着运行它们的代码而非我们的代码。论文表 2 记录了所用设置。
在完全相同的协议下评测**本**模型所需的一切，都已在这里。
