# 2. 快速开始与 8 个内置样例

## 三条命令

```bash
apt install -y libcairo2 fonts-dejavu-core     # 见 01_installation.md
pip install -r requirements.txt
bash scripts/download_weights.sh               # -> weights/full_v2/
bash scripts/infer_samples.sh                  # 推理 + 逐像素比对，不一致时以非零码退出
```

预期输出末尾：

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

可覆盖项：

```bash
CUDA_DEVICE=cuda:1 PYTHON_BIN=/path/to/python bash scripts/infer_samples.sh out/
TSI_CKPT=/path/to/checkpoint-50000 bash scripts/infer_samples.sh    # 权重在别处
```

## `samples/` 里有什么

```
samples/
  samples.jsonl            8 条记录，自包含（725 KB）
  manifest.json            逐样例元信息 + 锁定的推理协议
  text_2_embedding.pkl     全部 41 个提示词的 CLIP 文本嵌入缓存（9.7 MB）
  raw_pics/                送入模型的 512x512 裁剪图              （8 张 png）
  mask_pics/               二值重绘 mask，255 = 重绘区域            （8 张 png）
  reference_outputs/       论文数据背后的归档模型输出              （8 张 png）
  consistency_report.json  我们自己跑的一致性验证报告
```

`samples.jsonl` 的每一行都是一个完整独立的样例：裁剪图、SAM 2 掩码、拟合几何全部以
zlib+base64 内嵌其中，**无需下载 TT100K**。`img_path` 字段只是为了溯源保留的相对路径，
推理时不会读取它。

裁剪图按**原生尺寸**存储（边长为 bbox 长边的 3 倍，这 8 例为 108–304 px），512×512 的
缩放在 `src/dataset.py` 加载时完成。

每条记录的字段：

| 字段 | 含义 |
|---|---|
| `caption` | JSON 提示词，如 `{"type": "最高限速", "info": "60"}` |
| `crop_img` | 裁剪图，原生尺寸（zlib+base64） |
| `sam_mask` | 标志牌面的 SAM 2 二值掩码（zlib+base64） |
| `bbox`、`crop_box`、`bbox_in_crop` | 原图中的标注框 / 裁剪窗口 / 裁剪坐标系下的框 |
| `mask_param` | 拟合结果：三角形为 3 个顶点，椭圆为 `(中心, 轴长, 角度)` |
| `color_result` | 每个标准色名对应的实测主导色 |
| `best_angle` | 数字的面内旋转角，仅限速类 |
| `img_path` | TT100K 中的相对源路径，仅用于溯源 |

`manifest.json` 还逐样例记录了：我们的输出文件名与论文归档文件名的映射（两者不同，
因为这 8 例被重新编号为 0..7）、标志类型、数值、形状分支，以及一句中英文说明。

## 这 8 个样例，以及为什么是这 8 个

| 输出名 | 论文归档名 | 标志类型 | 数值 | 形状 | 模板族 |
|---|---|---|---|---|---|
| `0_20.png` | `0_20.png` | 最高限速 | 20 | 椭圆 | `pl`（最高限速） |
| `1.png` | `1.png` | 注意儿童 | – | 三角 | 警告 |
| `2_40.png` | `3_40.png` | 解除限速 | 40 | 椭圆 | `pr`（解除限速） |
| `3_100.png` | `5_100.png` | 最高限速 | 100 | 椭圆 | `pl`，3 位数 |
| `4_120.png` | `10_120.png` | 最高限速 | 120 | 椭圆 | `pl`，3 位数 |
| `5.png` | `15.png` | 向右急弯路 | – | 三角 | 警告，镜像对 |
| `6_60.png` | `54_60.png` | 最低限速 | 60 | 椭圆 | `il`（最低限速，蓝底白字） |
| `7.png` | `80.png` | 右侧合流标志三角 | – | 三角 | 警告，镜像对 |

这个集合是刻意挑选的，不是随机抽取：

- **覆盖两条形状分支。** 3 个三角形走 Hough 交点拟合与三顶点仿射映射；5 个椭圆走
  `fitEllipse` 与圆→椭圆映射。
- **覆盖三个限速模板族。** `pl` 最高限速（黑字 / 白底 / 红环）、`pr` 解除限速
  （黑 / 白，带斜杠）、`il` 最低限速（蓝底白字）是三个独立的基础模板，数字锚点与配色
  各不相同——见 `data_processing/color_estimate.py` 中的 `TYPE_MAP_COLORS`。
- **覆盖 1 位、2 位、3 位数值**，因为 `calc_fs()` 会按位数缩小字号，而 3 位数正是数字
  保真最难的情形。
- **两组镜像警告类**（`向右急弯路`、`右侧合流`），它们的左右变体属于不同类别——水平翻转
  会静默改变语义。

## 输出布局

`src/infer.py` 写出三个平行目录，正是 `eval/` 直接消费的布局：

```
<output_dir>/
  raw_pics/      <name>.png   输入裁剪图（真值）
  mask_pics/     <name>.png   二值重绘 mask，255 = 重绘区域
  inpaint_pics/  <name>.png   生成结果
```

`mask_pics/` 存的是掩码本身，而不是"被遮住的预览图"——`eval/` 中的每个指标都把它的非零
像素当作评分区域，因此所有指标都只在重绘区域内计算。该掩码是标注框外扩 5 px
（`src/dataset.py` 中的 `BBOX_SHIFT`），即矩形；**精确**轮廓只用于训练损失，不用于评测。

文件名为 `{行号}.png`，限速类为 `{行号}_{数值}.png`。数字后缀**就是** OCR 真值——
`eval/metrics/compute_ocr_accuracy.py` 直接从文件名解析，因此请勿重命名这些文件。

## 跑自己的图片

两条路：

1. **走完整流水线**（推荐，也是论文的做法）：把你的图片与 TT100K 风格的
   `annotations_all.json` 过一遍 `data_processing/`——见 [03_dataset.md](03_dataset.md)——
   然后把 `--data_file` 指向产出的 `.jsonl`。
2. **手工构造记录**：按上表字段自己写 `.jsonl`。你需要一份二值标志掩码和一个形状拟合结果；
   `data_processing/step2_sam.py` 与 `step3_fit.py` 是两者的参考实现。类别必须是 `svg/`
   中有模板的 41 类之一（清单见 `data_processing/tools.py`）。

无论走哪条路，提示词词表都是封闭的。没有模板的类别既没有外观先验也没有几何先验，
且模型从未见过它的提示词嵌入。
