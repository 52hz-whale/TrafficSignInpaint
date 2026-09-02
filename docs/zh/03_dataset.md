# 3. 数据集构建流水线

本流水线把带 bbox 标注的标志数据集转换成 `train.py` 与 `infer.py` 消费的 `.jsonl`。
每个阶段都是纯粹的 `jsonl -> jsonl` 变换，图像数据以 zlib+base64 blob 内嵌在记录里——
因此任一阶段都可以单独重跑、分片、检查，无需额外的图像文件旁路。

论文在 167 万张高德内部图像上训练（未开源），在 TT100K-2021 上评测。这里的代码是按
TT100K 的标注格式写的：用于 TT100K 可直接使用，用于自有标注则替换 `step0` 即可——
下游各阶段与标注格式无关。

## 一条命令

```bash
export SAM2_CHECKPOINT=/path/to/sam2.1_hiera_large.pt
export PYTHONPATH=/path/to/sam2                       # SAM 2 源码检出目录
export HF_HOME=/path/to/hf_cache                      # 可选

bash data_processing/run_all_tt100k.sh /path/to/tt100k_2021 /path/to/output
```

`tt100k_root` 需包含 `annotations_all.json` 以及 `train/` `test/` `other/` 三个图像目录，
即 TT100K-2021 官方发布的结构。

按机器规格调整 worker 数：

```bash
CPU_WORKERS=64 GPU_WORKERS=8 bash data_processing/run_all_tt100k.sh <root> <out>
```

step 1、3、4 是 CPU 密集型，随核数扩展；step 2 是 GPU 密集型，随显存扩展。
`run_parallel.sh` 会把 worker 轮转分配到所有可见 GPU 上，并在 Ctrl+C 时杀掉整个进程组。

最终产物：

```
<output>/step5_final/dataset.jsonl          训练 / 推理数据集
<output>/step5_final/text_2_embedding.pkl   CLIP 文本嵌入缓存（仅训练需要）
```

## 前置依赖：SAM 2

它不在 PyPI 上。按其官方说明克隆并安装，然后把路径告诉流水线：

```bash
git clone https://github.com/facebookresearch/sam2 && cd sam2 && pip install -e .
# 从 SAM 2 仓库下载 sam2.1_hiera_large.pt
export SAM2_CHECKPOINT=$PWD/checkpoints/sam2.1_hiera_large.pt
export SAM2_CONFIG=configs/sam2.1/sam2.1_hiera_l.yaml     # 默认值，通常无需改动
```

SAM 2 **仅**用于数据流水线。推理、训练、评测都不会 import 它。

## 六个阶段

### step0 —— 标注 → 每个实例一条扁平记录

```bash
python step0_format_input.py <annotations_all.json> <output_dir>
# -> <output_dir>/step0_input/input.jsonl   {caption, img_path, bbox}
```

类别过滤发生在这一步，而且很严格：只有**有 SVG 模板的那 41 类**能通过——22 个限速变体
（`pl`/`pr`/`il` + 一个国标允许的数值）与 19 个三角警告类。其余全部丢弃，包括国标
GB 5768.2 里并不存在的限速值（例如 `pl15` 标注）。

这是方法的硬约束，不是图方便：没有模板就既没有外观先验也没有几何先验，而且提示词嵌入
从未被训练过。词表定义在 `data_processing/tools.py` 的 `TYPES_WARNING`、
`TYPES_LIMIT_PREFIX`、`TYPES_LIMIT_VALUES`。

`caption` 以 JSON 字符串输出，如 `{"type": "最高限速", "info": "60"}`。**结构本身**就是
关键——`info` 字段把数值放在一个模型可以独立注意的槽位里。

### step1 —— 随机方形裁剪

```bash
bash run_parallel.sh step1_crop.py <data_dir> 32
```

裁剪边长 = **bbox 长边的 3 倍**；位置随机，但要求 bbox 距裁剪边界至少留出其长边的一半；
越界区域补零。

注意裁剪图按**原生尺寸**存储（因此逐样本不同，从远处小标志的约 100 px 到几百 px）。
到 512×512 的缩放发生在更后面，即 `src/dataset.py` 的加载时。有两点后果值得知道：

- 无论标志在源图中有多少像素，它在画幅中始终占据相同的**相对**尺度（约 1/3），
  模型不必去泛化取景方式；
- 小标志会被**上采样**到 512² 的工作分辨率——这正是本方法能用于小目标增强的原因：
  模型在原始裁剪从未拥有过的分辨率上合成细节。

位置随机化很重要。如果标志永远正好居中，模型就会把裁剪几何当作捷径来学，而不是学标志本身，
随后在任何标志不居中的真实图像上失效。

### step2 —— SAM 2 分割

```bash
bash run_parallel.sh step2_sam.py <data_dir> 8
```

标注 bbox 作为 **box prompt** 送给 SAM 2（`sam2.1_hiera_large`）。无需人工点选，
因此整个语料可以无人值守地跑完。输出是标志牌面的二值掩码。

### step3 —— 拟合解析形状

```bash
bash run_parallel.sh step3_fit.py <data_dir> 32
```

| 类别 | 拟合方式 | 存储形式 |
|---|---|---|
| 警告（三角） | `cv2.HoughLinesP`（threshold 25、minLineLength 50、maxLineGap 35），枚举直线三元组求交点，取与 SAM 掩码 IoU 最高的三角形 | 3 个顶点 |
| 限速（圆形） | 对最大轮廓做 `cv2.fitEllipse` | `(中心, 轴长, 角度)` |

**拟合与掩码不一致的样本会被丢弃**——三角形 IoU < 0.90、椭圆 IoU < 0.93。错误的几何先验
会主动教模型错误的投影关系；少一个样本比这便宜得多。

这个拟合结果就是几何先验。三个顶点、或者 (中心, 轴长, 角度)，完整刻画了透视如何把标志
投影到这张图像里——而这恰恰是文本提示无法承载的信息。

### step4 —— 实测主导色 + 数字朝向

```bash
bash run_parallel.sh step4_color.py <data_dir> 32
```

提取两个量，二者都无法从标签反推：

- **`color_result`** —— 在拟合轮廓内部，于 Lab 空间做 K-Means（`K` = 该类别的标准色数量，
  2–3；`n_init=20`，固定随机种子）得到聚类中心，再与该类别的标准色名做**双射**匹配。
  结果是**当前光照下实际观测到的颜色**，这正是外观先验具备光照感知能力（而不是教科书配色）
  的原因。配色方案见 `color_estimate.py` 的 `TYPE_MAP_COLORS`：最高限速 = 黑/白/红、
  最低限速 = 蓝/白、解除限速 = 黑/白、警告 = 黑/黄。
- **`best_angle`**（仅限速类）—— 把椭圆矫正回圆形，再由数字聚类像素的最小外接方向估计数字的
  面内旋转角，使模板可以反向旋转对齐。

朝向估计不呈单峰、或数字像素过少的样本会被丢弃。

### step5 —— 合并、打散、预计算提示词嵌入

```bash
python step5_concat_and_embedding.py <data_dir>
```

合并各分片、做全局打散（使顺序读取的 `IterableDataset` 天然独立同分布），并为**封闭词表里
的每一个提示词**计算一次 CLIP 文本嵌入，缓存到 `text_2_embedding.pkl`。

正因为词表是封闭的，训练时完全不必运行文本编码器——它直接不存在于训练时的显存预算里。
推理根本不需要这个 pickle（发布的 `samples/text_2_embedding.pkl` 只是为了让训练冒烟测试
能开箱即用）。

## 检查产出

```bash
python data_processing/visualize_dataset.py <data_dir>/step5_final/dataset.jsonl ./svg ./vis_out
```

对每个抽样记录并排渲染六列：裁剪图、矩形重绘掩码、精确形状掩码、被遮住的输入、
重着色后的正视模板（`c_app`）、仿射对齐后的模板（`c_geo`）。在投入 GPU-天训练之前先跑这个：
系统性的几何或颜色错误在这里一目了然，而在损失曲线上完全看不出来。

## 记录格式

每行一个 JSON 对象。`<blob>` 表示 `{"data": <zlib 压缩后再 base64>, "dtype": ..., "shape": ...}`，
由 `src/dataset.py` 的 `decode_array_from_json` 解码。

| 字段 | 产生阶段 | 内容 |
|---|---|---|
| `caption` | step0 | JSON 提示词字符串 |
| `img_path` | step0 | 源图路径 |
| `bbox` | step0 | 原图中的 `[x1, y1, x2, y2]` |
| `crop_box` | step1 | 原图中的裁剪窗口 |
| `bbox_in_crop` | step1 | 裁剪坐标系下的 bbox（原生裁剪尺寸，**不是** 512） |
| `crop_img` | step1 | `<blob>` S×S×3 uint8，S = bbox 长边的 3 倍 |
| `sam_mask` | step2 | `<blob>` S×S bool |
| `mask_param` | step3 | 3 个顶点，或 `[中心, 轴长, 角度]`——均在裁剪坐标系下 |
| `color_result` | step4 | `{标准色名: 实测 RGB}` |
| `best_angle` | step4 | 数字旋转角（度），仅限速类 |

`src/dataset.py::trafficsign_preprocess()` 是这个格式的唯一消费者；若要手工造记录，
请读它。

## 适配其它数据集

用一个能输出 `{caption, img_path, bbox}` 的脚本替换 `step0_format_input.py`，其余保持不变。
对标注的要求：

1. 每个标志实例一个轴对齐 bbox。
2. 类别能映射到受支持的 41 个模板之一——或者你自己往 `svg/` 加模板并在 `tools.py` 注册。
   新类别需要重新训练；已发布权重从未见过它们。
3. 标志牌面是三角形或圆形。`step3` 没有别的拟合器；矩形或八角形标志需要新的拟合方法，
   以及 `src/dataset.py` 中新的仿射映射。
