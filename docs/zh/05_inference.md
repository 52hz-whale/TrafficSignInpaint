# 5. 推理

## 锁定的推理协议

论文里的每一个数字、`samples/reference_outputs/` 里的每一张图，都是在下面这组设置下产生的。
它们是 `src/config.py` 中的默认值，且 `infer.py` 每次运行都会打印，因此任何一份日志都能
追溯回它对应的配置：

| 设置 | 取值 | 命令行开关 |
|---|---|---|
| 无分类器引导强度 | 3.0 | `--guidance_scale` |
| IP-Adapter 强度 | 1.0 | `--ip_adapter_scale` |
| ControlNet 条件强度 | 0.75 | `--controlnet_conditioning_scale` |
| 采样步数 | 20 | `--num_inference_steps` |
| 调度器 | UniPC | `--scheduler` |
| 随机种子 | 42 | `--seed` |
| 精度 | 全程 fp32 | — |

其中两项在改动之前值得先理解：

- **`guidance_scale = 3.0`** 对 SD1.5 而言偏低。之所以可以这么低，是因为外观先验与几何
  先验已经把"该画什么"钉死了；继续加大引导，主要效果是把对比度与饱和度推离实测颜色，
  而 ΔE2000 指标会立刻惩罚这一点。
- **`controlnet_conditioning_scale = 0.75`，不是 1.0。** 取 1.0 时模板边缘被复现得过于
  字面，标志看起来像贴上去的而不是拍出来的——合成的标志不再继承场景的模糊、噪声与光照。
  0.75 保住了几何，同时给模型留出把它融进场景的余地。

改这些值都是正当的研究行为，但输出将不再与 `samples/reference_outputs/` 一致，
所报指标也不再适用。上报数字时请说明你用了哪组取值。

## 命令行

```bash
cd src && python infer.py [options]
```

| 开关 | 默认值 | 含义 |
|---|---|---|
| `--data_file` | `samples/samples.jsonl` | 要跑的预处理 `.jsonl` |
| `--svg_dir` | `svg/` | 模板库根目录 |
| `--output_dir` | `outputs/samples` | 三个输出目录的落盘位置 |
| `--unet_weights` | `weights/full_v2/model.safetensors` | UNet + IP-Adapter 权重 |
| `--controlnet_weights` | `weights/full_v2/model_1.safetensors` | ControlNet 权重 |
| `--device` | `cuda:0` | torch 设备 |
| `--line_indices` | – | 只跑这些行号（0 起） |
| `--limit` | – | 只跑前 N 行 |
| `--shard_id` / `--num_shards` | `0` / `1` | 数据并行分片 |
| `--overwrite` | 关 | 对已有输出的样例重新计算 |

路径也可以从环境变量给（`TSI_DATA_FILE`、`TSI_SVG_DIR`、`TSI_CKPT`），在启动脚本里通常
更清爽——见 [01_installation.md](01_installation.md)。

不带 `--overwrite` 时，已存在的输出会被跳过。因此中断的任务只要重发同一条命令即可续跑。

## 多卡

分片是在选定行上做轮转，每张卡一个进程：

```bash
for i in 0 1 2 3; do
    python infer.py --data_file data/dataset.jsonl --output_dir outputs/run1 \
        --device cuda:$i --shard_id $i --num_shards 4 &
done
wait
```

四个进程写入**同一个** `--output_dir`；文件名带行号，因此不会冲突。评测随后在合并后的
目录上跑一次即可。

注意 `infer.py` 内部的顺序：先按 `--line_indices` / `--limit` 选取，**再**取分片。因此
`--limit 100 --num_shards 4` 评测的是与单卡 `--limit 100` 完全相同的那 100 例，只是拆成
四份——子集不会随分片数静默改变。

## 输出

```
<output_dir>/
  raw_pics/      <name>.png   输入裁剪图，即重建目标
  mask_pics/     <name>.png   二值重绘 mask，255 = 重绘区域
  inpaint_pics/  <name>.png   生成结果
```

`<name>` 为 `{行号}.png`，限速类为 `{行号}_{数值}.png`。数字后缀就是 OCR 真值，
由 `eval/metrics/compute_ocr_accuracy.py` 直接从文件名解析——**请勿重命名输出文件**。

这正是 `eval/eval_subset.py` 期望的布局，因此评测不需要任何中间步骤：
`python eval/eval_subset.py --data_dir <output_dir> ...`（见 [07_evaluation.md](07_evaluation.md)）。

## 模型是怎么装配起来的

`src/model.py::build_inference_pipeline()` 从两处来源装配管线，值得分清哪部分来自哪里：

| 组件 | 来源 |
|---|---|
| UNet（含 IP-Adapter 投影层与解耦交叉注意力）、ControlNet | **我们的 checkpoint**，100% 的参数 |
| VAE、CLIP 文本编码器、tokenizer、scheduler 配置 | 基座 SD1.5-Inpainting，未改动也未训练 |
| CLIP **图像**编码器 | IP-Adapter 仓库，冻结 |

由于 UNet 与 ControlNet 的每一个参数都由我们的 checkpoint 提供，基座 UNet（3.4 GB）与
Canny ControlNet（1.4 GB）的权重文件根本不会被读取：两个模型仅由各自的 config 在 meta
设备上建出架构（`accelerate.init_empty_weights`），再由我们的 `.safetensors` 经
`load_state_dict(..., strict=True, assign=True)` 直接实体化。因此只做推理的用户完全不需要
下载那 4.8 GB，热缓存下装配耗时 1.5 s 而非 4.7 s（本机实测）。

`pipeline.load_ip_adapter(...)` 仍会调用，但要的是它的**架构改造**而不是权重：它装入
`encoder_hid_proj` 并把交叉注意力换成解耦 processor，使 UNet 的 state_dict 从 686 个 key
变为 722 个。这一改造没有序列化形式——`save_pretrained`/`from_pretrained` 会静默丢弃全部
36 个 IP-Adapter key，只提示它们 "were not used"——所以每次加载都必须重放一次，也正因如此，
目前的 diffusers 无法把本模型发布成一个自包含的 `from_pretrained` 权重。

`strict=True` 是安全网：key 不匹配意味着 checkpoint 与架构不一致；又因为骨架起始于 meta
设备，它同时证明了每个参数都拿到了真实张量。加载后还会显式扫描全部管线组件，一旦仍有张量
留在 meta 上就直接报错。

训练则相反——`get_models()` 会真正读取基座 UNet 与 ControlNet 权重，因为在那里它们**就是**
初始化值。

## 每个样例内部发生了什么

`src/dataset.py::trafficsign_preprocess()` 从一行 `.jsonl` 构建五个数组，均为 512×512：

1. `raw_img` —— 裁剪图，从原生尺寸缩放而来。
2. `inpaint_mask_img` —— 标注框外扩 5 px 后填充：重绘区域。
3. `shape_mask_img` —— 精确拟合轮廓（三角形或椭圆）。仅训练使用。
4. `ip_adapter_img` —— 替换为实测颜色后的正视模板 → `c_app`。
5. `controlnet_img` —— 同一模板仿射变换对齐到拟合几何 → `c_geo`。

提示词（`caption`）经冻结的 CLIP 文本编码器成为 `c_sem`。三路先验在构造上是正交的：
语义在文本流、外观在图像嵌入流、几何在 ControlNet 分支。第 4、5 项的生成方式见
[06_svg_templates.md](06_svg_templates.md)。

## 可控编辑

同一套机制也能做受控编辑而非重建——保留场景与几何，改变标志的内容。在记录副本里修改
`caption`（以及对应的 `color_result` 键），然后：

```bash
python infer.py --data_file my_edits.jsonl --line_indices 0 --output_dir outputs/edit
```

新类别必须是有模板的那 41 类之一，且形状必须留在同一族内：三角形拟合承载不了圆形限速标志，
因为 `mask_param` 是三个顶点，仿射映射也是由它们构建的。

## 开销

| | 实测 |
|---|---|
| 单例，V100-SXM2-32GB，20 步，fp32 | 5.5 s（论文附录在其参考机器上报 8.81 s） |
| GPU 显存峰值 | 8.67 GB |

两个数字都来自内置 8 样例那次运行。显存主要由 fp32 的 UNet + ControlNet 决定，与 batch
无关，因此更大的卡只能通过开更多并行进程来换吞吐。单进程 10 GB 就够。

## 排障

| 现象 | 原因 |
|---|---|
| `Weight file not found` | 没跑 `scripts/download_weights.sh`，或 `TSI_CKPT` 指到了别处 |
| `model is not cached locally` | 设了 `TSI_OFFLINE=1` 但 `HF_HOME` 缓存为空或不完整 |
| `[config] 'DejaVu Sans' is not installed` | 缺 `fonts-dejavu-core` —— 输出将与参考图不一致 |
| 标志看着对但数字不对 | 几乎总是字体问题而非模型问题 —— 见 [08_reproducibility.md](08_reproducibility.md) |
| 提示词上报 `KeyError` | 该类别没有模板 / 没有训练过的嵌入 |
