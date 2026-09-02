# 6. SVG 矢量模板库

## 为什么用矢量

模板库是让两路视觉先验得以成立的关键产物。用位图标志图的话，需要重采样两次——一次到正视
画布，一次经仿射变换贴到拟合几何上——最终送进模型时数字笔画已被重采样糊掉。矢量文字只在
几何确定之后栅格化**一次**，因此 ControlNet 看到的边缘在任何标志尺度下都锐利到几何允许的
极限。这一点在任务最难的地方最要紧：源图中仅 80 px 宽的标志上的三位数。

```
svg/
  warning_svg/         19 个三角警告模板，每类一个
  limit_svg/            3 个限速基础模板，不含数字
  limit_num_svg/       22 个限速模板，数字已注入
  generate_limit_num_svg.py
```

共 41 个模板 = 19 + 22，而 41 正好是已发布模型支持的类别词表
（`data_processing/tools.py` 中的 `TYPES_WARNING`、`TYPES_LIMIT_PREFIX` × `TYPES_LIMIT_VALUES`）。
文件名**就是**查表键：`src/dataset.py` 把 `{"type": "最高限速", "info": "60"}` 解析为
`svg/limit_num_svg/最高限速_60.svg`，因此重命名模板等于静默删掉一个类别。

## 生成限速模板

```bash
cd svg && python generate_limit_num_svg.py     # 就地重写 limit_num_svg/
```

三个基础模板 → 22 个文件：

| 基础文件 | 数值 | 数字锚点 (x, y) | 基准字号 | 数字颜色 |
|---|---|---|---|---|
| `最高限速.svg` | 10…120，步长 10 | (150, 150) | 200 | `#000000` |
| `最低限速.svg` | 40, 50, 60 | (20, 18) | 30 | `#ffffff` |
| `解除限速.svg` | 20…80，步长 10 | (150, 150) | 210 | `#000000` |

锚点与字号各不相同，是因为三个基础文件来自不同上游，`viewBox` 的尺度也不同——这些值不是
随意取的，也**不应该**去"统一"。

每个基础文件都带一个占位字形，注入前按元素 id 删除（`path5014`/`text5009`、
`g2743`/`g2747`、`text1353`）。注入的节点是单个 `<text>`，带
`text-anchor="middle"`、`dominant-baseline="central"`、`font-weight="bold"`，
因此数字由渲染器居中，而不是靠手算偏移。

字号随位数缩小，见 `calc_fs()`：1 位 ×1.0、2 位 ×0.85、3 位 ×0.65。没有这一档，`120`
会溢出那个 `20` 待着很宽裕的红环。

数值列表不是"所有数字"，而是 GB 5768.2 下合法的那一组。某些标注文件里存在 `pl15`，
但它不是真实存在的标志，所以 `step0` 直接丢弃而非为它编一个模板（见
[03_dataset.md](03_dataset.md)）。

## ⚠ 字体是模型的一部分

数字是 SVG 的 `<text>` 节点，所以**不是 cairosvg 在画它们——是 fontconfig 挑一个字形，
再由 cairosvg 画那个字形**。换一个字形，数字轮廓会偏移一两个像素；而由于同一个模板同时
喂给外观先验**和**几何先验，这个偏移会经两条条件通路传播，最终改变生成的像素。

这不是假设。这正是我们准备本次开源时遇到的差异：参考结果产生于一台机器，其上
`Arial`（从未安装）回退到了 DejaVu Sans；数月后该机器装上了 `liberation-fonts`，
回退目标随之改变，8 个样例中有 5 个不再逐字节一致——而肉眼看上去仍然完全合理。

现在有三重防御：

1. `generate_limit_num_svg.py` 里的 `DIGIT_FONT_FAMILY = 'DejaVu Sans'`，显式指名而非写
   `sans-serif`，并写入每一个生成出的模板。
2. `config.check_digit_font()` 在 `infer.py` 与 `train.py` 开头运行，若 `fc-match` 没能把
   DejaVu Sans 解析为其本身，会打印醒目告警。
3. `fonts-dejavu-core` 在 `requirements.txt` 与 [01_installation.md](01_installation.md)
   中被记为硬依赖。

自查方式：

```bash
fc-match "DejaVu Sans:bold"      # 必须报出一个 DejaVu 字形
grep -o 'font-family="[^"]*"' svg/limit_num_svg/最高限速_60.svg
```

如果你用别的字体重新生成模板，那你已经改变了条件分布——发布的权重是在 DejaVu Sans 下
训练的，你的输出将无法复现参考图或所报指标。

## 从模板到两路先验

两路先验都出自同一个文件，实现在 `src/dataset.py`：

**`render_svg_to_img(svg_file, color_replace)`** → 外观先验 `c_app`：

1. 以字节方式读入 SVG，在栅格化**之前**按文本替换颜色：把标准 hex 字面量
   （`#000000`、`#FFFFFF`、`#FF0000`、`#0000FF`、`#FFFF00`）替换为 K-Means 在这张图里
   实测到的颜色（来自 `step4` 的 `color_result`，以中文色名 黑/白/红/蓝/黄 为键）。
2. `cairosvg.svg2png(scale=2.0)`，随后按 alpha 包围盒裁剪、缩放到 512×512，并把轮廓外
   全部置零。

在源文本里替换而不是给栅格图调色，正是保住抗锯齿边界正确性的原因——位图色相变换会在每条
边缘留下原色的光晕。结果是一个携带**这个场景**光照的模板，这也是外观先验具备光照感知能力
（而非教科书配色）的原因。

**仿射对齐** → 几何先验 `c_geo`：

| 形状 | 映射 |
|---|---|
| 三角形 | `cv2.getAffineTransform`，从标准的 顶点/右下/左下 角 `(256,0) (512,512) (0,512)` 映到三个拟合顶点 |
| 椭圆 | 先绕中心把正视图旋转 `-best_angle`，再借长轴把圆映射到拟合椭圆 |

椭圆路径需要 `best_angle`，因为圆没有朝向：拟合椭圆告诉你投影关系，却给不出数字的面内
旋转角，后者由 `step4` 单独估计。

逐条记录查看这两路先验：

```bash
python data_processing/visualize_dataset.py <dataset.jsonl> ./svg ./vis_out
```

## 新增一个类别

1. 画出或获取 SVG。受规范约束的颜色请使用上面那组标准 hex 字面量，否则颜色替换找不到它们。
2. 命名为 `<type>.svg`（警告）或 `<type>_<value>.svg`（限速），放进对应目录。
3. 在 `data_processing/tools.py` 中注册该类别，`step0` 才不会丢弃它。
4. 若牌面既非三角也非椭圆，需在 `step3_fit.py` 中加拟合器，并在 `src/dataset.py` 中加
   仿射映射。
5. 重新训练。发布的权重从未见过新的提示词嵌入，推理会因缺 key 直接报错，而不是去猜。

## 来源与许可

这些模板**不是我们的原创美术作品**。它们衍生自 Wikimedia Commons 的 "China road sign"
系列；多数文件仍在 `sodipodi:docname` 属性中保留了上游名（例如 `上陡坡.svg` 里的
`China_road_sign_警_5a.svg`），因此来源可追溯。形状与配色方案本身遵循国标 GB 5768.2。

我们的贡献是整理出这 41 个类别、数字注入生成器，以及运行时的颜色替换——而不是底层图形本身。
若要把它们作为衍生作品的一部分再分发，请先核查你所依赖的具体 Commons 文件的许可条款。
