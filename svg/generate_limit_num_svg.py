"""Generate one SVG per legal speed-limit value / 为每个合法限速数值生成一个 SVG.

The three base templates in `limit_svg/` carry the sign outline and colour blocks but
no digits. This script strips the placeholder glyphs by element id and injects the
target number as a centred bold `<text>` node, producing the 22 templates in
`limit_num_svg/` that the appearance / geometry priors index into.

`limit_svg/` 下的三个基础模板只有轮廓与色块、不含数字。本脚本按元素 id 移除占位字形，
并注入居中加粗的目标数字 `<text>` 节点，生成 `limit_num_svg/` 下 22 个模板，供外观与
几何先验索引。

Because the digits are vector text rather than raster pixels, they stay perfectly sharp
after the affine warp onto the fitted ellipse -- this is why the geometry prior can be
built at any scale without resampling artefacts.
数字是矢量文本而非栅格像素，因此在仿射对齐到拟合椭圆后仍然锐利——这也是几何先验可在
任意尺度构建而无重采样伪影的原因。

FONT: the digits are a `<text>` node, so their rasterisation depends on which font the
system resolves. `DejaVu Sans Bold` is named explicitly because that is the font the
released model was trained and evaluated with, and rendering the templates with any
other face perturbs both priors -- enough to change the output pixels. Install it with
`apt install fonts-dejavu-core` / `dnf install dejavu-sans-fonts` before use.

字体：数字为 `<text>` 节点，其栅格化结果取决于系统解析到的字体。此处显式指定
`DejaVu Sans Bold`，因为已发布模型的训练与评测均使用该字体；换用其他字形会同时扰动
两路先验，足以改变输出像素。使用前请安装：`apt install fonts-dejavu-core` /
`dnf install dejavu-sans-fonts`。

Usage / 用法:
    python generate_limit_num_svg.py            # regenerates limit_num_svg/ in place
"""

import xml.etree.ElementTree as ET
import os
import copy


NS = 'http://www.w3.org/2000/svg'

# The face the released model was trained/evaluated with. Naming it explicitly (rather
# than a generic 'sans-serif') is what keeps template rasterisation identical across
# machines.
# 已发布模型训练/评测所用字形。显式指定（而非泛化的 'sans-serif'）是保证不同机器上
# 模板栅格化结果一致的关键。
DIGIT_FONT_FAMILY = 'DejaVu Sans'


def remove_by_id(root, eid):
    """Remove an element by its ID from anywhere in the tree."""
    for p in root.iter():
        for c in list(p):  # 必须使用 list(p) 创建副本进行遍历，否则在遍历过程中修改子节点会出错
            if c.get('id') == eid:
                p.remove(c)


def add_text(parent, txt, x, y, size, color='#000000'):
    t = ET.SubElement(parent, f'{{{NS}}}text')
    t.set('x', str(x))
    t.set('y', str(y))
    t.set('text-anchor', 'middle')
    t.set('dominant-baseline', 'central')
    t.set('font-family', DIGIT_FONT_FAMILY)
    t.set('font-size', str(round(size, 1)))
    t.set('font-weight', 'bold')
    t.set('fill', color)
    t.text = txt


def calc_fs(text, base):
    """Calculate font size based on text length."""
    n = len(text)
    if n <= 1:
        return base
    if n <= 2:
        return base * 0.85
    if n <= 3:
        return base * 0.65
    return base * 0.55


def save(root, path):
    ET.ElementTree(root).write(path, encoding='unicode', xml_declaration=True)
    print(f'  -> {os.path.basename(path)}')


def generate(template, values, remove_ids, tx, ty, base_font, color, input_dir, output_dir):
    """Generic generator for sign variants."""
    tree = ET.parse(os.path.join(input_dir, template))
    for val in values:
        root = copy.deepcopy(tree.getroot())
        for rid in remove_ids:
            remove_by_id(root, rid)

        txt = str(val)
        fs = calc_fs(txt, base_font)
        add_text(root, txt, tx, ty, fs, color)

        save(root, os.path.join(output_dir, f'{template.split(".")[0]}_{str(val)}.svg'))


if __name__ == '__main__':
    print(__file__)

    # Resolve relative to this file so the script works from any cwd.
    here = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(here, 'limit_svg')
    output_dir = os.path.join(here, 'limit_num_svg')
    os.makedirs(output_dir, exist_ok=True)

    print('最高限速:')
    generate('最高限速.svg', [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120],
            ['path5014', 'text5009'],
            150, 150, 200, '#000000', input_dir, output_dir)

    print('\n最低限速:')
    generate('最低限速.svg', [40, 50, 60],
            ['g2743', 'g2747'],
            20, 18, 30, '#ffffff', input_dir, output_dir)

    print('\n解除限速:')
    generate('解除限速.svg', [20, 30, 40, 50, 60, 70, 80],
            ['text1353'],
            150, 150, 210, '#000000', input_dir, output_dir)
