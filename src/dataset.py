"""Condition construction & dataset / 条件构建与数据集.

Turns one line of the preprocessed .jsonl into the four tensors the model consumes:

    raw_img          the 512x512 crop centred on the sign (reconstruction target)
    inpaint_mask_img rectangular repaint region (bbox dilated by 5 px)
    shape_mask_img   exact sign silhouette (triangle / ellipse), scopes the dual loss
    ip_adapter_img   front-view SVG template recoloured with the measured dominant
                     colours  -> appearance prior c_app
    controlnet_img   the same template affine-warped onto the fitted geometry
                     -> geometry prior c_geo

The two priors are a deterministic function of (class label, fitted geometry,
measured colours), i.e. of information already contained in the annotation. No
extra supervision is introduced.

两路先验是（类别标签、拟合几何、实测颜色）的确定性函数，即标注中已有的信息，
并未引入额外监督。
"""

import base64, cv2, zlib, pickle, torch, json
from PIL import Image
import numpy as np
from io import BytesIO
import cairosvg
from transformers import CLIPImageProcessor


def decode_array_from_json(obj):
    data = zlib.decompress(base64.b64decode(obj['data']))
    arr = np.frombuffer(data, dtype=np.dtype(obj['dtype'])).reshape(obj['shape'])
    return arr


def sort_triangle_points(points):
    """
    将三角形三个点排序为：
    [顶点, 右下角, 左下角]
    """
    assert len(points) == 3

    points = sorted(points, key=lambda p: p[1])
    top = points[0]
    bottom_two = sorted(points[1:], key=lambda p: p[0])
    left_bottom = bottom_two[0]
    right_bottom = bottom_two[1]

    return np.float32([top, right_bottom, left_bottom])


def circle_2_ellipse_by_major_axis(img, ellipse):
    H, W = img.shape[:2]
    assert H == W and H == 512
    side = W
    (cx, cy), (w, h), angle = ellipse
    if h > w:
        w, h = h, w
        angle += 90.0

    # 旋转矩阵
    theta = np.deg2rad(angle)
    c = np.cos(theta)
    s = np.sin(theta)
    R = np.array([
        [c, -s],
        [s,  c]
    ], dtype=np.float32)

    # 缩放矩阵
    sx = w / side
    sy = h / side
    S = np.array([
        [sx, 0],
        [0, sy]
    ], dtype=np.float32)


    A = R @ S @ R.T

    # 保证原图中心映射到目标椭圆中心
    src_center = np.array([side / 2.0, side / 2.0], dtype=np.float32)
    dst_center = np.array([cx, cy], dtype=np.float32)
    t = dst_center - A @ src_center

    # 2x3 仿射矩阵
    M = np.hstack([A, t.reshape(2, 1)])

    warped = cv2.warpAffine(
        img,
        M,
        (512, 512),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )
    return warped


def render_svg_to_img(svg_file, color_replace=None):
    svg_content = open(svg_file, 'rb').read()
    if color_replace is not None:
        for old_color_chinese, new_color_values in color_replace.items():
            new_color = new_color_values['hex'].encode('utf-8')
            if old_color_chinese == '黑':
                svg_content = svg_content.replace(b"#000000", new_color)
            if old_color_chinese == '白':
                svg_content = svg_content.replace(b"#FFFFFF", new_color).replace(b"#ffffff", new_color)
            if old_color_chinese == '红':
                svg_content = svg_content.replace(b"#FF0000", new_color).replace(b"#ff0000", new_color)
            if old_color_chinese == '蓝':
                svg_content = svg_content.replace(b"#0000FF", new_color).replace(b"#0000ff", new_color)
            if old_color_chinese == '黄':
                svg_content = svg_content.replace(b"#FFFF00", new_color).replace(b"#ffff00", new_color)

    png_bytes = cairosvg.svg2png(bytestring=svg_content, scale=2.0)
    pil_img = Image.open(BytesIO(png_bytes)).convert('RGBA')
    svg_rgba = np.array(pil_img)
    _, svg_mask = cv2.threshold(svg_rgba[:, :, 3], 10, 255, cv2.THRESH_BINARY)

    # 最小包围
    coords = cv2.findNonZero(svg_mask)
    x, y, w, h = cv2.boundingRect(coords)
    svg_rgb = svg_rgba[y:y+h, x:x+w, :3]
    svg_mask = svg_mask[y:y+h, x:x+w]

    svg_rgb = cv2.resize(svg_rgb, (512, 512), interpolation=cv2.INTER_LANCZOS4)
    svg_mask = cv2.resize(svg_mask, (512, 512), interpolation=cv2.INTER_NEAREST)

    svg_rgb[svg_mask < 127, :] = 0

    return svg_rgb, svg_mask


def trafficsign_preprocess(line_idx, json_line, svg_dir):
    '''Build all conditions for one sample (visualisation-friendly uint8 arrays).

    为单个样本构建全部条件（便于可视化的 uint8 数组）。
    '''
    item = json.loads(json_line)
    text = item["caption"]
    type_info = json.loads(text)
    is_triangle = ('限速' not in type_info['type'])

    # 原图 512*512*3 RGB uint8 0-255
    raw_img = decode_array_from_json(item['crop_img'])
    image_size = raw_img.shape[:2]
    assert image_size[0] == image_size[1]
    raw_img = cv2.resize(raw_img, (512, 512), interpolation=cv2.INTER_LANCZOS4)

    # 矩形重绘区域mask图 512*512 uint8 {0, 255}
    bbox = item['bbox_in_crop']
    x_min, y_min, x_max, y_max = bbox['xmin'], bbox['ymin'], bbox['xmax'], bbox['ymax']
    inpaint_mask_img = np.zeros(image_size, dtype=np.uint8)
    BBOX_SHIFT = 5
    cv2.rectangle(inpaint_mask_img, (int(x_min-BBOX_SHIFT), int(y_min-BBOX_SHIFT)), (int(x_max+BBOX_SHIFT), int(y_max+BBOX_SHIFT)), color=255, thickness=-1)
    inpaint_mask_img = cv2.resize(inpaint_mask_img, (512, 512), interpolation=cv2.INTER_NEAREST)
    
    # 精确形状mask图 512*512 uint8 {0, 255}
    mask_param = item['mask_param']
    shape_mask_img = np.zeros((512, 512), dtype=np.uint8)
    if is_triangle:
        mask_param = [[int(a), int(b)] for a, b in mask_param]
        cv2.fillPoly(shape_mask_img, [np.array(mask_param)], color=255)
    else:
        cv2.ellipse(shape_mask_img, mask_param, color=255, thickness=-1)

    # ip_adapter图 512*512*3 RGB uint8 0-255
    if is_triangle:
        svg_file = f'{svg_dir}/warning_svg/{type_info["type"]}.svg'
    else:
        svg_file = f'{svg_dir}/limit_num_svg/{type_info["type"]}_{type_info["info"]}.svg'
    # 注入 KMeans 实测主导色，使模板外观与当前光照一致
    ip_adapter_img, _ = render_svg_to_img(svg_file, color_replace=item['color_result'])

    # controlnet图 512*512*3 RGB uint8 0-255
    if is_triangle:
        M = cv2.getAffineTransform(
            np.float32([[256, 0], [512, 512], [0, 512]]),
            sort_triangle_points(mask_param)
        )
        controlnet_img = cv2.warpAffine(ip_adapter_img, M, (512, 512))
    else:
        best_angle = float(item['best_angle'])
        M = cv2.getRotationMatrix2D((256, 256), -best_angle, 1.0)
        rotated_circle_img = cv2.warpAffine(ip_adapter_img, M, (512, 512))
        controlnet_img = circle_2_ellipse_by_major_axis(rotated_circle_img, mask_param)

    return {
        "idx": line_idx,
        "text": text,
        "raw_img": raw_img,
        "inpaint_mask_img": inpaint_mask_img,
        "shape_mask_img": shape_mask_img,
        "ip_adapter_img": ip_adapter_img,
        "controlnet_img": controlnet_img,
    }


class TrafficSignDataset(torch.utils.data.IterableDataset):
    
    def __init__(self, json_file, text_2_embedding_map_file, svg_dir):
        self.TEXT_2_EMBEDDING_MAP = pickle.load(open(text_2_embedding_map_file, "rb"))
        self.total_lines = sum(1 for _ in open(json_file))
        self.input_json_file = json_file
        self.svg_dir = svg_dir

    def __len__(self):
        return self.total_lines
    
    def postprocess(self, predata):
        '''torch化的训练数据'''

        def process_mask_img_torch(mask_img):
            mask_img = np.array(mask_img).astype(np.float32) / 255.0
            mask_img = torch.from_numpy(mask_img[None, ...])
            mask_img[mask_img < 0.5] = 0
            mask_img[mask_img >= 0.5] = 1
            return mask_img
        
        def process_img_torch(img):
            img = np.array(img).astype(np.float32) / 255.0
            img = torch.from_numpy(img.transpose(2, 0, 1))
            img = 2.0 * img - 1.0
            return img

        postdata = {}
        '''
        text_embedding              torch.Size([77, 768])        torch.float32
        raw_img_torch               torch.Size([3, 512, 512])    torch.float32
        inpaint_mask_img_torch      torch.Size([1, 512, 512])    torch.float32
        shape_mask_img_torch        torch.Size([1, 512, 512])    torch.float32
        ip_adapter_img_torch        torch.Size([3, 224, 224])    torch.float32
        controlnet_img_torch        torch.Size([3, 512, 512])    torch.float32
        '''
        postdata['idx'] = predata['idx']
        postdata['text_embedding'] = self.TEXT_2_EMBEDDING_MAP[predata['text']][0]
        postdata['raw_img_torch'] = process_img_torch(predata['raw_img'])
        postdata['inpaint_mask_img_torch'] = process_mask_img_torch(predata['inpaint_mask_img'])
        postdata['shape_mask_img_torch'] = process_mask_img_torch(predata['shape_mask_img'])
        postdata['ip_adapter_img_torch'] = CLIPImageProcessor()(images=predata['ip_adapter_img'], return_tensors="pt").pixel_values[0]
        postdata['controlnet_img_torch'] = process_img_torch(predata['controlnet_img'])
        
        return postdata
    
    def __iter__(self):
        with open(self.input_json_file) as f:
            for line_idx, line in enumerate(f):
                predata = trafficsign_preprocess(line_idx, line, self.svg_dir)
                postdata = self.postprocess(predata)
                yield postdata


def collate_fn(examples):
    return {
        "idxs": torch.tensor(sorted([example["idx"] for example in examples])),
        "text_embeddings": torch.stack([example["text_embedding"] for example in examples]),
        "raw_imgs": torch.stack([example["raw_img_torch"] for example in examples]),
        "inpaint_mask_imgs": torch.stack([example["inpaint_mask_img_torch"] for example in examples]),
        "shape_mask_imgs": torch.stack([example["shape_mask_img_torch"] for example in examples]),
        "ip_adapter_imgs": torch.stack([example["ip_adapter_img_torch"] for example in examples]),
        "controlnet_imgs": torch.stack([example["controlnet_img_torch"] for example in examples]),
    }
