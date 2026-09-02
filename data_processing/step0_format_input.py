"""Step 0 -- TT100K annotations -> one flat .jsonl record per sign instance.

Step 0 -- 将 TT100K 标注展开为「每个标志实例一行」的 .jsonl。

Only the 41 classes covered by the SVG template library survive: 22 speed-limit
variants (pl/pr/il + a legal value) and 19 warning classes. Anything else, including
speed values that are not legal under the national standard, is dropped here.

仅保留 SVG 模板库覆盖的 41 个类别：22 个限速变体（pl/pr/il + 合法数值）与 19 个警告
类别；其余类别（含国标中不存在的限速值）在此丢弃。

Usage / 用法:
    python step0_format_input.py <annotations_all.json> <output_dir>
Output / 输出:
    <output_dir>/step0_input/input.jsonl   {caption, img_path, bbox}
"""

import json, sys
import os
from tqdm import tqdm
import random


from tools import TYPES_WARNING, TYPES_LIMIT_PREFIX, TYPES_LIMIT_VALUES


def map_category_to_json_str(category):
    rtn_json = {
        'type': None,
        'info': ''
    }
    if category in TYPES_WARNING:
        rtn_json['type'] = TYPES_WARNING[category]
        return json.dumps(rtn_json, ensure_ascii=False)
    elif category[:2] in TYPES_LIMIT_PREFIX:
        try:
            rtn_json['type'] = TYPES_LIMIT_PREFIX[category[:2]]
            value = int(category[2:])
            if value not in TYPES_LIMIT_VALUES[rtn_json['type']]:
                return None
            rtn_json['info'] = str(value)
            return json.dumps(rtn_json, ensure_ascii=False)
        except:
            return None
    else:
        return None


if __name__ == '__main__':
    print(__file__)

    input_file = sys.argv[1]
    output_dir = sys.argv[2]
    output_dir = os.path.join(output_dir, 'step0_input')
    os.makedirs(output_dir, exist_ok=True)
    
    datas = json.load(open(input_file))
    datas = datas['imgs']

    all_save_jsons = []
    for k,v in tqdm(datas.items()):
        img_path = os.path.join(os.path.dirname(input_file), v['path'])
        for object in v['objects']:
            json_str = map_category_to_json_str(object['category'])
            if json_str is None:
                continue
            save_json = {
                'caption': json_str,
                'img_path': img_path,
                'bbox': object['bbox']
            }
            all_save_jsons.append(json.dumps(save_json, ensure_ascii=False))

    random.shuffle(all_save_jsons)
    with open(f'{output_dir}/input.jsonl', 'w') as f:
        for line in all_save_jsons:
            f.write(line + '\n')
