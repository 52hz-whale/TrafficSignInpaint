"""Step 5 -- merge shards, shuffle, and precompute prompt embeddings.

Step 5 -- 合并分片、打散，并预计算提示词嵌入。

The prompt vocabulary is closed (22 speed-limit variants + 19 warning classes), so
every CLIP text embedding is computed once here and cached in a pickle. Training then
never runs the text encoder, which removes it from the training-time memory budget.

提示词表是封闭的（22 个限速变体 + 19 个警告类别），因此所有 CLIP 文本嵌入在此一次
性算好并缓存为 pickle；训练时不再运行文本编码器，从而将其从显存预算中移除。
"""

import os
# Point HF_HOME at your model cache; use HF_ENDPOINT=https://hf-mirror.com if needed.
os.environ.setdefault('HF_HOME', os.path.expanduser('~/.cache/huggingface'))

import random, json
from tqdm import tqdm
import sys, os
import glob, fileinput
import torch, pickle
from transformers import CLIPTextModel, CLIPTokenizer


from tools import TYPES_LIMIT_VALUES, TYPES_WARNING


if __name__ == '__main__':
    data_dir = sys.argv[1]

    input_dir = os.path.join(data_dir, 'step4_color')
    assert os.path.exists(input_dir), input_dir

    output_dir = os.path.join(data_dir, 'step5_final')
    os.makedirs(output_dir, exist_ok=True)

    files = glob.glob(f'{input_dir}/*.jsonl')
    files.sort()
    all_json_datas = []
    for line in tqdm(fileinput.input(files)):
        all_json_datas.append(line)
    random.shuffle(all_json_datas)

    with open(os.path.join(output_dir, 'dataset.jsonl'), 'w') as fw:
        for line in tqdm(all_json_datas):
            data = json.loads(line)  # finally check jsonl
            fw.write(line.strip() + '\n')

    # 预处理prompt embedding
    all_prompts = []
    for k,v in TYPES_LIMIT_VALUES.items():
        for num in v:
            all_prompts.append(json.dumps({
                "type": str(k),
                "info": str(num),
            }, ensure_ascii=False))
    for k,v in TYPES_WARNING.items():
        all_prompts.append(json.dumps({
            "type": str(v),
            "info": '',
        }, ensure_ascii=False))
    
    print(f"all_prompts: {len(all_prompts)}")
    print(all_prompts)

    print('load model...')
    MODEL_BASE = 'stable-diffusion-v1-5/stable-diffusion-inpainting'
    text_encoder = CLIPTextModel.from_pretrained(MODEL_BASE, subfolder="text_encoder",).to("cuda")
    tokenizer = CLIPTokenizer.from_pretrained(MODEL_BASE, subfolder="tokenizer")

    TEXT_2_EMBEDDING_MAP = {}
    for prompt in tqdm(all_prompts):
        text_input_id = tokenizer(
            prompt,
            max_length=tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids
        with torch.no_grad():
            text_embedding = text_encoder(text_input_id.to("cuda"), return_dict=False)[0]
            TEXT_2_EMBEDDING_MAP[prompt] = text_embedding.detach().cpu()

    pickle.dump(TEXT_2_EMBEDDING_MAP, open(os.path.join(output_dir, 'text_2_embedding.pkl'), "wb"))
