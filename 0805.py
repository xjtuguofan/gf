import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer

# 1. 准备数据和 tokenizer
dataset = load_dataset("allenai/common_gen", split="train[:100]")  # 先取100条演示
tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")

def add_eos_to_examples(example):
    string = ",".join(example['concepts'])  # "ski,mountain,skier"
    example['input_text'] = f"{string} ."
    example['target_text'] = f"{example['target']} "
    return example

dataset = dataset.map(add_eos_to_examples, remove_columns=dataset.column_names)

# 2. 自定义 collate_fn（动态 padding）
def collate_fn(batch):
    input_texts = [x["input_text"] for x in batch]
    target_texts = [x["target_text"] for x in batch]

    input_encodings = tokenizer(
        input_texts,
        padding=True,           # 动态padding到本batch最大长度
        truncation=True,
        return_tensors="pt"
    )
    target_encodings = tokenizer(
        target_texts,
        padding=True,
        truncation=True,
        return_tensors="pt"
    )

    # 处理 labels，把 pad 部分设为 -100，避免计算loss
    labels = target_encodings["input_ids"].clone()
    labels[labels == tokenizer.pad_token_id] = -100

    return {
        "input_ids": input_encodings["input_ids"],
        "attention_mask": input_encodings["attention_mask"],
        "labels": labels
    }

# 3. DataLoader
loader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)

for batch in loader:
    print("input_ids shape:", batch["input_ids"].shape)
    print("attention_mask shape:", batch["attention_mask"].shape)
    print("labels shape:", batch["labels"].shape)
    print("一个batch示例 input_ids:", batch["input_ids"][0])
    print("一个batch示例 labels   :", batch["labels"][0])
    break
