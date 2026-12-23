#!/usr/bin/env python3
"""
train_medusa_qwen3_8b.py
Medusa-1 训练脚本：Qwen3-8B + 外挂多头，只训 heads
"""

import os
import sys
import json
import argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.cuda.amp import autocast

# ============================ 参数 ============================
def parse_args():
    parser = argparse.ArgumentParser(description="Medusa-1 Training on Qwen3-8B")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--local_model_path", type=str, default=None, help="本地模型路径（可选）")
    parser.add_argument("--data_path", type=str, required=True, help="本地 ShareGPT 数据路径 (.json 或 .jsonl)")
    parser.add_argument("--num_heads", type=int, default=5, help="Medusa head 数量")
    parser.add_argument("--max_length", type=int, default=1024, help="最大序列长度")
    parser.add_argument("--batch_size", type=int, default=1, help="batch size")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--save_dir", type=str, default="./medusa_output", help="权重保存目录")
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--log_interval", type=int, default=50)
    return parser.parse_args()

# ============================ 数据集 ============================
class ShareGPTDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []

        print(f"Loading data from {data_path}...")
        if data_path.endswith(".jsonl"):
            with open(data_path, "r", encoding="utf-8") as f:
                for line in f:
                    self.samples.append(json.loads(line))
        elif data_path.endswith(".json"):
            with open(data_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                # ShareGPT 格式可能是 list 或 dict with 'conversations'
                if isinstance(data, list):
                    self.samples = data
                elif isinstance(data, dict) and "conversations" in data:
                    self.samples = data["conversations"]
                else:
                    # 尝试直接取 conversations 字段
                    self.samples = data.get("conversations", data.get("data", []))
        else:
            raise ValueError("Unsupported file format")

        print(f"Loaded {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        # 处理不同格式的 ShareGPT 数据
        if "conversations" in item:
            convs = item["conversations"]
        elif "messages" in item:
            convs = item["messages"]
        else:
            convs = item  # 假设本身就是对话列表

        # 拼接对话
        text = ""
        for turn in convs:
            role = turn.get("from", turn.get("role", ""))
            value = turn.get("value", turn.get("content", ""))
            text += f"{role}: {value}\n"

        # Tokenize
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0)
        }

# ============================ Medusa Heads ============================
class MedusaHeads(nn.Module):
    def __init__(self, hidden_size, vocab_size, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.heads = nn.ModuleList([
            nn.Linear(hidden_size, vocab_size, bias=False)
            for _ in range(num_heads)
        ])

    def forward(self, hidden_states):
        """
        hidden_states: (batch, seq_len, hidden_size)
        return: list of logits, each (batch, seq_len, vocab_size)
        """
        return [head(hidden_states) for head in self.heads]

# ============================ Loss ============================
def compute_medusa_loss(hidden_states, input_ids, medusa_heads, ignore_index=-100):
    """
    hidden_states: (batch, seq_len, hidden_size) from base model last layer
    input_ids: (batch, seq_len)
    """
    logits_list = medusa_heads(hidden_states)
    loss_fct = nn.CrossEntropyLoss(ignore_index=ignore_index)
    total_loss = 0.0

    for i, logits in enumerate(logits_list):
        # 第 i 个 head 预测 t+i+1 位置的 token
        if i == 0:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
        else:
            shift_logits = logits[:, :-i-1, :].contiguous()
            shift_labels = input_ids[:, i+1:].contiguous()

        min_len = min(shift_logits.size(1), shift_labels.size(1))
        shift_logits = shift_logits[:, :min_len, :]
        shift_labels = shift_labels[:, :min_len]

        total_loss += loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

    return total_loss / len(logits_list)

# ============================ 主函数 ============================
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ---- Tokenizer ----
    model_path = args.local_model_path if args.local_model_path else args.model_name
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- Dataset ----
    dataset = ShareGPTDataset(args.data_path, tokenizer, args.max_length)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # ---- Base Model (Frozen) ----
    print(f"Loading base model from {model_path}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        output_hidden_states=True,
    )
    # 冻结所有参数
    for param in base_model.parameters():
        param.requires_grad = False
    base_model.eval()
    print("Base model loaded and frozen.")

    # ---- Medusa Heads ----
    hidden_size = base_model.config.hidden_size
    vocab_size = base_model.config.vocab_size
    medusa_heads = MedusaHeads(hidden_size, vocab_size, args.num_heads).to(device, dtype=torch.bfloat16)
    print(f"Medusa heads created: {args.num_heads} heads, hidden_size={hidden_size}, vocab_size={vocab_size}")

    # ---- Optimizer ----
    optimizer = torch.optim.AdamW(medusa_heads.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # ---- Training ----
    medusa_heads.train()
    global_step = 0
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(args.epochs):
        epoch_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(dataloader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            with torch.no_grad():
                outputs = base_model(input_ids=input_ids, attention_mask=attention_mask)
                # 取最后一层 hidden state
                hidden_states = outputs.hidden_states[-1]  # (batch, seq_len, hidden_size)

            # 混合精度
            with autocast(dtype=torch.bfloat16):
                loss = compute_medusa_loss(hidden_states, input_ids, medusa_heads)

            # 梯度累积
            loss = loss / args.grad_accum_steps
            loss.backward()

            if (step + 1) % args.grad_accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad()

            epoch_loss += loss.item() * args.grad_accum_steps
            global_step += 1

            if global_step % args.log_interval == 0:
                print(f"Epoch {epoch+1}/{args.epochs} | Step {global_step} | Loss: {loss.item() * args.grad_accum_steps:.4f}")

        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1} finished. Average Loss: {avg_loss:.4f}")

        # 每个 epoch 保存一次
        save_path = os.path.join(args.save_dir, f"medusa_heads_epoch{epoch+1}.pt")
        torch.save(medusa_heads.state_dict(), save_path)
        print(f"Saved to {save_path}")

    # ---- 最终保存 ----
    final_path = os.path.join(args.save_dir, "medusa_heads_final.pt")
    torch.save(medusa_heads.state_dict(), final_path)
    print(f"Final weights saved to {final_path}")

    # 保存配置
    config = {
        "base_model": model_path,
        "num_heads": args.num_heads,
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "max_length": args.max_length,
        "head_type": "linear",
        "method": "medusa-1"
    }
    config_path = os.path.join(args.save_dir, "medusa_config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"Config saved to {config_path}")

    print("Training complete!")

if __name__ == "__main__":
    main()


# # 训练 h=3
# python train_medusa_qwen3_8b.py \
#     --local_model_path /path/to/Qwen3-8B \
#     --data_path ./data/sharegpt.jsonl \
#     --num_heads 3 \
#     --max_length 1024 \
#     --batch_size 1 \
#     --epochs 3 \
#     --lr 1e-3 \
#     --grad_accum_steps 4 \
#     --save_dir ./medusa_qwen3_8b_h3

# # 训练 h=5
# python train_medusa_qwen3_8b.py \
#     --local_model_path /path/to/Qwen3-8B \
#     --data_path ./data/sharegpt.jsonl \
#     --num_heads 5 \
#     --max_length 1024 \
#     --batch_size 1 \
#     --epochs 3 \
#     --lr 1e-3 \
#     --grad_accum_steps 4 \
#     --save_dir ./medusa_qwen3_8b_h5
