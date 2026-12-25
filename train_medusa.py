#!/usr/bin/env python3
"""
train_medusa_qwen3_8b_v3.py
Medusa-1 官方 Legacy 对齐训练脚本（修复版）

✅ ResBlock + 复用 lm_head
✅ 官方 offset = i + 2
✅ Assistant-only labels
✅ 梯度累积尾部正确缩放
✅ Scheduler 步数修正
✅ 随机划分验证集
✅ Best Checkpoint 只保存 MedusaHeads
"""

import os
import json
import math
import random
import argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.amp import autocast

# ============================ 参数 ============================
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--local_model_path", type=str, default=None)

    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--val_ratio", type=float, default=0.02)
    parser.add_argument("--max_samples", type=int, default=None)

    parser.add_argument("--num_heads", type=int, default=5)
    parser.add_argument("--resblock_layers", type=int, default=1)

    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--grad_accum_steps", type=int, default=4)

    parser.add_argument("--save_dir", type=str, default="./medusa_output")
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--val_interval", type=int, default=500)
    parser.add_argument("--patience", type=int, default=1)

    return parser.parse_args()

# ============================ ResBlock（官方 Legacy） ============================
class ResBlock(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.zeros_(self.linear.weight)
        self.act = nn.SiLU()

    def forward(self, x):
        return x + self.act(self.linear(x))

class MedusaHeads(nn.Module):
    def __init__(self, hidden_size, num_heads, num_layers=1):
        super().__init__()
        self.num_heads = num_heads
        self.heads = nn.ModuleList([
            nn.Sequential(*[ResBlock(hidden_size) for _ in range(num_layers)])
            for _ in range(num_heads)
        ])

    def forward(self, hidden_states, lm_head):
        outputs = []
        for head in self.heads:
            medusa_hidden = head(hidden_states)
            outputs.append(lm_head(medusa_hidden))
        return outputs

# ============================ Dataset（Assistant-only labels） ============================
ROLE_MAP = {
    "human": "user", "gpt": "assistant", "system": "system",
    "user": "user", "assistant": "assistant",
}

class ShareGPTDataset(Dataset):
    def __init__(self, samples, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []

        for item in samples:
            messages = self._convert(item)
            if messages:
                self.samples.append(messages)

    @staticmethod
    def _convert(item):
        if not isinstance(item, dict):
            return None
        convs = item.get("conversations", item.get("messages", []))
        messages = []
        for turn in convs:
            role = ROLE_MAP.get(turn.get("from", turn.get("role", "")).lower())
            content = turn.get("value", turn.get("content", "")).strip()
            if role and content:
                messages.append({"role": role, "content": content})
        return messages if messages else None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        messages = self.samples[idx]

        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)

        # ✅ Assistant-only labels
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        # 简单但有效的 assistant mask（基于 role 区间）
        assistant_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        in_assistant = False
        for i, token in enumerate(input_ids):
            if token == self.tokenizer.convert_tokens_to_ids("<|im_start|>"):
                # 下一 token 是 role
                if i + 1 < len(input_ids):
                    role_token = input_ids[i + 1].item()
                    role_str = self.tokenizer.decode([role_token])
                    in_assistant = (role_str == "assistant")
            if in_assistant:
                assistant_mask[i] = True
            if token == self.tokenizer.convert_tokens_to_ids("<|im_end|>"):
                in_assistant = False

        labels[~assistant_mask] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

# ============================ 数据加载 ============================
def load_and_split_data(data_path, tokenizer, max_length, val_ratio, max_samples):
    if data_path.endswith(".jsonl"):
        with open(data_path, "r", encoding="utf-8") as f:
            samples = [json.loads(line) for line in f if line.strip()]
    else:
        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        samples = data if isinstance(data, list) else data.get("data", [])

    # ✅ 随机打乱
    random.seed(42)
    random.shuffle(samples)

    if max_samples:
        samples = samples[:max_samples]

    n_val = max(1, int(len(samples) * val_ratio))
    train_samples = samples[n_val:]
    val_samples = samples[:n_val]

    return (
        ShareGPTDataset(train_samples, tokenizer, max_length),
        ShareGPTDataset(val_samples, tokenizer, max_length),
    )

# ============================ Loss（官方 offset） ============================
def compute_medusa_loss(hidden_states, labels, medusa_heads, lm_head):
    logits_list = medusa_heads(hidden_states, lm_head)
    loss_fct = nn.CrossEntropyLoss(ignore_index=-100)

    total_loss = 0.0
    head_losses = {}

    for i, logits in enumerate(logits_list):
        offset = i + 2
        shift_logits = logits[:, :-offset, :].contiguous()
        shift_labels = labels[:, offset:].contiguous()

        min_len = min(shift_logits.size(1), shift_labels.size(1))
        shift_logits = shift_logits[:, :min_len, :]
        shift_labels = shift_labels[:, :min_len]

        loss_i = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
        )
        total_loss += loss_i
        head_losses[f"head_{i}"] = loss_i.detach().item()

    return total_loss, head_losses

# ============================ LR Scheduler ============================
def get_lr_scheduler(optimizer, warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

# ============================ 验证 ============================
@torch.no_grad()
def validate(base_model, medusa_heads, dataloader, device):
    medusa_heads.eval()
    total_loss = 0.0
    total_tokens = 0
    loss_fct = nn.CrossEntropyLoss(ignore_index=-100)

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=True,
        )
        hidden_states = outputs.hidden_states[-1]
        logits_list = medusa_heads(hidden_states, base_model.lm_head)

        for i, logits in enumerate(logits_list):
            offset = i + 2
            sl = logits[:, :-offset, :]
            lb = labels[:, offset:]
            ml = min(sl.size(1), lb.size(1))
            sl, lb = sl[:, :ml, :], lb[:, :ml]
            valid = (lb != -100).sum().item()
            if valid > 0:
                total_loss += loss_fct(sl.reshape(-1, sl.size(-1)), lb.reshape(-1)).item()
                total_tokens += valid

    medusa_heads.train()
    return total_loss / max(total_tokens, 1)

# ============================ 主函数 ============================
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_path = args.local_model_path or args.model_name
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds, val_ds = load_and_split_data(
        args.data_path, tokenizer, args.max_length, args.val_ratio, args.max_samples
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    base_model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="auto", use_cache=False
    )
    for p in base_model.parameters():
        p.requires_grad = False
    base_model.eval()

    medusa_heads = MedusaHeads(
        base_model.config.hidden_size,
        args.num_heads,
        args.resblock_layers
    ).to(device, dtype=torch.bfloat16)

    optimizer = torch.optim.AdamW(
        medusa_heads.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    num_update_steps = math.ceil(len(train_loader) / args.grad_accum_steps) * args.epochs
    warmup_steps = int(num_update_steps * args.warmup_ratio)
    scheduler = get_lr_scheduler(optimizer, warmup_steps, num_update_steps)

    best_val_loss = float("inf")
    patience = 0
    os.makedirs(args.save_dir, exist_ok=True)

    global_step = 0

    for epoch in range(args.epochs):
        optimizer.zero_grad()
        accum_loss = 0.0

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.no_grad():
                outputs = base_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    output_hidden_states=True,
                )
                hidden_states = outputs.hidden_states[-1]

            loss, head_losses = compute_medusa_loss(
                hidden_states, labels, medusa_heads, base_model.lm_head
            )

            # ✅ 动态梯度累积缩放
            actual_accum = min(
                args.grad_accum_steps,
                len(train_loader) - step // args.grad_accum_steps * args.grad_accum_steps
            )
            (loss / actual_accum).backward()
            accum_loss += loss.item()

            if (step + 1) % args.grad_accum_steps == 0 or (step + 1) == len(train_loader):
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                avg_loss = accum_loss / args.grad_accum_steps
                print(f"Epoch {epoch+1} Step {global_step+1} Loss={avg_loss:.4f}")
                accum_loss = 0.0
                global_step += 1

        # ========== 验证 + 早停 ==========
        val_loss = validate(base_model, medusa_heads, val_loader, device)
        print(f"Epoch {epoch+1} Val Loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience = 0
            torch.save(
                medusa_heads.state_dict(),
                os.path.join(args.save_dir, "medusa_heads_best.pt")
            )
        else:
            patience += 1
            if patience >= args.patience:
                print("Early stopping")
                break

    print(f"Done. Best val loss: {best_val_loss:.4f}")

if __name__ == "__main__":
    main()















#!/bin/bash
# ============================================================
# run_train.sh
# Medusa-1 训练脚本（实验三）
#   - h=3 / h=5
#   - ShareGPT 数据集
#   - 早停 patience=1
#   - 只保存 best checkpoint
#   - train_max_length=1024
# ============================================================

set -e  # 出错即停

# ============ 基础路径（按需修改） ============
MODEL_PATH="/dataset_ns/XA/iVoT/xa00430/model/basemodel/Qwen3-8B"
DATA_PATH="/home/xa00430/modeltest/data/sharegpt.jsonl"   # ← 改成你的 ShareGPT 路径
TRAIN_SCRIPT="./train_medusa_qwen3_8b_v2.py"

# ============ 公共参数 ============
COMMON_ARGS="\
    --local_model_path ${MODEL_PATH} \
    --data_path ${DATA_PATH} \
    --head_type linear \
    --max_length 1024 \
    --batch_size 1 \
    --epochs 3 \
    --lr 3e-4 \
    --grad_accum_steps 4 \
    --warmup_ratio 0.05 \
    --val_ratio 0.02 \
    --val_interval 200 \
    --patience 1
"

# ============ 训练 h=3 ============
echo "=========================================="
echo "  Training Medusa-1 h=3"
echo "=========================================="
python ${TRAIN_SCRIPT} \
    ${COMMON_ARGS} \
    --num_heads 3 \
    --save_dir ./medusa_qwen3_8b_h3

# ============ 训练 h=5 ============
echo "=========================================="
echo "  Training Medusa-1 h=5"
echo "=========================================="
python ${TRAIN_SCRIPT} \
    ${COMMON_ARGS} \
    --num_heads 5 \
    --save_dir ./medusa_qwen3_8b_h5

echo "=========================================="
echo "  All training done!"
echo "  Best weights:"
echo "    h=3 → ./medusa_qwen3_8b_h3/medusa_heads_best.pt"
echo "    h=5 → ./medusa_qwen3_8b_h5/medusa_heads_best.pt"
echo "=========================================="
