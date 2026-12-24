#!/usr/bin/env python3
"""
train_medusa_qwen3_8b_v2.py
Medusa-1 训练脚本（修复版 + 早停 + Best Checkpoint）：
  - Padding 位置正确屏蔽
  - 使用 Qwen3 Chat Template
  - 梯度累积尾部处理
  - use_cache=False
  - LR Scheduler + Warmup
  - Per-head loss 监控
  - 可选验证集
  - 【新增】Early Stopping (--patience)
  - 【新增】只保存 val loss 最低的权重 (medusa_heads_best.pt)
"""

import os
import json
import math
import argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.amp import autocast

# ============================ 参数 ============================
def parse_args():
    parser = argparse.ArgumentParser(description="Medusa-1 Training on Qwen3-8B (Fixed)")
    # 模型
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--local_model_path", type=str, default=None)
    # 数据
    parser.add_argument("--data_path", type=str, required=True, help="ShareGPT .json/.jsonl")
    parser.add_argument("--val_ratio", type=float, default=0.02, help="验证集比例")
    parser.add_argument("--max_samples", type=int, default=None, help="调试用：只加载前N条样本")
    # Medusa 结构
    parser.add_argument("--num_heads", type=int, default=5)
    parser.add_argument("--head_type", type=str, default="linear", choices=["linear", "mlp"],
                        help="linear=纯Linear(Medusa-1), mlp=2层(Medusa-2风格)")
    parser.add_argument("--head_hidden_scale", type=float, default=0.25, help="MLP head 的中间层缩放")
    # 训练超参
    parser.add_argument("--max_length", type=int, default=1024, help="训练时上下文窗口（train_max_length）")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--save_dir", type=str, default="./medusa_output")
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--val_interval", type=int, default=500, help="每N步验证一次（仅日志）")
    # 【新增】早停
    parser.add_argument("--patience", type=int, default=1, help="连续 N 个 epoch val loss 不降则停止")
    return parser.parse_args()

# ============================ 数据集 ============================
ROLE_MAP = {
    "human": "user", "gpt": "assistant", "system": "system",
    "user": "user", "assistant": "assistant",
}

class ShareGPTDataset(Dataset):
    def __init__(self, samples, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length

        self.samples = []
        skipped = 0

        for idx, item in enumerate(samples):
            messages = self._convert_to_messages(item)

            if not messages:
                skipped += 1
                continue

            # 保存已经转换好的 messages，避免 __getitem__ 再次转换
            self.samples.append(messages)

        print(
            f"Dataset size: {len(self.samples)}"
            f" | Skipped invalid/empty samples: {skipped}"
        )

    @staticmethod
    def _convert_to_messages(item):
        """
        将 ShareGPT 格式或标准 messages 格式转换为
        tokenizer.apply_chat_template() 所需的格式。
        """

        if not isinstance(item, dict):
            return []

        if "conversations" in item:
            convs = item["conversations"]
        elif "messages" in item:
            convs = item["messages"]
        else:
            return []

        if not isinstance(convs, list):
            return []

        messages = []

        for turn in convs:
            if not isinstance(turn, dict):
                continue

            raw_role = turn.get("from", turn.get("role", ""))
            value = turn.get("value", turn.get("content", ""))

            if not isinstance(raw_role, str):
                continue

            if not isinstance(value, str) or not value.strip():
                continue

            raw_role = raw_role.strip().lower()
            role = ROLE_MAP.get(raw_role)

            # 跳过未知角色
            if role is None:
                continue

            messages.append({
                "role": role,
                "content": value.strip(),
            })

        return messages

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        messages = self.samples[idx]

        # 防御性检查
        if not messages:
            raise RuntimeError(
                f"Empty conversation after filtering, dataset index={idx}"
            )

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }

def load_and_split_data(
    data_path,
    tokenizer,
    max_length,
    val_ratio,
    max_samples=None,
):
    print(f"Loading data from {data_path}...")

    if data_path.endswith(".jsonl"):
        with open(data_path, "r", encoding="utf-8") as f:
            samples = [
                json.loads(line)
                for line in f
                if line.strip()
            ]

    elif data_path.endswith(".json"):
        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            samples = data

        elif isinstance(data, dict):
            samples = data.get(
                "data",
                data.get("conversations", data.get("messages", []))
            )

        else:
            raise ValueError("Unknown JSON structure")

    else:
        raise ValueError("Unsupported format")

    print(f"Original samples: {len(samples)}")

    # --------------------------------------------------
    # 过滤空样本和无效样本
    # --------------------------------------------------
    valid_samples = []
    skipped_count = 0

    for idx, item in enumerate(samples):
        messages = ShareGPTDataset._convert_to_messages(item)

        if not messages:
            skipped_count += 1
            print(f"Skipping empty/invalid sample at original index {idx}")
            continue

        valid_samples.append(item)

    samples = valid_samples

    print(f"Skipped samples: {skipped_count}")
    print(f"Valid samples: {len(samples)}")

    # --------------------------------------------------
    # 过滤之后再截断 max_samples
    # --------------------------------------------------
    if max_samples is not None and max_samples > 0:
        samples = samples[:max_samples]
        print(f"Truncated to {len(samples)} samples for quick testing")

    if len(samples) < 2:
        raise ValueError(
            f"Not enough valid samples: {len(samples)}. "
            "At least 2 samples are required for train/validation split."
        )

    print(f"Total samples used: {len(samples)}")

    # --------------------------------------------------
    # 划分训练集和验证集
    # --------------------------------------------------
    n_val = max(1, int(len(samples) * val_ratio))
    n_val = min(n_val, len(samples) - 1)

    train_samples = samples[:-n_val]
    val_samples = samples[-n_val:]

    print(f"Train samples before Dataset: {len(train_samples)}")
    print(f"Validation samples before Dataset: {len(val_samples)}")

    train_ds = ShareGPTDataset(
        train_samples,
        tokenizer,
        max_length,
    )

    val_ds = ShareGPTDataset(
        val_samples,
        tokenizer,
        max_length,
    )

    if len(train_ds) == 0:
        raise ValueError("Training dataset is empty after filtering.")

    if len(val_ds) == 0:
        raise ValueError("Validation dataset is empty after filtering.")

    return train_ds, val_ds

# ============================ Medusa Heads ============================
class LinearHead(nn.Module):
    def __init__(self, hidden_size, vocab_size):
        super().__init__()
        self.fc = nn.Linear(hidden_size, vocab_size, bias=False)
    def forward(self, x):
        return self.fc(x)

class MLPHead(nn.Module):
    def __init__(self, hidden_size, vocab_size, intermediate_scale=0.25):
        super().__init__()
        intermediate = int(hidden_size * intermediate_scale)
        self.net = nn.Sequential(
            nn.Linear(hidden_size, intermediate, bias=False),
            nn.GELU(),
            nn.Linear(intermediate, vocab_size, bias=False),
        )
    def forward(self, x):
        return self.net(x)

class MedusaHeads(nn.Module):
    def __init__(self, hidden_size, vocab_size, num_heads, head_type="linear", head_hidden_scale=0.25):
        super().__init__()
        self.num_heads = num_heads
        self.head_type = head_type
        if head_type == "linear":
            self.heads = nn.ModuleList([LinearHead(hidden_size, vocab_size) for _ in range(num_heads)])
        else:
            self.heads = nn.ModuleList([MLPHead(hidden_size, vocab_size, head_hidden_scale) for _ in range(num_heads)])

    def forward(self, hidden_states):
        return [head(hidden_states) for head in self.heads]

# ============================ Loss ============================
def compute_medusa_loss(hidden_states, input_ids, attention_mask, medusa_heads, ignore_index=-100):
    logits_list = medusa_heads(hidden_states)
    loss_fct = nn.CrossEntropyLoss(ignore_index=ignore_index, reduction='sum')
    total_loss = 0.0
    total_tokens = 0
    head_losses = {}
    labels = input_ids.clone()
    labels[attention_mask == 0] = ignore_index

    for i, logits in enumerate(logits_list):
        if i == 0:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
        else:
            shift_logits = logits[:, :-i-1, :].contiguous()
            shift_labels = labels[:, i+1:].contiguous()
        min_len = min(shift_logits.size(1), shift_labels.size(1))
        shift_logits = shift_logits[:, :min_len, :]
        shift_labels = shift_labels[:, :min_len]
        valid_mask = (shift_labels != ignore_index)
        n_valid = valid_mask.sum().item()
        if n_valid == 0:
            head_losses[f"head_{i}"] = 0.0
            continue
        loss_i = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        total_loss += loss_i
        total_tokens += n_valid
        head_losses[f"head_{i}"] = (loss_i.item() / max(n_valid, 1))

    avg_loss = total_loss / max(total_tokens, 1)
    return avg_loss, head_losses

# ============================ LR Scheduler ============================
def get_lr_scheduler(optimizer, num_warmup_steps, num_training_steps):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

# ============================ 验证 ============================
@torch.no_grad()
def validate(base_model, medusa_heads, dataloader, device):
    medusa_heads.eval()
    total_loss = 0.0
    total_tokens = 0
    loss_fct = nn.CrossEntropyLoss(ignore_index=-100, reduction='sum')
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        
        with autocast("cuda", dtype=torch.bfloat16):
            outputs = base_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, output_hidden_states=True)
            hidden_states = outputs.hidden_states[-1]
            logits_list = medusa_heads(hidden_states)
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100
            for i, logits in enumerate(logits_list):
                if i == 0:
                    sl = logits[:, :-1, :].contiguous()
                    lb = labels[:, 1:].contiguous()
                else:
                    sl = logits[:, :-i-1, :].contiguous()
                    lb = labels[:, i+1:].contiguous()
                ml = min(sl.size(1), lb.size(1))
                sl, lb = sl[:, :ml, :], lb[:, :ml]
                valid = (lb != -100).sum().item()
                if valid > 0:
                    total_loss += loss_fct(sl.view(-1, sl.size(-1)), lb.view(-1)).item()
                    total_tokens += valid
    medusa_heads.train()
    return total_loss / max(total_tokens, 1)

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
    #train_ds, val_ds = load_and_split_data(args.data_path, tokenizer, args.max_length, args.val_ratio)
    train_ds, val_ds = load_and_split_data(args.data_path, tokenizer, args.max_length, args.val_ratio, args.max_samples)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    # ---- Base Model (Frozen) ----
    print(f"Loading base model from {model_path}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="auto", use_cache=False,
    )
    for param in base_model.parameters():
        param.requires_grad = False
    base_model.eval()

    # ---- Medusa Heads ----
    hidden_size = base_model.config.hidden_size
    vocab_size = base_model.config.vocab_size
    medusa_heads = MedusaHeads(hidden_size, vocab_size, args.num_heads, args.head_type, args.head_hidden_scale)
    medusa_heads = medusa_heads.to(device, dtype=torch.bfloat16)

    # ---- Optimizer & Scheduler ----
    optimizer = torch.optim.AdamW(medusa_heads.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    num_training_steps = len(train_loader) * args.epochs // args.grad_accum_steps
    num_warmup_steps = int(num_training_steps * args.warmup_ratio)
    scheduler = get_lr_scheduler(optimizer, num_warmup_steps, num_training_steps)

    # 【新增】早停 & Best Checkpoint 状态
    best_val_loss = float('inf')
    patience_counter = 0
    os.makedirs(args.save_dir, exist_ok=True)

    # ---- Training ----
    global_step = 0
    accum_loss = 0.0

    for epoch in range(args.epochs):
        epoch_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            with torch.no_grad():
                outputs = base_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, output_hidden_states=True)
                hidden_states = outputs.hidden_states[-1]

            
            with autocast("cuda", dtype=torch.bfloat16):
                loss, head_losses = compute_medusa_loss(hidden_states, input_ids, attention_mask, medusa_heads)

            scaled_loss = loss / args.grad_accum_steps
            scaled_loss.backward()
            accum_loss += loss.item()

            if (step + 1) % args.grad_accum_steps == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                avg_loss = accum_loss / args.grad_accum_steps
                epoch_loss += avg_loss
                lr = scheduler.get_last_lr()[0]
                head_str = " | ".join([f"{k}={v:.4f}" for k, v in head_losses.items()])
                print(f"Epoch {epoch+1} | Step {global_step+1} | Loss={avg_loss:.4f} | LR={lr:.2e} | {head_str}")
                accum_loss = 0.0
                global_step += 1

                # 步骤级验证（仅日志，不影响早停）
                if global_step % args.val_interval == 0:
                    val_loss_log = validate(base_model, medusa_heads, val_loader, device)
                    print(f"  → [Log] Val Loss: {val_loss_log:.4f}")

        # 梯度累积尾部
        if (step + 1) % args.grad_accum_steps != 0:
            remaining = (step + 1) % args.grad_accum_steps
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            print(f"  → Tail update: {remaining} steps flushed")

        # ========== 【新增】Epoch 结束：验证 + 早停 + 保存 Best ==========
        epoch_val_loss = validate(base_model, medusa_heads, val_loader, device)
        print(f"Epoch {epoch+1} | Epoch Val Loss: {epoch_val_loss:.4f} | Best Val Loss: {best_val_loss:.4f}")

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            patience_counter = 0
            best_path = os.path.join(args.save_dir, "medusa_heads_best.pt")
            torch.save(medusa_heads.state_dict(), best_path)
            print(f"  → ✅ New best! Saved best weights to {best_path}")
        else:
            patience_counter += 1
            print(f"  → ❌ No improvement. Patience {patience_counter}/{args.patience}")
            if patience_counter >= args.patience:
                print(f"  → 🛑 Early stopping triggered at epoch {epoch+1}")
                break
        # =============================================================

    # ---- 保存配置（只保存一次）----
    config = {
        "base_model": model_path,
        "num_heads": args.num_heads,
        "head_type": args.head_type,
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "max_length": args.max_length,
        "method": "medusa-1",
        "best_val_loss": best_val_loss,
    }
    with open(os.path.join(args.save_dir, "medusa_config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(f"Training complete! Best val loss: {best_val_loss:.4f}")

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
