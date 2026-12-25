#!/usr/bin/env python3
"""
train_medusa_qwen3_8b_v8.py
Medusa-1 官方 Legacy 对齐（V8）

基于 V7，应用 5 处修改：
  1. Dataset 增加 Padding（支持 batch_size > 1）
  2. Assistant Mask 结束标记扩展（im_end / fim_suffix / ghissue）
  3. 梯度累积按整个累积组 Token 总数归一化
  4. 训练 Top-1 Accuracy
  5. 数据加载 JSON 格式校验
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


# ============================ 参数 ============================
def parse_args():
    parser = argparse.ArgumentParser(description="Medusa-1 Training on Qwen3-8B (V8)")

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
    parser.add_argument("--patience", type=int, default=1)

    return parser.parse_args()


# ============================ ResBlock（官方 Legacy — 不修改） ============================
class ResBlock(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size, bias=True)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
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
        return [lm_head(head(hidden_states)) for head in self.heads]


# ============================ Dataset ============================
ROLE_MAP = {
    "human": "user", "gpt": "assistant", "system": "system",
    "user": "user", "assistant": "assistant",
}


class ShareGPTDataset(Dataset):
    def __init__(self, samples, tokenizer, max_length, num_heads=5):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.num_heads = num_heads
        self.samples = []

        self.im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
        self.im_sep_id = tokenizer.convert_tokens_to_ids("<|im_sep|>")
        self.im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

        # ★ 修改 2：扩展结束标记
        self.fim_suffix_id = tokenizer.convert_tokens_to_ids("<|fim_suffix|>")
        self.ghissue_id = tokenizer.convert_tokens_to_ids("<|ghissue|>")

        self.end_token_ids = {
            self.im_end_id,
            self.fim_suffix_id,
            self.ghissue_id,
        }

        if self.im_start_id == tokenizer.unk_token_id:
            raise RuntimeError("无法识别 <|im_start|>")
        if self.im_sep_id == tokenizer.unk_token_id:
            raise RuntimeError("无法识别 <|im_sep|>")

        for item in samples:
            messages = self._convert(item)
            if messages:
                self.samples.append(messages)

        if not self.samples:
            raise ValueError("Dataset 没有有效对话")

    @staticmethod
    def _convert(item):
        if not isinstance(item, dict):
            return None
        convs = item.get("conversations", item.get("messages", []))
        if not isinstance(convs, list):
            return None
        messages = []
        for turn in convs:
            if not isinstance(turn, dict):
                continue
            raw_role = turn.get("from", turn.get("role", ""))
            content = turn.get("value", turn.get("content", ""))
            if not isinstance(raw_role, str) or not isinstance(content, str) or not content.strip():
                continue
            role = ROLE_MAP.get(raw_role.strip().lower())
            if role:
                messages.append({"role": role, "content": content.strip()})
        return messages if messages else None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        messages = self.samples[idx]

        input_ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False
        )

        # ★ 修改 1：Padding
        input_ids = input_ids[:self.max_length]
        valid_length = len(input_ids)

        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            raise RuntimeError("Tokenizer 没有 pad_token_id")

        padding_length = self.max_length - valid_length
        input_ids = input_ids + [pad_id] * padding_length
        attention_mask = [1] * valid_length + [0] * padding_length

        input_ids = torch.tensor(input_ids, dtype=torch.long)
        attention_mask = torch.tensor(attention_mask, dtype=torch.long)

        # ---- 手动构建 Assistant Mask ----
        assistant_mask = torch.zeros(valid_length, dtype=torch.bool)
        in_assistant = False
        i = 0
        while i < valid_length:
            tid = input_ids[i].item()

            if tid == self.im_start_id:
                in_assistant = False
                j = i + 1
                while j < valid_length and input_ids[j].item() != self.im_sep_id:
                    j += 1
                if j >= valid_length:
                    break

                header_text = self.tokenizer.decode(
                    input_ids[i + 1:j].tolist(),
                    skip_special_tokens=False
                ).strip()

                header_parts = header_text.split(maxsplit=1)

                if header_parts and header_parts[0] == "assistant":
                    in_assistant = True

                i = j + 1
                continue

            # ★ 修改 2：扩展结束标记
            if tid in self.end_token_ids:
                in_assistant = False
                i += 1
                continue

            if in_assistant:
                assistant_mask[i] = True
            i += 1

        # ★ 修改 1：Padding 部分不纳入 mask
        assistant_mask = torch.cat([
            assistant_mask,
            torch.zeros(padding_length, dtype=torch.bool)
        ])

        labels = input_ids.clone()
        labels[~assistant_mask] = -100

        # 检查 offset 后是否有有效标签
        max_offset = self.num_heads + 1
        has_valid = False
        for i in range(self.num_heads):
            offset = i + 2
            if offset >= labels.size(0):
                continue
            if (labels[offset:] != -100).any():
                has_valid = True
                break

        if not has_valid:
            labels[:] = -100

        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


# ============================ 数据加载（修改 5：JSON 校验） ============================
def load_and_split_data(data_path, tokenizer, max_length, val_ratio, max_samples, num_heads):
    if data_path.endswith(".jsonl"):
        with open(data_path, "r", encoding="utf-8") as f:
            # ★ 修改 5：JSONL 逐行校验
            samples = []
            for line_no, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(
                        f"JSONL 第 {line_no} 行格式错误: {e}"
                    )
                if not isinstance(item, dict):
                    raise ValueError(
                        f"JSONL 第 {line_no} 行不是字典结构"
                    )
                samples.append(item)

    elif data_path.endswith(".json"):
        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            samples = data
        elif isinstance(data, dict):
            samples = data.get("data", data.get("conversations", data.get("messages", [])))
        else:
            raise ValueError("Unknown JSON structure")
    else:
        raise ValueError("Unsupported format")

    # ★ 修改 5：空数据检查
    if not samples:
        raise ValueError("数据文件为空")

    random.seed(42)
    random.shuffle(samples)

    valid = []
    for item in samples:
        if ShareGPTDataset._convert(item):
            valid.append(item)

    if max_samples:
        valid = valid[:max_samples]

    if len(valid) < 2:
        raise ValueError(
            f"有效数据不足 2 条，当前只有 {len(valid)} 条"
        )

    if not 0 < val_ratio < 1:
        raise ValueError(
            "val_ratio 必须在 0 和 1 之间"
        )

    n_val = max(1, int(len(valid) * val_ratio))
    n_val = min(n_val, len(valid) - 1)

    train_ds = ShareGPTDataset(valid[n_val:], tokenizer, max_length, num_heads)
    val_ds = ShareGPTDataset(valid[:n_val], tokenizer, max_length, num_heads)

    return train_ds, val_ds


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
    head_loss_sum = [0.0] * medusa_heads.num_heads
    head_token_sum = [0] * medusa_heads.num_heads
    head_correct = [0] * medusa_heads.num_heads

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        if (labels != -100).sum().item() == 0:
            continue

        outputs = base_model(
            input_ids=input_ids, attention_mask=attention_mask,
            use_cache=False, output_hidden_states=True,
        )
        logits_list = medusa_heads(outputs.hidden_states[-1], base_model.lm_head)

        for i, logits in enumerate(logits_list):
            offset = i + 2
            sl = logits[:, :-offset, :].contiguous()
            lb = labels[:, offset:].contiguous()
            min_len = min(sl.size(1), lb.size(1))
            sl, lb = sl[:, :min_len], lb[:, :min_len]

            valid = lb != -100
            count = valid.sum().item()
            if count == 0:
                continue

            loss_sum = nn.functional.cross_entropy(
                sl.reshape(-1, sl.size(-1)), lb.reshape(-1),
                ignore_index=-100, reduction="sum"
            ).item()

            pred = sl.argmax(dim=-1)
            correct = ((pred == lb) & valid).sum().item()

            head_loss_sum[i] += loss_sum
            head_token_sum[i] += count
            head_correct[i] += correct

    medusa_heads.train()

    head_losses = []
    head_accs = []

    for i in range(len(head_loss_sum)):
        if head_token_sum[i] == 0:
            head_losses.append(float("nan"))
            head_accs.append(float("nan"))
        else:
            head_losses.append(head_loss_sum[i] / head_token_sum[i])
            head_accs.append(head_correct[i] / head_token_sum[i])

    if any(not math.isfinite(x) for x in head_losses):
        raise RuntimeError(
            "验证集存在没有有效监督 Token 的 Head，请检查数据。"
        )

    return sum(head_losses), head_losses, head_accs


# ============================ 主函数 ============================
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model_path = args.local_model_path or args.model_name
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ---- Dataset ----
    train_ds, val_ds = load_and_split_data(
        args.data_path, tokenizer, args.max_length, args.val_ratio, args.max_samples, args.num_heads
    )
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError("Empty dataset")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    # ---- Base Model ----
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="auto", use_cache=False,
    )
    for p in base_model.parameters():
        p.requires_grad = False
    base_model.eval()

    # ---- Medusa Heads ----
    medusa_heads = MedusaHeads(base_model.config.hidden_size, args.num_heads, args.resblock_layers)
    medusa_heads = medusa_heads.to(device, dtype=torch.bfloat16)

    optimizer = torch.optim.AdamW(medusa_heads.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    num_update_steps = math.ceil(len(train_loader) / args.grad_accum_steps) * args.epochs
    scheduler = get_lr_scheduler(optimizer, int(num_update_steps * args.warmup_ratio), num_update_steps)

    best_val_loss = float("inf")
    patience = 0
    os.makedirs(args.save_dir, exist_ok=True)

    # ---- Training ----
    global_step = 0

    for epoch in range(args.epochs):
        medusa_heads.train()

        # ★ 修改 4：训练准确率统计
        train_correct = [0] * args.num_heads
        train_tokens = [0] * args.num_heads

        # ★ 修改 3：梯度累积按整个累积组 Token 总数归一化
        group_loss_sums = [None] * args.num_heads
        group_token_counts = [0] * args.num_heads

        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            if (labels != -100).sum().item() == 0:
                continue

            with torch.no_grad():
                hidden = base_model(
                    input_ids=input_ids, attention_mask=attention_mask,
                    use_cache=False, output_hidden_states=True,
                ).hidden_states[-1]

            logits_list = medusa_heads(hidden, base_model.lm_head)

            for i, logits in enumerate(logits_list):
                offset = i + 2

                sl = logits[:, :-offset, :].contiguous()
                lb = labels[:, offset:].contiguous()

                min_len = min(sl.size(1), lb.size(1))
                sl = sl[:, :min_len]
                lb = lb[:, :min_len]

                valid = lb != -100
                count = valid.sum().item()

                if count == 0:
                    continue

                loss_sum = nn.functional.cross_entropy(
                    sl.reshape(-1, sl.size(-1)),
                    lb.reshape(-1),
                    ignore_index=-100,
                    reduction="sum"
                )

                # ★ 修改 4：Top-1 Accuracy
                pred = sl.argmax(dim=-1)
                correct = ((pred == lb) & valid).sum().item()
                train_correct[i] += correct
                train_tokens[i] += count

                # 累积到组
                if group_loss_sums[i] is None:
                    group_loss_sums[i] = loss_sum
                else:
                    group_loss_sums[i] = group_loss_sums[i] + loss_sum

                group_token_counts[i] += count

            is_update = (
                (step + 1) % args.grad_accum_steps == 0
                or (step + 1) == len(train_loader)
            )

            if not is_update:
                continue

            # 按整个累积组有效 Token 数归一化
            total_loss = None
            for i in range(args.num_heads):
                if group_token_counts[i] == 0:
                    continue
                head_loss = group_loss_sums[i] / group_token_counts[i]
                if total_loss is None:
                    total_loss = head_loss
                else:
                    total_loss = total_loss + head_loss

            if total_loss is not None:
                total_loss.backward()
                optimizer.step()
                scheduler.step()

            optimizer.zero_grad()

            # 日志
            if total_loss is not None:
                avg_head_losses = []
                for i in range(args.num_heads):
                    if group_token_counts[i] == 0:
                        avg_head_losses.append(0.0)
                    else:
                        avg_head_losses.append(group_loss_sums[i].detach().item() / group_token_counts[i])

                avg_total = sum(avg_head_losses)
                print(f"Epoch {epoch+1} Step {global_step+1} Loss={avg_total:.4f}")
                for i in range(args.num_heads):
                    print(f"  Head {i} Loss={avg_head_losses[i]:.4f} Tokens={group_token_counts[i]}")

            group_loss_sums = [None] * args.num_heads
            group_token_counts = [0] * args.num_heads
            global_step += 1

        # ★ 修改 4：Epoch 结束输出训练准确率
        print("\nTraining Accuracy:")
        for i in range(args.num_heads):
            acc = train_correct[i] / max(train_tokens[i], 1)
            print(f"Head {i} | Train Top-1 Accuracy={acc:.4f}")

        # ---- Validation ----
        val_total, val_head_losses, val_head_accs = validate(base_model, medusa_heads, val_loader, device)
        print(f"\nEpoch {epoch+1} | Val Loss={val_total:.4f}")
        for i in range(args.num_heads):
            print(f"  Head {i} | Val Loss={val_head_losses[i]:.4f} | Val Acc={val_head_accs[i]:.4f}")

        if val_total < best_val_loss:
            best_val_loss = val_total
            patience = 0
            torch.save(medusa_heads.state_dict(), os.path.join(args.save_dir, "medusa_heads_best.pt"))
            print(f"  ✅ Saved best model")
        else:
            patience += 1
            if patience >= args.patience:
                print(f"  🛑 Early stopping")
                break

    # ---- 保存配置 ----
    config = {
        "base_model": model_path,
        "num_heads": args.num_heads,
        "resblock_layers": args.resblock_layers,
        "hidden_size": base_model.config.hidden_size,
        "method": "medusa-1-legacy",
        "offset": "i+2",
        "assistant_mask": "manual-qwen3-v8",
        "best_val_loss": best_val_loss,
    }
    with open(os.path.join(args.save_dir, "medusa_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print(f"\nDone. Best val loss: {best_val_loss:.4f}")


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
