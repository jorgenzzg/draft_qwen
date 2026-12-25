#!/usr/bin/env python3
"""
train_medusa_qwen3_8b_v9.py
Qwen3-8B Medusa-1 Legacy Training
- Qwen3 Assistant Mask via offset_mapping
- Exclude Thinking prefix and cross-message predictions
- Legacy offset=i+2
- Token-normalized gradient accumulation
- Top-1 Accuracy, Early Stopping, Best Checkpoint
"""
import os, json, math, random, argparse
from itertools import islice
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.tokenization_utils_base import BatchEncoding
from tokenizers import Encoding

IGNORE_INDEX = -100
ROLE_MAP = {"human": "user", "gpt": "assistant", "system": "system", "user": "user", "assistant": "assistant"}

def parse_args():
    p = argparse.ArgumentParser(description="Medusa-1 Training on Qwen3-8B (V9)")
    p.add_argument("--model_name", type=str, default="Qwen/Qwen3-8B")
    p.add_argument("--local_model_path", type=str, default=None)
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--val_ratio", type=float, default=0.02)
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--num_heads", type=int, default=5)
    p.add_argument("--resblock_layers", type=int, default=1)
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--grad_accum_steps", type=int, default=4)
    p.add_argument("--save_dir", type=str, default="./medusa_output_v9")
    p.add_argument("--patience", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()

class ResBlock(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size, bias=True)
        nn.init.zeros_(self.linear.weight); nn.init.zeros_(self.linear.bias)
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


    def forward_head(self, head_idx, hidden_states, lm_head):
        return lm_head(self.heads[head_idx](hidden_states))

    def forward(self, hidden_states, lm_head):
        return [self.forward_head(i, hidden_states, lm_head) for i in range(self.num_heads)]

def normalize_ids(value):
    if isinstance(value, BatchEncoding): value = value["input_ids"]
    if isinstance(value, Encoding): value = value.ids
    if isinstance(value, torch.Tensor): value = value.tolist()
    if isinstance(value, tuple): value = list(value)
    if isinstance(value, list):
        if not value: return []
        if isinstance(value[0], Encoding):
            if len(value) != 1: raise ValueError("Expected one Encoding")
            value = value[0].ids
        elif isinstance(value[0], (list, tuple)):
            if len(value) != 1: raise ValueError("Expected one token sequence")
            value = list(value[0])
    if not isinstance(value, list): raise TypeError(f"Unsupported Token IDs type: {type(value)}")
    if not all(isinstance(x, int) for x in value): raise TypeError("Token IDs must be integers")
    return value

def tokenize_with_offsets(tokenizer, text):
    encoded = tokenizer(text, add_special_tokens=False, return_attention_mask=False, return_offsets_mapping=True)
    input_ids = normalize_ids(encoded); offsets = encoded["offset_mapping"]
    if isinstance(offsets, torch.Tensor): offsets = offsets.tolist()
    offsets = list(offsets)
    if offsets:
        first = offsets[0]
        if isinstance(first, (list, tuple)) and first and isinstance(first[0], (list, tuple)):
            if len(offsets) != 1: raise ValueError("Expected one offset sequence")
            offsets = first
    offsets = [(int(start), int(end)) for start, end in offsets]
    if len(input_ids) != len(offsets): raise RuntimeError("input_ids and offset_mapping length mismatch")
    return input_ids, offsets

def parse_assistant_spans(rendered_text, messages):
    start_marker, end_marker = "<|im_start|>", "<|im_end|>"
    spans, cursor = [], 0
    for msg_idx, msg in enumerate(messages):
        role, content = msg["role"], msg["content"]
        start_pos = rendered_text.find(start_marker, cursor)
        if start_pos < 0: raise RuntimeError(f"Message {msg_idx}: missing im_start")
        if rendered_text[cursor:start_pos].strip(): raise RuntimeError(f"Message {msg_idx}: unexpected text before header")
        header_start = start_pos + len(start_marker)
        header_end = rendered_text.find("\n", header_start)
        if header_end < 0: raise RuntimeError(f"Message {msg_idx}: missing header newline")
        header = rendered_text[header_start:header_end]
        parts = header.split(maxsplit=1); actual_role = parts[0] if parts else ""
        if actual_role != role: raise RuntimeError(f"Message {msg_idx}: role mismatch {actual_role} != {role}")
        body_start = header_end + 1
        end_pos = rendered_text.find(end_marker, body_start)
        if end_pos < 0: raise RuntimeError(f"Message {msg_idx}: missing im_end")
        body = rendered_text[body_start:end_pos]
        if role == "assistant" and content:
            if not body.endswith(content):
                raise RuntimeError(f"Message {msg_idx}: Assistant content is not at the end of message body. Body={repr(body[:200])}")
            content_start = end_pos - len(content)
            if rendered_text[content_start:end_pos] != content: raise RuntimeError(f"Message {msg_idx}: content span mismatch")
            spans.append((content_start, end_pos, msg_idx))
        cursor = end_pos + len(end_marker)
    if rendered_text[cursor:].strip(): raise RuntimeError("Unexpected text after final message")
    return spans

def build_assistant_mask(input_ids, offsets, spans):
    assistant_mask, message_ids = [False] * len(input_ids), [-1] * len(input_ids)
    for token_idx, (start, end) in enumerate(offsets):
        if start == end: continue
        for content_start, content_end, msg_idx in spans:
            if start >= content_start and end <= content_end:
                assistant_mask[token_idx] = True; message_ids[token_idx] = msg_idx
                break
            if start < content_end and end > content_start:
                raise RuntimeError(f"Token {token_idx} crosses Assistant content boundary")
    return assistant_mask, message_ids

class ShareGPTDataset(Dataset):
    def __init__(self, samples, tokenizer, max_length, num_heads=5):
        self.tokenizer, self.max_length, self.num_heads = tokenizer, max_length, num_heads
        self.samples = []
        if not tokenizer.is_fast: raise RuntimeError("Fast Tokenizer required for offset_mapping")
        skipped = 0
        for item in samples:
            messages = self._convert(item)
            if not messages: skipped += 1
            else: self.samples.append(messages)
        if not self.samples: raise ValueError("Dataset has no valid conversations")
        print(f"Dataset: {len(self.samples)} conversations, skipped={skipped}")

    @staticmethod
    def _convert(item):
        if not isinstance(item, dict): return None
        convs = item.get("conversations", item.get("messages", []))
        if not isinstance(convs, list): return None
        messages = []
        for turn in convs:
            if not isinstance(turn, dict): continue
            raw_role = turn.get("from", turn.get("role", ""))
            content = turn.get("value", turn.get("content", ""))
            if not isinstance(raw_role, str) or not isinstance(content, str) or not content.strip(): continue
            role = ROLE_MAP.get(raw_role.strip().lower())
            if role: messages.append({"role": role, "content": content.strip()})
        if not any(m["role"] == "assistant" for m in messages): return None
        return messages

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        messages = self.samples[idx]
        rendered_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        if not isinstance(rendered_text, str): raise TypeError("apply_chat_template must return str")
        full_ids, offsets = tokenize_with_offsets(self.tokenizer, rendered_text)
        spans = parse_assistant_spans(rendered_text, messages)
        assistant_mask, message_ids = build_assistant_mask(full_ids, offsets, spans)
        input_ids = full_ids[:self.max_length]
        assistant_mask, message_ids = assistant_mask[:self.max_length], message_ids[:self.max_length]
        valid_length = len(input_ids); padding_length = self.max_length - valid_length
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None: raise RuntimeError("Tokenizer pad_token_id is None")
        attention_mask = [1] * valid_length + [0] * padding_length
        input_ids += [pad_id] * padding_length
        assistant_mask += [False] * padding_length
        message_ids += [-1] * padding_length
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        attention_mask = torch.tensor(attention_mask, dtype=torch.long)
        assistant_mask = torch.tensor(assistant_mask, dtype=torch.bool)
        message_ids = torch.tensor(message_ids, dtype=torch.long)
        labels = input_ids.clone(); labels[~assistant_mask] = IGNORE_INDEX
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels,
                "assistant_mask": assistant_mask, "assistant_message_ids": message_ids}

def load_samples(data_path):
    if data_path.endswith(".jsonl"):
        samples = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip(): continue
                try: item = json.loads(line)
                except json.JSONDecodeError as e: raise ValueError(f"JSONL line {line_no}: {e}")
                if not isinstance(item, dict): raise ValueError(f"JSONL line {line_no} must be dict")
                samples.append(item)
    elif data_path.endswith(".json"):
        with open(data_path, "r", encoding="utf-8") as f: data = json.load(f)
        if isinstance(data, list): samples = data
        elif isinstance(data, dict):
            if "data" in data: samples = data["data"]
            elif "conversations" in data or "messages" in data: samples = [data]
            else: raise ValueError("Unsupported JSON root structure")
        else: raise ValueError("JSON root must be list or dict")
    else: raise ValueError("Only .json and .jsonl are supported")
    if not isinstance(samples, list) or not samples: raise ValueError("Data must be a non-empty list")
    return samples

def load_and_split_data(data_path, tokenizer, max_length, val_ratio, max_samples, num_heads, seed=42):
    samples = load_samples(data_path)
    valid = [item for item in samples if ShareGPTDataset._convert(item)]
    rng = random.Random(seed); rng.shuffle(valid)
    if max_samples is not None: valid = valid[:max_samples]
    if len(valid) < 2: raise ValueError("At least 2 valid conversations required")
    if not 0 < val_ratio < 1: raise ValueError("val_ratio must be between 0 and 1")
    n_val = min(max(1, int(len(valid) * val_ratio)), len(valid) - 1)
    train_ds = ShareGPTDataset(valid[n_val:], tokenizer, max_length, num_heads)
    val_ds = ShareGPTDataset(valid[:n_val], tokenizer, max_length, num_heads)
    return train_ds, val_ds

def get_valid_positions(assistant_mask, message_ids, offset):
    if offset <= 0: raise ValueError("offset must be positive")
    if offset >= assistant_mask.size(1):
        return torch.zeros((assistant_mask.size(0), 0), dtype=torch.bool, device=assistant_mask.device)
    source_mask, target_mask = assistant_mask[:, :-offset], assistant_mask[:, offset:]
    source_msg, target_msg = message_ids[:, :-offset], message_ids[:, offset:]
    return source_mask & target_mask & (source_msg == target_msg) & (source_msg >= 0)

def get_head_targets(batch, head_idx):
    offset = head_idx + 2
    labels, assistant_mask = batch["labels"], batch["assistant_mask"]
    message_ids = batch["assistant_message_ids"]
    valid = get_valid_positions(assistant_mask, message_ids, offset)
    targets = labels[:, offset:].clone(); targets[~valid] = IGNORE_INDEX
    return targets, valid, offset

def get_lr_scheduler(optimizer, warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps: return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def move_batch(batch, device):
    return {key: value.to(device) for key, value in batch.items()}

@torch.no_grad()
def get_base_hidden(base_model, batch, head_device):
    input_device = base_model.get_input_embeddings().weight.device
    outputs = base_model(input_ids=batch["input_ids"].to(input_device),
                         attention_mask=batch["attention_mask"].to(input_device),
                         use_cache=False, output_hidden_states=True)
    return outputs.hidden_states[-1].to(head_device)

@torch.no_grad()
def validate(base_model, medusa_heads, dataloader, device):
    medusa_heads.eval(); num_heads = medusa_heads.num_heads
    head_loss_sum, head_token_sum, head_correct = [0.0] * num_heads, [0] * num_heads, [0] * num_heads
    for batch in dataloader:
        batch = move_batch(batch, device); hidden = get_base_hidden(base_model, batch, device)
        for i in range(num_heads):
            targets, valid, offset = get_head_targets(batch, i)
            count = int(valid.sum().item())
            if count == 0: continue
            logits = medusa_heads.forward_head(i, hidden, base_model.lm_head)
            selected_logits = logits[:, :-offset, :][valid].float()
            selected_targets = targets[valid]
            loss_sum = F.cross_entropy(selected_logits, selected_targets, reduction="sum")
            correct = (selected_logits.argmax(dim=-1) == selected_targets).sum().item()
            head_loss_sum[i] += loss_sum.item(); head_token_sum[i] += count; head_correct[i] += correct
            del logits, selected_logits
        del hidden
    head_losses, head_accs = [], []
    for i in range(num_heads):
        if head_token_sum[i] == 0:
            head_losses.append(float("nan")); head_accs.append(float("nan"))
        else:
            head_losses.append(head_loss_sum[i] / head_token_sum[i])
            head_accs.append(head_correct[i] / head_token_sum[i])
    if any(not math.isfinite(x) for x in head_losses):
        raise RuntimeError("Validation contains a Head with zero valid supervised tokens.")
    return sum(head_losses), head_losses, head_accs

def main():
    args = parse_args()
    if args.num_heads < 1: raise ValueError("num_heads must be >= 1")
    if args.resblock_layers < 1: raise ValueError("resblock_layers must be >= 1")
    if args.batch_size < 1: raise ValueError("batch_size must be >= 1")
    if args.grad_accum_steps < 1: raise ValueError("grad_accum_steps must be >= 1")
    if args.max_length <= args.num_heads + 2: raise ValueError("max_length too short for Medusa offsets")
    if args.epochs < 1: raise ValueError("epochs must be >= 1")
    if args.patience < 1: raise ValueError("patience must be >= 1")
    if not 0 <= args.warmup_ratio < 1: raise ValueError("warmup_ratio must be in [0, 1)")
    random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    model_path = args.local_model_path or args.model_name
    print("\n========== Configuration ==========")
    print("Model:", model_path); print("Data:", args.data_path); print("Num Heads:", args.num_heads)
    print("Max Length:", args.max_length); print("Batch Size:", args.batch_size)
    print("Gradient Accumulation:", args.grad_accum_steps); print("Offset: i+2")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=True)
    if not tokenizer.is_fast: raise RuntimeError("Fast Tokenizer required")
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    train_ds, val_ds = load_and_split_data(args.data_path, tokenizer, args.max_length,
                                           args.val_ratio, args.max_samples, args.num_heads, args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"Train={len(train_ds)} | Val={len(val_ds)}")

    print("\n========== Loading Base Model ==========")
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True, use_cache=False
    )
    for parameter in base_model.parameters(): parameter.requires_grad_(False)
    base_model.eval()
    device = base_model.lm_head.weight.device
    if device.type != "cuda": raise RuntimeError("LM Head is not on CUDA.")
    print("Medusa Device:", device)

    medusa_heads = MedusaHeads(base_model.config.hidden_size, args.num_heads, args.resblock_layers)
    medusa_heads = medusa_heads.to(device=device, dtype=torch.bfloat16)
    optimizer = torch.optim.AdamW(medusa_heads.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    updates_per_epoch = math.ceil(len(train_loader) / args.grad_accum_steps)
    total_updates = updates_per_epoch * args.epochs
    warmup_steps = int(total_updates * args.warmup_ratio)
    scheduler = get_lr_scheduler(optimizer, warmup_steps, total_updates)
    os.makedirs(args.save_dir, exist_ok=True)
    best_val_loss, patience_counter, global_step = float("inf"), 0, 0

    for epoch in range(args.epochs):
        medusa_heads.train()
        train_correct, train_tokens = [0] * args.num_heads, [0] * args.num_heads
        train_loss_sums = [0.0] * args.num_heads
        print(f"\n========== Epoch {epoch + 1}/{args.epochs} ==========")
        loader_iter = iter(train_loader)

        for group_idx in range(updates_per_epoch):
            group_batches = list(islice(loader_iter, args.grad_accum_steps))
            if not group_batches: break
            group_token_counts = [0] * args.num_heads
            for batch_cpu in group_batches:
                for i in range(args.num_heads):
                    _, valid, _ = get_head_targets(batch_cpu, i)
                    group_token_counts[i] += int(valid.sum().item())
            optimizer.zero_grad(set_to_none=True)
            group_loss_sums, has_gradient = [0.0] * args.num_heads, False

            for batch_cpu in group_batches:
                batch = move_batch(batch_cpu, device)
                hidden = get_base_hidden(base_model, batch, device)
                for i in range(args.num_heads):
                    total_count = group_token_counts[i]
                    if total_count == 0: continue
                    targets, valid, offset = get_head_targets(batch, i)
                    count = int(valid.sum().item())
                    if count == 0: continue
                    logits = medusa_heads.forward_head(i, hidden, base_model.lm_head)
                    selected_logits = logits[:, :-offset, :][valid].float()
                    selected_targets = targets[valid]
                    loss_sum = F.cross_entropy(selected_logits, selected_targets, reduction="sum")
                    normalized_loss = loss_sum / total_count
                    normalized_loss.backward()
                    has_gradient = True
                    with torch.no_grad():
                        correct = (selected_logits.argmax(dim=-1) == selected_targets).sum().item()
                        train_correct[i] += correct; train_tokens[i] += count
                        loss_value = loss_sum.detach().item()
                        train_loss_sums[i] += loss_value; group_loss_sums[i] += loss_value
                    del logits, selected_logits, selected_targets, loss_sum, normalized_loss
                del hidden

            if has_gradient:
                optimizer.step(); scheduler.step(); global_step += 1
                avg_head_losses = [
                    group_loss_sums[i] / group_token_counts[i] if group_token_counts[i] else 0.0
                    for i in range(args.num_heads)
                ]
                print(f"Epoch={epoch+1} Step={global_step} Loss={sum(avg_head_losses):.4f} LR={scheduler.get_last_lr()[0]:.8f}")
                for i in range(args.num_heads):
                    print(f" Head {i} | Offset={i+2} | Loss={avg_head_losses[i]:.4f} | Tokens={group_token_counts[i]}")
            else:
                print(f"Epoch={epoch+1} Group={group_idx+1}: Skipped (no valid tokens)")

        print("\n========== Training Metrics ==========")
        for i in range(args.num_heads):
            count = train_tokens[i]
            if count == 0:
                print(f"Head {i}: No valid tokens")
                continue
            acc, avg_loss = train_correct[i] / count, train_loss_sums[i] / count
            print(f"Head {i} | Train Loss={avg_loss:.4f} | Top-1 Accuracy={acc:.4f} | Tokens={count}")

        val_total, val_head_losses, val_head_accs = validate(base_model, medusa_heads, val_loader, device)
        print(f"\nEpoch {epoch+1} | Val Loss={val_total:.4f}")

        for i in range(args.num_heads):
            print(f"Head {i} | Val Loss={val_head_losses[i]:.4f} | Val Acc={val_head_accs[i]:.4f}")

        if val_total < best_val_loss:
            best_val_loss, patience_counter = val_total, 0
            save_path = os.path.join(args.save_dir, "medusa_heads_best.pt")
            torch.save(medusa_heads.state_dict(), save_path)
            print(f"Saved best model: {save_path}")
        else:
            patience_counter += 1
            print(f"Validation did not improve. Patience: {patience_counter}/{args.patience}")
            if patience_counter >= args.patience:
                print("Early stopping")
                break

    config = {
        "base_model": model_path, "num_heads": args.num_heads,
        "resblock_layers": args.resblock_layers, "hidden_size": base_model.config.hidden_size,
        "method": "medusa-1-legacy", "offset": "i+2",
        "assistant_mask": "qwen3-offset-mapping-v9",
        "mask_policy": "assistant-final-answer-only",
        "cross_message_prediction": False,
        "max_length": args.max_length, "best_val_loss": best_val_loss
    }
    with open(os.path.join(args.save_dir, "medusa_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"\nDone. Best Val Loss={best_val_loss:.4f}")

if __name__ == "__main__":
    main()

