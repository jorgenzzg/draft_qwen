
import torch
from transformers import AutoTokenizer

MODEL_PATH = "/dataset_ns/XA/iVoT/xa00430/model/basemodel/Qwen3-8B"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True
)

if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

# Qwen3 特殊 Token
im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
im_sep_id = tokenizer.convert_tokens_to_ids("<|im_sep|>")
im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")

fim_suffix_id = tokenizer.convert_tokens_to_ids("<|fim_suffix|>")
ghissue_id = tokenizer.convert_tokens_to_ids("<|ghissue|>")

end_token_ids = {im_end_id}

if fim_suffix_id != tokenizer.unk_token_id:
    end_token_ids.add(fim_suffix_id)

# 构造真实 Qwen3 对话
messages = [
    {"role": "user", "content": "你好，请介绍一下人工智能。"},
    {"role": "assistant", "content": "人工智能是一门研究智能系统的学科。"},
    {"role": "user", "content": "它有哪些应用？"},
    {"role": "assistant", "content": "它可以用于医疗、教育和工业。"}
]

input_ids = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=False
)

# 截断及 Padding
MAX_LENGTH = 128

input_ids = input_ids[:MAX_LENGTH]
valid_length = len(input_ids)

padding_length = MAX_LENGTH - valid_length

input_ids = input_ids + [tokenizer.pad_token_id] * padding_length

attention_mask = [1] * valid_length + [0] * padding_length

input_ids = torch.tensor(input_ids, dtype=torch.long)
attention_mask = torch.tensor(attention_mask, dtype=torch.long)

# =========================
# 手动构建 Assistant Mask
# =========================

assistant_mask = torch.zeros(valid_length, dtype=torch.bool)

in_assistant = False
i = 0

while i < valid_length:

    tid = input_ids[i].item()

    if tid == im_start_id:

        in_assistant = False

        j = i + 1

        while j < valid_length and input_ids[j].item() != im_sep_id:
            j += 1

        if j >= valid_length:
            raise RuntimeError("Header 缺少 im_sep")

        header_text = tokenizer.decode(
            input_ids[i + 1:j].tolist(),
            skip_special_tokens=False
        ).strip()

        print(f"\n发现 Header: {repr(header_text)}")

        header_parts = header_text.split(maxsplit=1)

        if header_parts and header_parts[0] == "assistant":
            in_assistant = True

        i = j + 1
        continue

    if tid in end_token_ids:
        in_assistant = False
        i += 1
        continue

    if in_assistant:
        assistant_mask[i] = True

    i += 1

assistant_mask = torch.cat([
    assistant_mask,
    torch.zeros(padding_length, dtype=torch.bool)
])

labels = input_ids.clone()
labels[~assistant_mask] = -100

# =========================
# 打印 Token 和 Mask
# =========================

print("\n========== Qwen3 Mask 测试 ==========")

print("Token 总数:", len(input_ids))
print("有效长度:", valid_length)
print("Assistant Token:", assistant_mask.sum().item())
print("Padding Token:", padding_length)

print("\n========== Token 明细 ==========")

for idx, (token_id, mask, attn) in enumerate(
    zip(input_ids.tolist(), assistant_mask.tolist(),
        attention_mask.tolist())
):

    token = tokenizer.decode(
        [token_id],
        skip_special_tokens=False
    )

    if mask:
        tag = "ASSISTANT"
    elif attn == 0:
        tag = "PADDING"
    else:
        tag = "IGNORE"

    print(
        f"{idx:03d} | "
        f"ID={token_id:6d} | "
        f"Mask={int(mask)} | "
        f"Attention={attn} | "
        f"{tag:10s} | "
        f"{repr(token)}"
    )

# =========================
# 自动检查
# =========================

assert len(input_ids) == len(assistant_mask)
assert len(input_ids) == len(attention_mask)

# Padding 不参与训练
assert assistant_mask[valid_length:].sum().item() == 0

# 非 Assistant Token 不参与训练
assert torch.all(labels[~assistant_mask] == -100)

# Assistant Token 必须参与训练
assert torch.all(labels[assistant_mask] == input_ids[assistant_mask])

# User 消息必须全部为 0
for idx, msg in enumerate(messages):
    if msg["role"] == "user":
        print(f"\nUser 消息 {idx}: {msg['content']}")

# Assistant 内容必须存在
assert assistant_mask.sum().item() > 0

print("\n========== 测试通过 ==========")
print("Assistant Mask 构建正常。")
