
from transformers import AutoTokenizer

MODEL_PATH = "/dataset_ns/XA/iVoT/xa00430/model/basemodel/Qwen3-8B"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True
)

messages = [
    {"role": "user", "content": "你好，请介绍一下人工智能。"},
    {"role": "assistant", "content": "人工智能是一门研究智能系统的学科。"},
    {"role": "user", "content": "它有哪些应用？"},
    {"role": "assistant", "content": "它可以用于医疗、教育和工业。"}
]

result = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    return_dict=True,
    return_assistant_tokens_mask=True,
    add_generation_prompt=False
)

print("返回字段:", result.keys())

mask = result.get("assistant_masks")

if mask is None:
    raise RuntimeError("没有返回 assistant_masks")

total = len(mask)
valid = sum(mask)

print("Total tokens:", total)
print("Assistant tokens:", valid)
print("Assistant ratio:", valid / max(total, 1))

if valid == 0:
    raise RuntimeError(
        "Assistant mask 全为零，禁止开始正式训练！"
    )

ids = result["input_ids"]

print("\nMask 对应 Token：")
for token_id, flag in zip(ids, mask):
    token = tokenizer.decode([token_id])
    print(f"{flag} | {repr(token)}")

print("\nAssistant Mask 测试通过")
