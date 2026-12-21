
# config.py

# 本地模型目录
MODEL_PATHS = {
    "target": "/workspace/models/Qwen3-8B",

    "draft_06b": "/workspace/models/Qwen3-0.6B",

    "draft_17b": "/workspace/models/Qwen3-1.7B",

    "eagle3": "/workspace/models/Qwen3-8B-speculator.eagle3",
}

# vLLM 推理配置
VLLM_CONFIG = {
    "dtype": "bfloat16",
    "tensor_parallel_size": 1,

    # 根据 GPU 显存调整
    "gpu_memory_utilization": 0.90,

    "max_model_len": 4096,
    "max_num_seqs": 4,
    "trust_remote_code": True,
}

# Speculative 配置
SPECULATIVE_CONFIGS = {
    "baseline": None,

    "classic_06b": {
        "method": "draft_model",
        "model": MODEL_PATHS["draft_06b"],
        "num_speculative_tokens": 5,
    },

    "classic_17b": {
        "method": "draft_model",
        "model": MODEL_PATHS["draft_17b"],
        "num_speculative_tokens": 5,
    },

    "eagle3": {
        "method": "eagle3",
        "model": MODEL_PATHS["eagle3"],
        "num_speculative_tokens": 3,
    },
}

# 生成配置
MAX_NEW_TOKENS = 256

TEMPERATURE = 0.0
TOP_P = 1.0

# 实验设置
WARMUP_ROUNDS = 1
TEST_ROUNDS = 3

# 结果目录
RESULT_DIR = "./results"
