
# config.py

MODEL_PATHS = {
    "target": "/your_path/Qwen3-8B",
    "draft_06b": "/your_path/Qwen3-0.6B",
    "draft_17b": "/your_path/Qwen3-1.7B",
    "eagle3": "/your_path/Qwen3-8B-speculator.eagle3",
}

# Alpaca 数据集
DATASET_PATH = "./Alpaca.parquet"

MAX_SAMPLES = 300

# 推理配置
VLLM_CONFIG = {
    "dtype": "bfloat16",
    "tensor_parallel_size": 1,
    "gpu_memory_utilization": 0.90,
    "max_model_len": 4096,
    "max_num_seqs": 4,
    "trust_remote_code": True,
}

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

MAX_NEW_TOKENS = 256

WARMUP_ROUNDS = 1
TEST_ROUNDS = 5

RESULT_DIR = "./results"
