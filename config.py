# ============================================================
# config.py
# Qwen3-8B Speculative Decoding Benchmark
# vLLM 0.27.1
# ============================================================

# 1. Local Model Paths
MODEL_PATHS = {
    "target": "/workspace/models/Qwen3-8B",
    "draft_06b": "/workspace/models/Qwen3-0.6B",
    "draft_17b": "/workspace/models/Qwen3-1.7B",
    # EAGLE-3 speculator 路径请按实际 checkpoint 填写
    # 例如 Tengyunw/qwen3_8b_eagle3 下载到本地的目录
    "eagle3": "/workspace/models/Qwen3-8B-EAGLE3",
}

# 2. Dataset
ALPACA_PARQUET = "/workspace/data/alpaca.parquet"
NUM_SAMPLES = 500  # 固定前 500 条

# 3. Experiments: 4 groups × 3 formal runs
EXPERIMENTS = [
    {"name": "baseline",     "method": None,          "draft_key": None,        "num_spec_tokens": 0},
    {"name": "draft_06b",    "method": "draft_model", "draft_key": "draft_06b", "num_spec_tokens": 5},
    {"name": "draft_17b",    "method": "draft_model", "draft_key": "draft_17b", "num_spec_tokens": 5},
    {"name": "eagle3_8b",    "method": "eagle3",      "draft_key": "eagle3",    "num_spec_tokens": 3},
]

NUM_RUNS = 3  # 每组正式运行 3 轮

# 4. Generation defaults
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.0
TOP_P = 1.0
SEED = 42  # vLLM 0.27.1 使用 seed 保证可复现

# 5. Output
OUTPUT_DIR = "./results"
CSV_FILE = f"{OUTPUT_DIR}/benchmark_results.csv"
JSON_FILE = f"{OUTPUT_DIR}/benchmark_results.json"
LOG_FILE = f"{OUTPUT_DIR}/benchmark.log"

# 6. Six core metric keys
CORE_METRICS = [
    "num_drafts",
    "num_draft_tokens",
    "num_accepted_tokens",
    "draft_acceptance_rate",
    "mean_acceptance_length",
    "output_throughput_tok_s",
]
