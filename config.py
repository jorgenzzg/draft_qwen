# ============================================================
# config.py  (vLLM 0.27.1, Qwen3-8B speculative decoding)
# 实验二：在实验一基础上只增加步长消融组，其他参数完全不变
# ============================================================

import os

# ============================================================
# 1. Local Model Paths (与实验一完全一致)
# ============================================================
MODEL_PATHS = {
    "target": "/dataset_ns/XA/iVoT/xa00430/model/basemodel/Qwen3-8B",
    "draft_06b": "/dataset_ns/XA/iVoT/xa00430/model/basemodel/Qwen3-0.6B",
    "draft_17b": "/dataset_ns/XA/iVoT/xa00430/model/basemodel/Qwen3-1.7B",
    "eagle3": "/dataset_ns/XA/iVoT/xa00430/model/basemodel/Qwen3-8B-speculator.eagle3",
}

# ============================================================
# 2. vLLM Configuration (与实验一完全一致)
# ============================================================
VLLM_CONFIG = {
    "dtype": "bfloat16",
    "tensor_parallel_size": 1,
    "gpu_memory_utilization": 0.50,   # ← 实验一的值，不要改
    "max_model_len": 4096,            # ← 加回
    "max_num_seqs": 4,                # ← 加回
    "trust_remote_code": True,        # ← 加回
    "seed": 42,                       # ← 加回
    "enforce_eager": False,
    "disable_log_stats": False,
}

# ============================================================
# 3. Dataset Configuration (与实验一完全一致)
# ============================================================
DATASET_PATH = "/home/xa00430/modeltest/data/Alpaca.parquet"  # ← 实验一的路径
MAX_SAMPLES = 100
RANDOM_SEED = 42

# ============================================================
# 4. Generation Configuration (与实验一完全一致)
# ============================================================
MAX_NEW_TOKENS = 256    # ← 实验一的值！不要改成 128
TEMPERATURE = 0.0
IGNORE_EOS = False

# ============================================================
# 5. Benchmark Configuration (与实验一完全一致)
# ============================================================
WARMUP_ROUNDS = 1
TEST_ROUNDS = 3
RESULT_DIR = "./results"
LOG_DIR = "./logs"

# ============================================================
# 6. GPU Monitoring (与实验一完全一致)
# ============================================================
GPU_DEVICE_INDEX = 0
ENABLE_GPU_MONITOR = True

# ============================================================
# 7. Metrics for summary (保留实验二的扩展字段)
# ============================================================
METRIC_FIELDS = [
    'TPOT_ms',
    'Batch_Avg_Token_Latency_ms',  # 实验二新增，不影响
    'Output_TPS',
    'Acceptance_Rate_percent',
    'Acceptance_Length',
    'GPU_Memory_GB',
    'TPOT_Speedup',
]

# ============================================================
# 8. Experiments
# 实验一原有4组 + 步长消融6组 = 10组
# ============================================================
EXPERIMENTS = [
    # ---- 原有四组（与实验一完全一致）----
    {"name": "Baseline", "method": "baseline", "config": None},
    {"name": "Classic_06B_k5", "method": "classic",
     "config": {"model": MODEL_PATHS["draft_06b"], "num_speculative_tokens": 5}},
    {"name": "Classic_17B_k5", "method": "classic",
     "config": {"model": MODEL_PATHS["draft_17b"], "num_speculative_tokens": 5}},
    {"name": "EAGLE3_step3", "method": "eagle3",
     "config": {"model": MODEL_PATHS["eagle3"], "num_speculative_tokens": 3}},

    # ---- 新增步长消融组 ----
    # 0.6B: k=3, k=7
    {"name": "Classic_06B_k3", "method": "classic",
     "config": {"model": MODEL_PATHS["draft_06b"], "num_speculative_tokens": 3}},
    {"name": "Classic_06B_k7", "method": "classic",
     "config": {"model": MODEL_PATHS["draft_06b"], "num_speculative_tokens": 7}},
    # 1.7B: k=3, k=7
    {"name": "Classic_17B_k3", "method": "classic",
     "config": {"model": MODEL_PATHS["draft_17b"], "num_speculative_tokens": 3}},
    {"name": "Classic_17B_k7", "method": "classic",
     "config": {"model": MODEL_PATHS["draft_17b"], "num_speculative_tokens": 7}},
    # EAGLE3: step=2, step=4
    {"name": "EAGLE3_step2", "method": "eagle3",
     "config": {"model": MODEL_PATHS["eagle3"], "num_speculative_tokens": 2}},
    {"name": "EAGLE3_step4", "method": "eagle3",
     "config": {"model": MODEL_PATHS["eagle3"], "num_speculative_tokens": 4}},
]









# # ============================================================
# # config.py
# # Qwen3-8B Speculative Decoding Benchmark
# # vLLM 0.27.1
# # ============================================================

# # 1. Local Model Paths
# MODEL_PATHS = {
#     "target": "/dataset_ns/XA/iVoT/xa00430/model/basemodel/Qwen3-8B",
#     "draft_06b": "/dataset_ns/XA/iVoT/xa00430/model/basemodel/Qwen3-0.6B",
#     "draft_17b": "/dataset_ns/XA/iVoT/xa00430/model/basemodel/Qwen3-1.7B",
#     "eagle3": "/dataset_ns/XA/iVoT/xa00430/model/basemodel/Qwen3-8B-speculator.eagle3",
# }

# # 2. vLLM Configuration
# VLLM_CONFIG = {
#     "dtype": "bfloat16",
#     "tensor_parallel_size": 1,
#     "gpu_memory_utilization": 0.50,
#     "max_model_len": 4096,
#     "max_num_seqs": 4,
#     "trust_remote_code": True,
#     "seed": 42,
#     "enforce_eager": False,
#     "disable_log_stats": False,  # 必须 False，否则 RequestOutput.metrics 为 None
# }

# # 3. Speculative Decoding Configuration
# SPECULATIVE_CONFIGS = {
#     "classic_06b": {
#         "method": "draft_model",
#         "model": MODEL_PATHS["draft_06b"],
#         "num_speculative_tokens": 5,
#     },
#     "classic_17b": {
#         "method": "draft_model",
#         "model": MODEL_PATHS["draft_17b"],
#         "num_speculative_tokens": 5,
#     },
#     "eagle3": {
#         "method": "eagle3",
#         "model": MODEL_PATHS["eagle3"],
#         "num_speculative_tokens": 3,
#     },
# }

# # 4. Dataset Configuration
# DATASET_PATH = "/home/xa00430/modeltest/data/Alpaca.parquet"
# MAX_SAMPLES = 100
# RANDOM_SEED = 42

# # 5. Generation Configuration
# MAX_NEW_TOKENS = 256
# TEMPERATURE = 0.0
# IGNORE_EOS = False

# # 6. Benchmark Configuration
# WARMUP_ROUNDS = 1
# TEST_ROUNDS = 3
# RESULT_DIR = "./results"
# LOG_DIR = "./logs"

# # 7. GPU Monitoring
# GPU_DEVICE_INDEX = 0
# GPU_SAMPLE_INTERVAL = 0.2
# ENABLE_GPU_MONITOR = True

# # 8. Experiment Configuration
# EXPERIMENTS = [
#     {"name": "Baseline", "method": "baseline", "config": None},
#     {"name": "Classic_06B", "method": "draft_model", "config": SPECULATIVE_CONFIGS["classic_06b"]},
#     {"name": "Classic_17B", "method": "draft_model", "config": SPECULATIVE_CONFIGS["classic_17b"]},
#     {"name": "EAGLE3", "method": "eagle3", "config": SPECULATIVE_CONFIGS["eagle3"]},
# ]

# # 9. Six Core Metrics
# METRIC_FIELDS = [
#     "TPOT_ms",
#     "Output_TPS",
#     "Acceptance_Rate_percent",
#     "Acceptance_Length",
#     "GPU_Memory_GB",
#     "TPOT_Speedup",
# ]
