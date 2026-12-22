# ============================================================
# config.py  (vLLM 0.27.1, Qwen3-8B speculative decoding)
# ============================================================

import os

# ============================================================
# Paths
# ============================================================
MODEL_PATHS = {
    'target': '/dataset_ns/XA/iVoT/xa00430/model/basemodel/Qwen3-8B',
    'draft_06b': 'Qwen/Qwen3-0.6B',          # 本地路径按需改
    'draft_17b': 'Qwen/Qwen3-1.7B',          # 本地路径按需改
    'eagle3': '/workspace/models/Qwen3-8B-speculator.eagle3',
}

DATASET_PATH = './Alpaca.parquet'

# ============================================================
# Experiment parameters
# ============================================================
MAX_SAMPLES = 100        # 之前跑通的数量，改回 500 需确认显存
RANDOM_SEED = 42
MAX_NEW_TOKENS = 128     # 按实际需要调整
TEMPERATURE = 0.0        # 投机解码通常用 greedy
IGNORE_EOS = False
WARMUP_ROUNDS = 1
TEST_ROUNDS = 3

# ============================================================
# vLLM base config
# ============================================================
# gpu_memory_utilization 之前 0.9 会 OOM，降到 0.7 保险
# 如果跑 EAGLE3 step=4 还 OOM，可以降到 0.65 或开 enforce_eager=True
VLLM_CONFIG = {
    'tensor_parallel_size': 1,
    'gpu_memory_utilization': 0.70,
    'disable_log_stats': False,
    'enforce_eager': False,   # 显存紧张时改为 True
    'dtype': 'bfloat16',
}

# ============================================================
# GPU monitor
# ============================================================
GPU_DEVICE_INDEX = 0
ENABLE_GPU_MONITOR = True

# ============================================================
# Logging / output dirs
# ============================================================
LOG_DIR = 'logs'
RESULT_DIR = 'results'

# ============================================================
# Metrics for summary
# ============================================================
METRIC_FIELDS = [
    'TPOT_ms',
    'Batch_Avg_Token_Latency_ms',
    'Output_TPS',
    'Acceptance_Rate_percent',
    'Acceptance_Length',
    'GPU_Memory_GB',
    'TPOT_Speedup',
]

# ============================================================
# Experiments
# ============================================================
# 原有四组（保留，方便对比）
# + 新增四组消融实验
EXPERIMENTS = [
    # ---- Baseline ----
    {
        'name': 'Baseline',
        'method': 'baseline',
        'config': None,
    },

    # ---- Classic: Qwen3-0.6B, k=5 (原始) ----
    {
        'name': 'Classic_06B_k5',
        'method': 'classic',
        'config': {
            'model': MODEL_PATHS['draft_06b'],
            'num_speculative_tokens': 5,
        },
    },

    # ---- Classic: Qwen3-1.7B, k=5 (原始，负加速) ----
    {
        'name': 'Classic_17B_k5',
        'method': 'classic',
        'config': {
            'model': MODEL_PATHS['draft_17b'],
            'num_speculative_tokens': 5,
        },
    },

    # ---- Classic: Qwen3-1.7B, k=3 (新增) ----
    {
        'name': 'Classic_17B_k3',
        'method': 'classic',
        'config': {
            'model': MODEL_PATHS['draft_17b'],
            'num_speculative_tokens': 3,
        },
    },

    # ---- Classic: Qwen3-1.7B, k=7 (新增) ----
    {
        'name': 'Classic_17B_k7',
        'method': 'classic',
        'config': {
            'model': MODEL_PATHS['draft_17b'],
            'num_speculative_tokens': 7,
        },
    },

    # ---- EAGLE3, step=3 (原始) ----
    {
        'name': 'EAGLE3_step3',
        'method': 'eagle3',
        'config': {
            'model': MODEL_PATHS['eagle3'],
            'num_speculative_tokens': 3,
        },
    },

    # ---- EAGLE3, step=2 (新增) ----
    {
        'name': 'EAGLE3_step2',
        'method': 'eagle3',
        'config': {
            'model': MODEL_PATHS['eagle3'],
            'num_speculative_tokens': 2,
        },
    },

    # ---- EAGLE3, step=4 (新增) ----
    {
        'name': 'EAGLE3_step4',
        'method': 'eagle3',
        'config': {
            'model': MODEL_PATHS['eagle3'],
            'num_speculative_tokens': 4,
        },
    },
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
