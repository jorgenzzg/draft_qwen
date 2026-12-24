
# ============================================================
# config.py
# Qwen3-8B Speculative Decoding Benchmark
# vLLM 0.27.1
#
# Experiment groups:
#   1. Baseline
#   2. Classic Draft Model: 0.6B / 1.7B
#   3. EAGLE3
#   4. Medusa-1: h3 / h5
#
# Total: 12 experiments
# ============================================================

import os

# ============================================================
# 1. Local Model Paths
# ============================================================

MODEL_PATHS = {
    # Target model
    "target": (
        "/dataset_ns/XA/iVoT/xa00430/model/"
        "basemodel/Qwen3-8B"
    ),

    # Classic draft models
    "draft_06b": (
        "/dataset_ns/XA/iVoT/xa00430/model/"
        "basemodel/Qwen3-0.6B"
    ),

    "draft_17b": (
        "/dataset_ns/XA/iVoT/xa00430/model/"
        "basemodel/Qwen3-1.7B"
    ),

    # EAGLE3
    "eagle3": (
        "/dataset_ns/XA/iVoT/xa00430/model/"
        "basemodel/Qwen3-8B-speculator.eagle3"
    ),

    # Medusa-1 converted checkpoints
    "medusa_h3": os.path.abspath("./vllm_medusa_h3"),

    "medusa_h5": os.path.abspath("./vllm_medusa_h5"),
}


# ============================================================
# 2. vLLM Configuration
# ============================================================

VLLM_CONFIG = {
    "dtype": "bfloat16",

    "tensor_parallel_size": 1,

    "gpu_memory_utilization": 0.50,

    "max_model_len": 4096,

    "max_num_seqs": 4,

    "trust_remote_code": True,

    "seed": 42,

    "enforce_eager": False,

    "disable_log_stats": False,
}


# ============================================================
# 3. Dataset Configuration
# ============================================================

DATASET_PATH = (
    "/home/xa00430/modeltest/data/Alpaca.parquet"
)

MAX_SAMPLES = 100

RANDOM_SEED = 42


# ============================================================
# 4. Generation Configuration
# ============================================================

MAX_NEW_TOKENS = 256

TEMPERATURE = 0.0

IGNORE_EOS = False


# ============================================================
# 5. Benchmark Configuration
# ============================================================

WARMUP_ROUNDS = 1

TEST_ROUNDS = 3

RESULT_DIR = "./results"

LOG_DIR = "./logs"


# ============================================================
# 6. GPU Monitoring
# ============================================================

GPU_DEVICE_INDEX = 0

ENABLE_GPU_MONITOR = True


# ============================================================
# 7. Metrics for summary
# ============================================================

METRIC_FIELDS = [
    "TPOT_ms",
    "Batch_Avg_Token_Latency_ms",
    "Output_TPS",
    "Acceptance_Rate_percent",
    "Acceptance_Length",
    "GPU_Memory_GB",
    "TPOT_Speedup",
]


# ============================================================
# 8. Experiment Configuration
# ============================================================

EXPERIMENTS = [

    # --------------------------------------------------------
    # A. Baseline
    # --------------------------------------------------------

    {
        "name": "Baseline",
        "method": "baseline",
        "config": None,
    },


    # --------------------------------------------------------
    # B. Classic Draft Model: Qwen3-0.6B
    # --------------------------------------------------------

    {
        "name": "Classic_06B_k3",
        "method": "classic",
        "config": {
            "method": "draft_model",
            "model": MODEL_PATHS["draft_06b"],
            "num_speculative_tokens": 3,
        },
    },

    {
        "name": "Classic_06B_k5",
        "method": "classic",
        "config": {
            "method": "draft_model",
            "model": MODEL_PATHS["draft_06b"],
            "num_speculative_tokens": 5,
        },
    },

    {
        "name": "Classic_06B_k7",
        "method": "classic",
        "config": {
            "method": "draft_model",
            "model": MODEL_PATHS["draft_06b"],
            "num_speculative_tokens": 7,
        },
    },


    # --------------------------------------------------------
    # C. Classic Draft Model: Qwen3-1.7B
    # --------------------------------------------------------

    {
        "name": "Classic_17B_k3",
        "method": "classic",
        "config": {
            "method": "draft_model",
            "model": MODEL_PATHS["draft_17b"],
            "num_speculative_tokens": 3,
        },
    },

    {
        "name": "Classic_17B_k5",
        "method": "classic",
        "config": {
            "method": "draft_model",
            "model": MODEL_PATHS["draft_17b"],
            "num_speculative_tokens": 5,
        },
    },

    {
        "name": "Classic_17B_k7",
        "method": "classic",
        "config": {
            "method": "draft_model",
            "model": MODEL_PATHS["draft_17b"],
            "num_speculative_tokens": 7,
        },
    },


    # --------------------------------------------------------
    # D. EAGLE3
    # --------------------------------------------------------

    {
        "name": "EAGLE3_step2",
        "method": "eagle3",
        "config": {
            "method": "eagle3",
            "model": MODEL_PATHS["eagle3"],
            "num_speculative_tokens": 2,
        },
    },

    {
        "name": "EAGLE3_step3",
        "method": "eagle3",
        "config": {
            "method": "eagle3",
            "model": MODEL_PATHS["eagle3"],
            "num_speculative_tokens": 3,
        },
    },

    {
        "name": "EAGLE3_step4",
        "method": "eagle3",
        "config": {
            "method": "eagle3",
            "model": MODEL_PATHS["eagle3"],
            "num_speculative_tokens": 4,
        },
    },


    # --------------------------------------------------------
    # E. Medusa-1
    # --------------------------------------------------------

    {
        "name": "Medusa_h3",
        "method": "medusa",
        "config": {
            "method": "medusa",
            "model": MODEL_PATHS["medusa_h3"],
            "num_speculative_tokens": 3,
        },
    },

    {
        "name": "Medusa_h5",
        "method": "medusa",
        "config": {
            "method": "medusa",
            "model": MODEL_PATHS["medusa_h5"],
            "num_speculative_tokens": 5,
        },
    },

]


# ============================================================
# 9. Experiment Validation
# ============================================================

def validate_config():

    assert os.path.isdir(MODEL_PATHS["target"]), (
        f"Target model not found: {MODEL_PATHS['target']}"
    )

    for key in ["medusa_h3", "medusa_h5"]:
        model_dir = MODEL_PATHS[key]

        assert os.path.isdir(model_dir), (
            f"Medusa model directory not found: {model_dir}"
        )

        assert os.path.isfile(
            os.path.join(model_dir, "config.json")
        ), f"Missing config.json: {model_dir}"

        assert os.path.isfile(
            os.path.join(model_dir, "model.safetensors")
        ), f"Missing model.safetensors: {model_dir}"

    assert os.path.isfile(DATASET_PATH), (
        f"Dataset not found: {DATASET_PATH}"
    )

    print("Configuration validation passed.")

    print(f"Target: {MODEL_PATHS['target']}")

    print(f"Medusa h3: {MODEL_PATHS['medusa_h3']}")

    print(f"Medusa h5: {MODEL_PATHS['medusa_h5']}")

    print(f"Total experiments: {len(EXPERIMENTS)}")


if __name__ == "__main__":
    validate_config()





























# ============================================================
# config.py  (vLLM 0.27.1, Qwen3-8B speculative decoding)
# 实验二：在实验一基础上只增加步长消融组，其他参数完全不变
# ============================================================

import os

# ============================================================
# 1. Local Model Paths
# ============================================================
MODEL_PATHS = {
    "target": "/dataset_ns/XA/iVoT/xa00430/model/basemodel/Qwen3-8B",
    "draft_06b": "/dataset_ns/XA/iVoT/xa00430/model/basemodel/Qwen3-0.6B",
    "draft_17b": "/dataset_ns/XA/iVoT/xa00430/model/basemodel/Qwen3-1.7B",
    "eagle3": "/dataset_ns/XA/iVoT/xa00430/model/basemodel/Qwen3-8B-speculator.eagle3",
}

# ============================================================
# 2. vLLM Configuration
# ============================================================
VLLM_CONFIG = {
    "dtype": "bfloat16",
    "tensor_parallel_size": 1,
    "gpu_memory_utilization": 0.50,
    "max_model_len": 4096,
    "max_num_seqs": 4,
    "trust_remote_code": True,
    "seed": 42,
    "enforce_eager": False,
    "disable_log_stats": False,
}

# ============================================================
# 3. Dataset Configuration
# ============================================================
DATASET_PATH = "/home/xa00430/modeltest/data/Alpaca.parquet"
MAX_SAMPLES = 100
RANDOM_SEED = 42

# ============================================================
# 4. Generation Configuration
# ============================================================
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.0
IGNORE_EOS = False

# ============================================================
# 5. Benchmark Configuration
# ============================================================
WARMUP_ROUNDS = 1
TEST_ROUNDS = 3
RESULT_DIR = "./results"
LOG_DIR = "./logs"

# ============================================================
# 6. GPU Monitoring
# ============================================================
GPU_DEVICE_INDEX = 0
ENABLE_GPU_MONITOR = True

# ============================================================
# 7. Metrics for summary
# 注：benchmark.py 已改用文件内 MAIN_FIELDS / APPENDIX_FIELDS，
#     此列表当前不被使用，保留仅作记录。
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
# 8. Experiments
# 原有4组 + 步长消融6组 = 10组
# ============================================================
EXPERIMENTS = [
    # ---- 原有四组 ----
    {"name": "Baseline", "method": "baseline", "config": None},
    {"name": "Classic_06B_k5", "method": "classic",
     "config": {"model": MODEL_PATHS["draft_06b"], "num_speculative_tokens": 5}},
    {"name": "Classic_17B_k5", "method": "classic",
     "config": {"model": MODEL_PATHS["draft_17b"], "num_speculative_tokens": 5}},
    # ↓ EAGLE3 三组都加了 "method": "eagle3"（必须）
    {"name": "EAGLE3_step3", "method": "eagle3",
     "config": {"method": "eagle3", "model": MODEL_PATHS["eagle3"], "num_speculative_tokens": 3}},

    # ---- 新增步长消融组 ----
    {"name": "Classic_06B_k3", "method": "classic",
     "config": {"model": MODEL_PATHS["draft_06b"], "num_speculative_tokens": 3}},
    {"name": "Classic_06B_k7", "method": "classic",
     "config": {"model": MODEL_PATHS["draft_06b"], "num_speculative_tokens": 7}},
    {"name": "Classic_17B_k3", "method": "classic",
     "config": {"model": MODEL_PATHS["draft_17b"], "num_speculative_tokens": 3}},
    {"name": "Classic_17B_k7", "method": "classic",
     "config": {"model": MODEL_PATHS["draft_17b"], "num_speculative_tokens": 7}},
    # ↓ EAGLE3 步长消融同样加 "method": "eagle3"
    {"name": "EAGLE3_step2", "method": "eagle3",
     "config": {"method": "eagle3", "model": MODEL_PATHS["eagle3"], "num_speculative_tokens": 2}},
    {"name": "EAGLE3_step4", "method": "eagle3",
     "config": {"method": "eagle3", "model": MODEL_PATHS["eagle3"], "num_speculative_tokens": 4}},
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
