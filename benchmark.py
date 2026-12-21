
# benchmark.py

import os
import gc
import csv
import json
import time
import torch

from vllm import LLM, SamplingParams

from config import (
    MODEL_PATHS,
    VLLM_CONFIG,
    SPECULATIVE_CONFIGS,
    MAX_NEW_TOKENS,
    TEMPERATURE,
    TOP_P,
    WARMUP_ROUNDS,
    TEST_ROUNDS,
    RESULT_DIR,
)


# ==========================================
# 1. 测试数据
# ==========================================

PROMPTS = [
    "Explain the architecture of Transformer models.",
    "What is speculative decoding in large language models?",
    "Explain how GPU memory management works.",
    "Describe the differences between CNN and Transformer.",
    "What are the advantages of distributed computing?",
    "Explain the attention mechanism in detail.",
    "How does KV Cache accelerate LLM inference?",
    "Describe the architecture of an LLM inference engine.",
    "What is the difference between prefill and decode?",
    "Explain how CUDA kernels improve GPU performance.",
    "What are the main challenges of LLM deployment?",
    "Explain the principle of autoregressive generation.",
]


# ==========================================
# 2. 检查模型路径
# ==========================================

def check_models():

    for name, path in MODEL_PATHS.items():

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Model not found: {name} -> {path}"
            )

        if not os.path.isfile(
            os.path.join(path, "config.json")
        ):
            raise FileNotFoundError(
                f"config.json missing: {path}"
            )

        print(f"[OK] {name}: {path}")


# ==========================================
# 3. GPU 信息
# ==========================================

def get_gpu_memory():

    if not torch.cuda.is_available():
        return None

    torch.cuda.synchronize()

    return {
        "allocated_gb": round(
            torch.cuda.memory_allocated() / 1024**3, 3
        ),

        "reserved_gb": round(
            torch.cuda.memory_reserved() / 1024**3, 3
        ),

        "peak_allocated_gb": round(
            torch.cuda.max_memory_allocated() / 1024**3, 3
        ),
    }


# ==========================================
# 4. 加载模型
# ==========================================

def load_llm(speculative_config):

    kwargs = VLLM_CONFIG.copy()

    kwargs["model"] = MODEL_PATHS["target"]

    if speculative_config is not None:
        kwargs["speculative_config"] = speculative_config

    print("\nLoading Target Model...")
    print("Speculative Config:", speculative_config)

    start = time.perf_counter()

    llm = LLM(**kwargs)

    load_time = time.perf_counter() - start

    print(f"Model loading time: {load_time:.2f}s")

    return llm, load_time


# ==========================================
# 5. 执行一次 Benchmark
# ==========================================

def run_benchmark(llm, prompts):

    sampling_params = SamplingParams(
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=MAX_NEW_TOKENS,

        # 固定生成长度，避免 EOS 提前结束
        ignore_eos=True,

        seed=42,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    start = time.perf_counter()

    outputs = llm.generate(
        prompts,
        sampling_params,
        use_tqdm=True,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    end = time.perf_counter()

    elapsed = end - start

    # 统计 Token 数量
    total_output_tokens = 0
    total_prompt_tokens = 0

    for output in outputs:

        total_prompt_tokens += len(
            output.prompt_token_ids
        )

        total_output_tokens += len(
            output.outputs[0].token_ids
        )

    num_requests = len(outputs)

    output_throughput = (
        total_output_tokens / elapsed
    )

    request_throughput = (
        num_requests / elapsed
    )

    avg_output_tokens = (
        total_output_tokens / num_requests
    )

    avg_request_time = (
        elapsed / num_requests
    )

    tpot_approx = (
        elapsed * 1000 / total_output_tokens
    )

    gpu_memory = get_gpu_memory()

    result = {
        "elapsed_seconds": round(elapsed, 4),

        "num_requests": num_requests,

        "total_prompt_tokens": total_prompt_tokens,

        "total_output_tokens": total_output_tokens,

        "avg_output_tokens": round(
            avg_output_tokens, 2
        ),

        "output_throughput": round(
            output_throughput, 2
        ),

        "request_throughput": round(
            request_throughput, 4
        ),

        "batch_time_per_request_ms": round(
            avg_request_time * 1000, 2
        ),

        "tpot_approx_ms": round(
            tpot_approx, 4
        ),

        "gpu_memory": gpu_memory,
    }

    return result


# ==========================================
# 6. 单组实验
# ==========================================

def run_experiment(name, speculative_config):

    print("\n" + "=" * 60)
    print(f"Starting Experiment: {name}")
    print("=" * 60)

    # 清理 GPU
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    llm, load_time = load_llm(
        speculative_config
    )

    # Warmup
    print("\nWarmup...")

    for i in range(WARMUP_ROUNDS):

        run_benchmark(
            llm,
            PROMPTS[:2]
        )

    # 正式实验
    round_results = []

    for i in range(TEST_ROUNDS):

        print(
            f"\nExperiment {name}: "
            f"Round {i + 1}/{TEST_ROUNDS}"
        )

        result = run_benchmark(
            llm,
            PROMPTS
        )

        result["experiment"] = name
        result["round"] = i + 1
        result["model_load_time"] = round(
            load_time, 3
        )

        round_results.append(result)

        print(json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        ))

    # 释放模型
    del llm

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    return round_results


# ==========================================
# 7. 结果保存
# ==========================================

def save_results(all_results):

    os.makedirs(
        RESULT_DIR,
        exist_ok=True
    )

    json_path = os.path.join(
        RESULT_DIR,
        "results.json"
    )

    csv_path = os.path.join(
        RESULT_DIR,
        "results.csv"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            all_results,
            f,
            indent=4,
            ensure_ascii=False
        )

    # CSV 主要保存标量指标
    csv_fields = [
        "experiment",
        "round",
        "elapsed_seconds",
        "num_requests",
        "total_prompt_tokens",
        "total_output_tokens",
        "avg_output_tokens",
        "output_throughput",
        "request_throughput",
        "batch_time_per_request_ms",
        "tpot_approx_ms",
        "model_load_time",
    ]

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=csv_fields
        )

        writer.writeheader()

        for result in all_results:

            writer.writerow({
                key: result.get(key)
                for key in csv_fields
            })

    print("\nResults saved:")
    print(json_path)
    print(csv_path)


# ==========================================
# 8. 主程序
# ==========================================

def main():

    check_models()

    experiments = [
        ("Baseline", None),

        (
            "Test_A_Classic_06B",
            SPECULATIVE_CONFIGS["classic_06b"]
        ),

        (
            "Test_B_Classic_17B",
            SPECULATIVE_CONFIGS["classic_17b"]
        ),

        (
            "Test_C_EAGLE3",
            SPECULATIVE_CONFIGS["eagle3"]
        ),
    ]

    all_results = []

    for name, config in experiments:

        results = run_experiment(
            name,
            config
        )

        all_results.extend(results)

        save_results(all_results)

    print("\nAll experiments completed!")


if __name__ == "__main__":
    main()
