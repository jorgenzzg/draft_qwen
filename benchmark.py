# ============================================================
# benchmark.py
# Qwen3-8B Speculative Decoding Benchmark
# vLLM 0.27.1
# ============================================================

import json
import logging
import time
from pathlib import Path

import pandas as pd
from vllm import LLM, SamplingParams
from vllm.v1.metrics.reader import Counter

from config import (
    ALPACA_PARQUET,
    CORE_METRICS,
    EXPERIMENTS,
    JSON_FILE,
    CSV_FILE,
    LOG_FILE,
    MAX_NEW_TOKENS,
    MODEL_PATHS,
    NUM_RUNS,
    NUM_SAMPLES,
    OUTPUT_DIR,
    SEED,
    TEMPERATURE,
    TOP_P,
)

# vLLM 0.27.1 离线 get_metrics() 返回的 Counter 名称不带 _total
SPEC_COUNTER_NAMES = {
    "num_drafts": "vllm:spec_decode_num_drafts",
    "num_draft_tokens": "vllm:spec_decode_num_draft_tokens",
    "num_accepted_tokens": "vllm:spec_decode_num_accepted_tokens",
}


def load_alpaca_prompts() -> list[str]:
    """读取固定前 500 条 Alpaca，拼接 instruction + input 作为 prompt。"""
    df = pd.read_parquet(ALPACA_PARQUET)
    if len(df) < NUM_SAMPLES:
        raise ValueError(
            f"Alpaca parquet 只有 {len(df)} 条，不足 {NUM_SAMPLES} 条"
        )
    df = df.iloc[:NUM_SAMPLES]

    prompts = []
    for _, row in df.iterrows():
        instruction = str(row.get("instruction", "")).strip()
        input_text = str(row.get("input", "")).strip()
        if input_text:
            prompts.append(f"{instruction}\n\n{input_text}")
        else:
            prompts.append(instruction)
    return prompts


def snapshot_spec_metrics(llm: LLM) -> dict:
    """
    在 generate 前后各调用一次，读取累积 Counter 的当前值。
    离线 API 的 Counter 名称不带 _total。
    """
    snap = {key: 0 for key in SPEC_COUNTER_NAMES}
    for metric in llm.get_metrics():
        if not isinstance(metric, Counter):
            continue
        for key, name in SPEC_COUNTER_NAMES.items():
            if metric.name == name:
                snap[key] = metric.value
    return snap


def compute_metrics(
    before: dict,
    after: dict,
    output_tokens: int,
    elapsed: float,
) -> dict:
    """
    用前后快照的差值计算本轮真实计数，
    并换算六个核心指标。
    """
    delta = {
        key: max(after[key] - before[key], 0)
        for key in SPEC_COUNTER_NAMES
    }

    num_drafts = delta["num_drafts"]
    num_draft_tokens = delta["num_draft_tokens"]
    num_accepted = delta["num_accepted_tokens"]

    acceptance_rate = (
        num_accepted / num_draft_tokens if num_draft_tokens > 0 else 0.0
    )
    # 平均接受长度 = 1 + 接受数 / 验证步数（惯例含 bonus token）
    mean_accept_length = (
        1.0 + num_accepted / num_drafts if num_drafts > 0 else 1.0
    )
    throughput = output_tokens / elapsed if elapsed > 0 else 0.0

    return {
        "num_drafts": num_drafts,
        "num_draft_tokens": num_draft_tokens,
        "num_accepted_tokens": num_accepted,
        "draft_acceptance_rate": acceptance_rate,
        "mean_acceptance_length": mean_accept_length,
        "output_throughput_tok_s": throughput,
        "_output_tokens": output_tokens,
        "_elapsed_s": elapsed,
    }


def build_llm(experiment: dict) -> LLM:
    kwargs = {
        "model": MODEL_PATHS["target"],
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.85,
        "seed": SEED,
        "trust_remote_code": True,
    }

    method = experiment["method"]
    if method is not None:
        model_key = experiment["model_key"]
        speculative_config = {
            "method": method,
            "model": MODEL_PATHS[model_key],
            "num_speculative_tokens": experiment["num_spec_tokens"],
        }
        kwargs["speculative_config"] = speculative_config

    return LLM(**kwargs)


def run_one_experiment(experiment: dict, prompts: list[str], logger) -> list[dict]:
    llm = build_llm(experiment)

    sampling_params = SamplingParams(
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=MAX_NEW_TOKENS,
        seed=SEED,
    )

    rows = []
    for run_idx in range(NUM_RUNS):
        before = snapshot_spec_metrics(llm)

        t0 = time.perf_counter()
        outputs = llm.generate(prompts, sampling_params)
        elapsed = time.perf_counter() - t0

        after = snapshot_spec_metrics(llm)
        output_tokens = sum(
            len(output.outputs[0].token_ids) for output in outputs
        )

        metrics = compute_metrics(before, after, output_tokens, elapsed)

        row = {
            "experiment": experiment["name"],
            "run": run_idx + 1,
            **{key: metrics[key] for key in CORE_METRICS},
            "output_tokens": metrics["_output_tokens"],
            "elapsed_s": metrics["_elapsed_s"],
        }
        rows.append(row)

        logger.info(
            "%s run %d | num_drafts=%d num_draft_tokens=%d "
            "num_accepted_tokens=%d acceptance_rate=%.4f "
            "mean_accept_length=%.4f throughput=%.2f tok/s",
            experiment["name"],
            run_idx + 1,
            row["num_drafts"],
            row["num_draft_tokens"],
            row["num_accepted_tokens"],
            row["draft_acceptance_rate"],
            row["mean_acceptance_length"],
            row["output_throughput_tok_s"],
        )

    return rows


def main():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        filename=LOG_FILE,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        encoding="utf-8",
    )
    logger = logging.getLogger(__name__)

    prompts = load_alpaca_prompts()
    logger.info("Loaded %d fixed Alpaca prompts", len(prompts))

    all_rows = []
    for experiment in EXPERIMENTS:
        logger.info(
            "Starting experiment: %s (method=%s, num_spec_tokens=%s)",
            experiment["name"],
            experiment["method"],
            experiment["num_spec_tokens"],
        )
        rows = run_one_experiment(experiment, prompts, logger)
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    df.to_csv(CSV_FILE, index=False)
    df.to_json(JSON_FILE, orient="records", indent=2, force_ascii=False)

    logger.info("Saved CSV to %s", CSV_FILE)
    logger.info("Saved JSON to %s", JSON_FILE)
    print(f"Saved CSV to {CSV_FILE}")
    print(f"Saved JSON to {JSON_FILE}")


if __name__ == "__main__":
    main()
