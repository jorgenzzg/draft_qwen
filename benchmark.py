
# ============================================================
# Qwen3-8B Speculative Decoding Benchmark
# Part 1: Imports and Configuration
# ============================================================

import os
import gc
import csv
import json
import time
import random
import threading
import statistics
import traceback

import pandas as pd
import torch

from vllm import LLM, SamplingParams

from config import (
    MODEL_PATHS,
    VLLM_CONFIG,
    SPECULATIVE_CONFIGS,
    MAX_NEW_TOKENS,
    WARMUP_ROUNDS,
    TEST_ROUNDS,
    RESULT_DIR,
)


# ============================================================
# 1. Experiment Settings
# ============================================================

DATASET_PATH = "./Alpaca.parquet"

MAX_SAMPLES = 300

RANDOM_SEED = 42

GPU_SAMPLE_INTERVAL = 0.2

ENABLE_GPU_MONITOR = True


# ============================================================
# 2. Create Directories
# ============================================================

os.makedirs(RESULT_DIR, exist_ok=True)

os.makedirs("./logs", exist_ok=True)


# ============================================================
# 3. Four Experiments
# ============================================================

EXPERIMENTS = [

    {
        "name": "Baseline",
        "method": "baseline",
        "config": None,
    },

    {
        "name": "Classic_06B",
        "method": "draft_model",
        "config": SPECULATIVE_CONFIGS["classic_06b"],
    },

    {
        "name": "Classic_17B",
        "method": "draft_model",
        "config": SPECULATIVE_CONFIGS["classic_17b"],
    },

    {
        "name": "EAGLE3",
        "method": "eagle3",
        "config": SPECULATIVE_CONFIGS["eagle3"],
    },

]


# ============================================================
# 4. Logging Function
# ============================================================

def log(message, experiment=None):

    timestamp = time.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    output = f"[{timestamp}] {message}"

    print(output, flush=True)

    if experiment:

        log_path = os.path.join(
            "./logs",
            f"{experiment}.log"
        )

        with open(
            log_path,
            "a",
            encoding="utf-8"
        ) as f:

            f.write(output + "\n")


# ============================================================
# 5. Check Local Models
# ============================================================

def check_models():

    log("Checking local models...")

    required_models = [
        "target",
        "draft_06b",
        "draft_17b",
        "eagle3",
    ]

    for key in required_models:

        if key not in MODEL_PATHS:

            raise KeyError(
                f"MODEL_PATHS missing: {key}"
            )

        path = MODEL_PATHS[key]

        if not os.path.isdir(path):

            raise FileNotFoundError(
                f"Model directory not found: {path}"
            )

        config_path = os.path.join(
            path,
            "config.json"
        )

        if not os.path.isfile(config_path):

            raise FileNotFoundError(
                f"Missing config.json: {path}"
            )

        log(f"[OK] {key}: {path}")

    log("All model directories checked.")


# ============================================================
# End of Part 1
# ============================================================

# ============================================================
# Part 2: Dataset Loading and GPU Monitoring
# ============================================================


# ============================================================
# 6. Load Alpaca Dataset
# ============================================================

def load_alpaca_dataset():

    log("Loading Alpaca dataset...")

    if not os.path.isfile(DATASET_PATH):

        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_parquet(DATASET_PATH)

    log(f"Dataset rows: {len(df)}")

    log(
        f"Dataset columns: {df.columns.tolist()}"
    )

    if "instruction" not in df.columns:

        raise ValueError(
            "Dataset must contain instruction column."
        )

    random.seed(RANDOM_SEED)

    indices = list(range(len(df)))

    random.shuffle(indices)

    prompts = []

    for index in indices:

        row = df.iloc[index]

        instruction = row.get(
            "instruction",
            ""
        )

        extra_input = row.get(
            "input",
            ""
        )

        if pd.isna(instruction):
            continue

        instruction = str(
            instruction
        ).strip()

        if not instruction:
            continue

        if pd.isna(extra_input):
            extra_input = ""
        else:
            extra_input = str(
                extra_input
            ).strip()

        if extra_input:

            prompt = (
                instruction
                + "\n\nInput:\n"
                + extra_input
            )

        else:

            prompt = instruction

        prompts.append(prompt)

        if len(prompts) >= MAX_SAMPLES:

            break

    if not prompts:

        raise ValueError(
            "No valid prompts found in dataset."
        )

    log(
        f"Successfully loaded {len(prompts)} prompts."
    )

    return prompts


# ============================================================
# 7. GPU Monitoring Class
# ============================================================

class GPUMonitor:

    def __init__(self):

        self.running = False

        self.thread = None

        self.memory_samples = []

        self.util_samples = []

        self.handles = []

        self.nvml = None

    # --------------------------------------------------------
    # Start GPU monitoring
    # --------------------------------------------------------

    def start(self):

        if not ENABLE_GPU_MONITOR:

            return

        try:

            import pynvml

            self.nvml = pynvml

            pynvml.nvmlInit()

            device_count = (
                pynvml.nvmlDeviceGetCount()
            )

            for i in range(device_count):

                handle = (
                    pynvml.nvmlDeviceGetHandleByIndex(i)
                )

                self.handles.append(handle)

            self.running = True

            self.thread = threading.Thread(
                target=self.monitor,
                daemon=True
            )

            self.thread.start()

            log("GPU monitoring started.")

        except Exception as e:

            log(
                f"GPU monitoring unavailable: {e}"
            )

            self.nvml = None

    # --------------------------------------------------------
    # Monitoring loop
    # --------------------------------------------------------

    def monitor(self):

        while self.running:

            for handle in self.handles:

                try:

                    memory = (
                        self.nvml.nvmlDeviceGetMemoryInfo(
                            handle
                        )
                    )

                    utilization = (
                        self.nvml.nvmlDeviceGetUtilizationRates(
                            handle
                        )
                    )

                    memory_gb = (
                        memory.used / (1024 ** 3)
                    )

                    gpu_util = utilization.gpu

                    self.memory_samples.append(
                        memory_gb
                    )

                    self.util_samples.append(
                        gpu_util
                    )

                except Exception:

                    pass

            time.sleep(
                GPU_SAMPLE_INTERVAL
            )

    # --------------------------------------------------------
    # Stop monitoring and return metrics
    # --------------------------------------------------------

    def stop(self):

        if self.nvml is None:

            return {}

        self.running = False

        if self.thread is not None:

            self.thread.join(
                timeout=2
            )

        result = {}

        if self.memory_samples:

            result["gpu_memory_peak_gb"] = round(
                max(self.memory_samples),
                3
            )

            result["gpu_memory_avg_gb"] = round(
                statistics.mean(
                    self.memory_samples
                ),
                3
            )

        if self.util_samples:

            result["gpu_utilization_avg_percent"] = round(
                statistics.mean(
                    self.util_samples
                ),
                2
            )

            result["gpu_utilization_peak_percent"] = (
                max(self.util_samples)
            )

        try:

            self.nvml.nvmlShutdown()

        except Exception:

            pass

        return result


# ============================================================
# End of Part 2
# ============================================================

# ============================================================
# Part 3: Model Loading and Inference
# ============================================================


# ============================================================
# 8. Load Target Model and Speculative Configuration
# ============================================================

def load_model(experiment):

    name = experiment["name"]

    kwargs = VLLM_CONFIG.copy()

    # Target model
    kwargs["model"] = MODEL_PATHS["target"]

    kwargs["seed"] = RANDOM_SEED

    # Enable speculative decoding
    if experiment["config"] is not None:

        kwargs["speculative_config"] = (
            experiment["config"]
        )

    log(
        f"Loading experiment: {name}",
        name
    )

    log(
        f"Target model: {MODEL_PATHS['target']}",
        name
    )

    if experiment["config"] is not None:

        log(
            f"Speculative config: {experiment['config']}",
            name
        )

    start_time = time.perf_counter()

    llm = LLM(**kwargs)

    load_time = (
        time.perf_counter() - start_time
    )

    log(
        f"Model loaded in {load_time:.2f} seconds",
        name
    )

    return llm, load_time


# ============================================================
# 9. Format Alpaca Prompts
# ============================================================

def format_prompts(llm, raw_prompts):

    tokenizer = llm.get_tokenizer()

    formatted_prompts = []

    for content in raw_prompts:

        messages = [
            {
                "role": "user",
                "content": content,
            }
        ]

        try:

            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )

        except TypeError:

            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        formatted_prompts.append(prompt)

    return formatted_prompts


# ============================================================
# 10. Sampling Parameters
# ============================================================

def get_sampling_params():

    sampling_params = SamplingParams(

        temperature=0.0,

        max_tokens=MAX_NEW_TOKENS,

        ignore_eos=True,

        seed=RANDOM_SEED,

    )

    return sampling_params


# ============================================================
# 11. Run One Inference Round
# ============================================================

def run_one_round(
    llm,
    prompts,
    experiment_name,
    round_id
):

    log(
        f"Starting round {round_id}",
        experiment_name
    )

    sampling_params = get_sampling_params()

    # Start GPU monitoring
    gpu_monitor = GPUMonitor()

    gpu_monitor.start()

    # Synchronize GPU before timing
    if torch.cuda.is_available():

        torch.cuda.synchronize()

    start_time = time.perf_counter()

    # Run batch inference
    outputs = llm.generate(
        prompts,
        sampling_params,
        use_tqdm=True,
    )

    # Synchronize GPU after inference
    if torch.cuda.is_available():

        torch.cuda.synchronize()

    end_time = time.perf_counter()

    elapsed_time = (
        end_time - start_time
    )

    # Stop GPU monitoring
    gpu_metrics = gpu_monitor.stop()

    # --------------------------------------------------------
    # Calculate token statistics
    # --------------------------------------------------------

    total_input_tokens = 0

    total_output_tokens = 0

    for request in outputs:

        total_input_tokens += len(
            request.prompt_token_ids
        )

        if request.outputs:

            total_output_tokens += len(
                request.outputs[0].token_ids
            )

    request_count = len(outputs)

    # --------------------------------------------------------
    # Output TPS
    # --------------------------------------------------------

    output_tps = (

        total_output_tokens / elapsed_time

        if elapsed_time > 0

        else 0

    )

    # --------------------------------------------------------
    # Request TPS
    # --------------------------------------------------------

    request_tps = (

        request_count / elapsed_time

        if elapsed_time > 0

        else 0

    )

    # --------------------------------------------------------
    # Batch Amortized Token Time
    #
    # Important:
    # This is NOT strict request-level TPOT.
    # --------------------------------------------------------

    batch_token_time_ms = (

        elapsed_time * 1000 / total_output_tokens

        if total_output_tokens > 0

        else None

    )

    # --------------------------------------------------------
    # Result dictionary
    # --------------------------------------------------------

    result = {

        "experiment": experiment_name,

        "round": round_id,

        "request_count": request_count,

        "elapsed_seconds": round(
            elapsed_time,
            4
        ),

        "input_tokens": total_input_tokens,

        "output_tokens": total_output_tokens,

        "output_tps": round(
            output_tps,
            3
        ),

        "request_tps": round(
            request_tps,
            4
        ),

        "batch_amortized_token_time_ms": (

            round(
                batch_token_time_ms,
                4
            )

            if batch_token_time_ms is not None

            else None

        ),

        # Not measured by offline LLM.generate()
        "ttft_ms": None,

        "tpot_ms": None,

        "e2e_request_ms": None,

        "acceptance_rate_percent": None,

        "acceptance_length": None,

        **gpu_metrics,

    }

    log(
        json.dumps(
            result,
            ensure_ascii=False
        ),
        experiment_name
    )

    return result


# ============================================================
# 12. Run One Complete Experiment
# ============================================================

def run_experiment(
    experiment,
    raw_prompts
):

    name = experiment["name"]

    log(
        "=" * 60,
        name
    )

    log(
        f"Experiment: {name}",
        name
    )

    llm = None

    results = []

    try:

        # Clear previous resources
        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

        # Load model
        llm, load_time = load_model(
            experiment
        )

        # Format prompts
        prompts = format_prompts(
            llm,
            raw_prompts
        )

        # Calculate input token lengths
        tokenizer = llm.get_tokenizer()

        prompt_lengths = [

            len(
                tokenizer.encode(
                    prompt,
                    add_special_tokens=False
                )
            )

            for prompt in prompts

        ]

        log(
            f"Prompt count: {len(prompts)}",
            name
        )

        log(
            f"Average prompt length: "
            f"{statistics.mean(prompt_lengths):.2f} tokens",
            name
        )

        # ----------------------------------------------------
        # Warmup
        # ----------------------------------------------------

        log(
            "Starting warmup...",
            name
        )

        warmup_prompts = prompts[
            :min(4, len(prompts))
        ]

        for i in range(WARMUP_ROUNDS):

            run_one_round(

                llm,

                warmup_prompts,

                name + "_warmup",

                i + 1

            )

        # ----------------------------------------------------
        # Formal benchmark
        # ----------------------------------------------------

        log(
            "Starting formal benchmark...",
            name
        )

        for i in range(TEST_ROUNDS):

            result = run_one_round(

                llm,

                prompts,

                name,

                i + 1

            )

            result["model_load_time_seconds"] = round(
                load_time,
                3
            )

            result["prompt_count"] = len(
                prompts
            )

            result["avg_prompt_tokens"] = round(
                statistics.mean(prompt_lengths),
                2
            )

            results.append(result)

        log(
            f"Experiment {name} completed.",
            name
        )

        return results

    finally:

        # Release model resources
        if llm is not None:

            del llm

        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

            torch.cuda.synchronize()

        log(
            "Model resources released.",
            name
        )


# ============================================================
# End of Part 3
# ============================================================

# ============================================================
# Part 4: Experiment Statistics and Metrics
# ============================================================


# ============================================================
# 13. Calculate Mean
# ============================================================

def mean_metric(rows, key):

    values = [

        row[key]

        for row in rows

        if row.get(key) is not None

    ]

    if not values:

        return None

    return statistics.mean(values)


# ============================================================
# 14. Calculate Standard Deviation
# ============================================================

def std_metric(rows, key):

    values = [

        row[key]

        for row in rows

        if row.get(key) is not None

    ]

    if len(values) < 2:

        return None

    return statistics.stdev(values)


# ============================================================
# 15. Calculate Maximum
# ============================================================

def max_metric(rows, key):

    values = [

        row[key]

        for row in rows

        if row.get(key) is not None

    ]

    if not values:

        return None

    return max(values)


# ============================================================
# 16. Generate Experiment Summary
# ============================================================

def summarize(all_results):

    summary = {}

    for name, rows in all_results.items():

        summary[name] = {

            # Output TPS
            "Output_TPS": mean_metric(
                rows,
                "output_tps"
            ),

            "Output_TPS_Std": std_metric(
                rows,
                "output_tps"
            ),

            # Request TPS
            "Request_TPS": mean_metric(
                rows,
                "request_tps"
            ),

            # Batch Amortized Token Time
            "Batch_Amortized_Token_Time_ms": mean_metric(
                rows,
                "batch_amortized_token_time_ms"
            ),

            # GPU Memory
            "GPU_Memory_GB": max_metric(
                rows,
                "gpu_memory_peak_gb"
            ),

            # GPU Utilization
            "GPU_Utilization_Percent": mean_metric(
                rows,
                "gpu_utilization_avg_percent"
            ),

            # Not collected yet
            "TTFT_ms": None,

            "TPOT_ms": None,

            "E2E_ms": None,

            "Acceptance_Rate_Percent": None,

            "Acceptance_Length": None,

            "Throughput_Speedup": None,

            "TPOT_Speedup": None,

            "E2E_Speedup": None,

        }

    # ========================================================
    # 17. Calculate Throughput Speedup
    # ========================================================

    baseline_tps = summary.get(
        "Baseline",
        {}
    ).get(
        "Output_TPS"
    )

    if baseline_tps and baseline_tps > 0:

        for name in summary:

            current_tps = summary[name][
                "Output_TPS"
            ]

            if current_tps is not None:

                summary[name][
                    "Throughput_Speedup"
                ] = round(
                    current_tps / baseline_tps,
                    4
                )

    return summary


# ============================================================
# 18. Print Experiment Comparison
# ============================================================

def print_summary(summary):

    print("\n")

    print("=" * 110)

    print(
        "QWEN3-8B SPECULATIVE DECODING BENCHMARK"
    )

    print("=" * 110)

    header = (

        f"{'Experiment':<20}"

        f"{'Output TPS':>15}"

        f"{'Request TPS':>15}"

        f"{'GPU Memory':>15}"

        f"{'GPU Util':>15}"

        f"{'Speedup':>15}"

    )

    print(header)

    print("-" * 110)

    for name, data in summary.items():

        tps = data["Output_TPS"]

        request_tps = data["Request_TPS"]

        memory = data["GPU_Memory_GB"]

        utilization = data[
            "GPU_Utilization_Percent"
        ]

        speedup = data[
            "Throughput_Speedup"
        ]

        print(

            f"{name:<20}"

            f"{str(round(tps, 2) if tps is not None else 'N/A'):>15}"

            f"{str(round(request_tps, 4) if request_tps is not None else 'N/A'):>15}"

            f"{str(round(memory, 2) if memory is not None else 'N/A'):>15}"

            f"{str(round(utilization, 2) if utilization is not None else 'N/A'):>15}"

            f"{str(round(speedup, 3) if speedup is not None else 'N/A'):>15}"

        )

    print("=" * 110)


# ============================================================
# End of Part 4
# =
# ============================================================
# Part 5: Save Results and Main
# ============================================================


# ============================================================
# 19. Save Results to JSON and CSV
# ============================================================

def save_results(all_results):

    summary = summarize(
        all_results
    )

    # --------------------------------------------------------
    # Save raw JSON
    # --------------------------------------------------------

    raw_json_path = os.path.join(
        RESULT_DIR,
        "results.json"
    )

    with open(
        raw_json_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            all_results,
            f,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # Save summary JSON
    # --------------------------------------------------------

    summary_json_path = os.path.join(
        RESULT_DIR,
        "summary.json"
    )

    with open(
        summary_json_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # Save raw CSV
    # --------------------------------------------------------

    raw_rows = []

    for rows in all_results.values():

        raw_rows.extend(rows)

    if raw_rows:

        raw_csv_path = os.path.join(
            RESULT_DIR,
            "results.csv"
        )

        with open(
            raw_csv_path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=list(
                    raw_rows[0].keys()
                )
            )

            writer.writeheader()

            writer.writerows(
                raw_rows
            )

    # --------------------------------------------------------
    # Save summary CSV
    # --------------------------------------------------------

    summary_csv_path = os.path.join(
        RESULT_DIR,
        "summary.csv"
    )

    fields = [

        "experiment",

        "Output_TPS",

        "Output_TPS_Std",

        "Request_TPS",

        "Batch_Amortized_Token_Time_ms",

        "GPU_Memory_GB",

        "GPU_Utilization_Percent",

        "TTFT_ms",

        "TPOT_ms",

        "E2E_ms",

        "Acceptance_Rate_Percent",

        "Acceptance_Length",

        "Throughput_Speedup",

        "TPOT_Speedup",

        "E2E_Speedup",

    ]

    with open(
        summary_csv_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()

        for name, values in summary.items():

            writer.writerow({

                "experiment": name,

                **values

            })

    log("Results saved successfully.")

    log(f"Raw CSV: {raw_csv_path}")

    log(f"Summary CSV: {summary_csv_path}")

    return summary


# ============================================================
# 20. Main Function
# ============================================================

def main():

    log("=" * 60)

    log("Qwen3-8B Speculative Decoding Benchmark")

    log("=" * 60)

    # Check model directories
    check_models()

    # Load dataset only once
    prompts = load_alpaca_dataset()

    log(
        f"Total prompts: {len(prompts)}"
    )

    all_results = {}

    # --------------------------------------------------------
    # Execute four experiments
    # --------------------------------------------------------

    for experiment in EXPERIMENTS:

        name = experiment["name"]

        log(
            f"Starting experiment: {name}"
        )

        try:

            results = run_experiment(
                experiment,
                prompts
            )

            all_results[name] = results

            # Save after each experiment
            save_results(
                all_results
            )

        except Exception:

            log(
                f"Experiment failed: {name}"
            )

            traceback.print_exc()

            # Save completed experiments
            save_results(
                all_results
            )

            raise

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    summary = save_results(
        all_results
    )

    print_summary(
        summary
    )

    log("=" * 60)

    log("All experiments completed successfully.")

    log("=" * 60)


# ============================================================
# 21. Program Entry
# ============================================================

if __name__ == "__main__":

    main()


# ============================================================
# End of benchmark.py
# ============================================================
===========================================================
