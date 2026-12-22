# ============================================================
# benchmark.py  (fixed for vLLM 0.27.1)
# ============================================================

# CUDA_ROOT=/opt/cuda/cuda-13.0
# export PATH="$CUDA_ROOT/bin:$PATH"
# export LD_LIBRARY_PATH="$CUDA_ROOT/lib64"

import os, json, time, re, logging, importlib
import pandas as pd
import numpy as np

from config import *

# ---- vLLM ----
from vllm import LLM, SamplingParams

# ---- GPU ----
try:
    import pynvml
    PYNVML_OK = True
except ImportError:
    PYNVML_OK = False

# ============================================================
# Logging
# ============================================================
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "benchmark.log")),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================================
# GPU Monitor
# ============================================================
class GPUMonitor:
    def __init__(self, dev=0, enabled=True):
        self.dev = dev
        self.enabled = enabled and PYNVML_OK
        self.handle = None
        self.max_mem = 0
        if self.enabled:
            try:
                pynvml.nvmlInit()
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(dev)
            except Exception as e:
                logger.warning(f"GPU monitor init failed: {e}")
                self.enabled = False

    def sample(self):
        if self.enabled and self.handle:
            info = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            gb = info.used / 1024**3
            if gb > self.max_mem:
                self.max_mem = gb

    def reset(self):
        self.max_mem = 0

    def get_max(self):
        return self.max_mem

# ============================================================
# Dataset
# ============================================================
def load_prompts(path, n, seed):
    df = pd.read_parquet(path)
    df = df.sample(n=min(len(df), n), random_state=seed).reset_index(drop=True)
    prompts = []
    for _, row in df.iterrows():
        inst = row.get('instruction', '')
        inp = row.get('input', '')
        if inp:
            prompts.append(f"Instruction: {inst}\nInput: {inp}\nResponse:")
        else:
            prompts.append(f"Instruction: {inst}\nResponse:")
    logger.info(f"Loaded {len(prompts)} prompts")
    return prompts

# ============================================================
# Metrics helpers
# ============================================================
def extract_tpot_ms(outputs, debug=False):
    """
    根据 vLLM 0.27.1 的 RequestStateStats 计算 per-request TPOT。

    使用字段：
        first_token_ts
        last_token_ts
        num_generation_tokens

    TPOT 定义：
        (last_token_ts - first_token_ts)
        / (num_generation_tokens - 1)
    """

    tpot_list = []

    reasons = {
        "no_metrics": 0,
        "no_outputs": 0,
        "missing_timestamps": 0,
        "invalid_token_count": 0,
        "invalid_timestamp": 0,
    }

    for i, out in enumerate(outputs):
        metrics = getattr(out, "metrics", None)

        if metrics is None:
            reasons["no_metrics"] += 1
            continue

        output_list = getattr(out, "outputs", None)

        if not output_list:
            reasons["no_outputs"] += 1
            continue

        # vLLM 0.27.1 RequestStateStats 字段
        first_ts = getattr(metrics, "first_token_ts", None)
        last_ts = getattr(metrics, "last_token_ts", None)

        # 优先使用 vLLM 统计的生成 token 数
        n_tok = getattr(metrics, "num_generation_tokens", None)

        # 如果字段不可用，再从输出 token_ids 获取
        if n_tok is None:
            token_ids = getattr(output_list[0], "token_ids", None)
            n_tok = len(token_ids) if token_ids is not None else 0

        try:
            n_tok = int(n_tok)
        except (TypeError, ValueError):
            n_tok = 0

        if first_ts is None or last_ts is None:
            reasons["missing_timestamps"] += 1
            continue

        try:
            first_ts = float(first_ts)
            last_ts = float(last_ts)
        except (TypeError, ValueError):
            reasons["invalid_timestamp"] += 1
            continue

        # n 个 token 之间有 n-1 个 token 间隔
        if n_tok <= 1 or last_ts < first_ts:
            reasons["invalid_token_count"] += 1
            continue

        tpot_ms = (
            (last_ts - first_ts)
            / (n_tok - 1)
            * 1000.0
        )

        if tpot_ms >= 0:
            tpot_list.append(tpot_ms)

        if debug:
            logger.info(
                "Output %d TPOT: first_ts=%.6f, last_ts=%.6f, "
                "num_tokens=%d, TPOT=%.3f ms",
                i,
                first_ts,
                last_ts,
                n_tok,
                tpot_ms,
            )

    if debug:
        logger.info(
            "TPOT extraction: valid=%d, reasons=%s",
            len(tpot_list),
            reasons,
        )

    if not tpot_list:
        return None

    return sum(tpot_list) / len(tpot_list)

def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0

def parse_spec_metrics(metrics_obj):
    values = {
        "vllm:spec_decode_num_drafts": 0.0,
        "vllm:spec_decode_num_draft_tokens": 0.0,
        "vllm:spec_decode_num_accepted_tokens": 0.0,
    }
    if isinstance(metrics_obj, (list, tuple, set)):
        for metric in metrics_obj:
            name = str(getattr(metric, "name", ""))
            if name in values:
                values[name] += _to_float(getattr(metric, "value", 0.0))
    elif isinstance(metrics_obj, dict):
        for key, value in metrics_obj.items():
            key = str(key)
            if key in values:
                values[key] += _to_float(value)
    return (
        values["vllm:spec_decode_num_drafts"],
        values["vllm:spec_decode_num_draft_tokens"],
        values["vllm:spec_decode_num_accepted_tokens"],
    )

# ============================================================
# Experiment
# ============================================================
def run_experiment(exp, prompts, gpu_mon):
    name = exp['name']
    method = exp['method']
    spec = exp.get('config')
    logger.info(f"\n{'='*60}\nExperiment: {name}\n{'='*60}")

    # Build LLM
    kwargs = {"model": MODEL_PATHS['target'], **VLLM_CONFIG}
    if spec:
        kwargs['speculative_config'] = spec
    llm = LLM(**kwargs)
    sp = SamplingParams(temperature=TEMPERATURE, max_tokens=MAX_NEW_TOKENS, ignore_eos=IGNORE_EOS)

    # Warmup
    for _ in range(WARMUP_ROUNDS):
        llm.generate(prompts[:4], sp)
    # Discard warmup metrics
    llm.get_metrics()

    # Test rounds
    round_results = []
    for rnd in range(TEST_ROUNDS):
        gpu_mon.reset()
        gpu_mon.sample()
        # 本轮开始前的累计 speculative 指标
        spec_before_raw = llm.get_metrics()
        spec_before = parse_spec_metrics(spec_before_raw)
        logger.info(
            "Spec metrics before round %d: drafts=%.0f, draft_tokens=%.0f, accepted_tokens=%.0f",
            rnd + 1,
            *spec_before,
        )
        t0 = time.time()
        outputs = llm.generate(prompts, sp)
        elapsed = time.time() - t0
        # 本轮结束后的累计 speculative 指标
        spec_after_raw = llm.get_metrics()
        spec_after = parse_spec_metrics(spec_after_raw)
        logger.info(
            "Spec metrics after round %d: drafts=%.0f, draft_tokens=%.0f, accepted_tokens=%.0f",
            rnd + 1,
            *spec_after,
        )
        gpu_mon.sample()
        gpu_mem = gpu_mon.get_max()

        # # TPOT
        # tpot = extract_tpot_ms(outputs)
        # if tpot is None:
        #     # Fallback estimation using total output tokens / elapsed
        #     total_tok = sum(len(o.outputs[0].token_ids) for o in outputs if o.outputs)
        #     tpot = (elapsed / total_tok * 1000) if total_tok > 0 else None
        #     if tpot:
        #         logger.warning(f"Round {rnd+1}: TPOT estimated from batch totals (timestamps unavailable)")

        # # Output TPS
        # total_tok = sum(len(o.outputs[0].token_ids) for o in outputs if o.outputs)
        # out_tps = total_tok / elapsed if elapsed > 0 else 0
        # ========================================================
        # Output token count
        # ========================================================
        total_tok = sum(
            len(o.outputs[0].token_ids)
            for o in outputs
            if o.outputs
        )

        # ========================================================
        # Strict TPOT
        # ========================================================
        tpot = extract_tpot_ms(outputs)

        # ========================================================
        # Batch-average token latency
        # ========================================================
        # 这不是严格 TPOT，仅作为没有时间戳时的参考指标
        batch_avg_token_latency = (
            elapsed / total_tok * 1000.0
            if elapsed > 0 and total_tok > 0
            else None
        )

        if tpot is not None:
            tpot_source = "per_request_timestamp"
        else:
            tpot_source = "unavailable"

            if batch_avg_token_latency is not None:
                logger.warning(
                    f"Round {rnd + 1}: strict TPOT unavailable; "
                    "recording batch-average token latency separately"
                )

        # ========================================================
        # Output TPS
        # ========================================================
        out_tps = (
            total_tok / elapsed
            if elapsed > 0
            else None
        )

        # Speculative metrics (delta after this round)
        #nd, ndt, na = parse_spec_metrics(llm.get_metrics())
        # 计算本轮 delta
        nd = spec_after[0] - spec_before[0]
        ndt = spec_after[1] - spec_before[1]
        na = spec_after[2] - spec_before[2]

        if nd < 0 or ndt < 0 or na < 0:
            logger.warning(
                "Speculative counters decreased: before=%s, after=%s",
                spec_before,
                spec_after,
            )
            nd = max(0.0, nd)
            ndt = max(0.0, ndt)
            na = max(0.0, na)

        acc_rate = na / ndt * 100.0 if ndt > 0 else None
        acc_len = 1.0 + na / nd if nd > 0 else None

        logger.info(
            "Round %d speculative delta: drafts=%.0f, draft_tokens=%.0f, accepted_tokens=%.0f, acceptance_rate=%.3f%%, acceptance_length=%.3f",
            rnd + 1,
            nd,
            ndt,
            na,
            acc_rate if acc_rate is not None else float("nan"),
            acc_len if acc_len is not None else float("nan"),
        )

        # round_results.append({
        #     'round': rnd+1,
        #     'TPOT_ms': tpot,
        #     'Output_TPS': out_tps,
        #     'Acceptance_Rate_percent': acc_rate,
        #     'Acceptance_Length': acc_len,
        #     'GPU_Memory_GB': gpu_mem,
        # })
        round_results.append({
            "round": rnd + 1,

            # 严格 TPOT；时间戳不可用时为 None
            "TPOT_ms": tpot,
            "TPOT_source": tpot_source,

            # elapsed / total_tok，单独保存
            "Batch_Avg_Token_Latency_ms": batch_avg_token_latency,

            "Output_TPS": out_tps,
            "Acceptance_Rate_percent": acc_rate,
            "Acceptance_Length": acc_len,
            "GPU_Memory_GB": gpu_mem,
        })
        #logger.info(f"Round {rnd+1}: TPOT={tpot:.1f}ms, TPS={out_tps:.1f}, AccRate={acc_rate:.1f}%, AccLen={acc_len:.2f}, Mem={gpu_mem:.2f}GB")
        # logger.info(
        #     f"Round {rnd+1}: "
        #     f"TPOT={fmt_metric(tpot, 1)}ms, "
        #     f"TPS={fmt_metric(out_tps, 1)}, "
        #     f"AccRate={fmt_metric(acc_rate, 1)}%, "
        #     f"AccLen={fmt_metric(acc_len, 2)}, "
        #     f"Mem={fmt_metric(gpu_mem, 2)}GB"
        # )
        logger.info(
            f"Round {rnd + 1}: "
            f"TPOT={fmt_metric(tpot, 1)}ms, "
            f"BatchAvgToken={fmt_metric(batch_avg_token_latency, 1)}ms, "
            f"TPS={fmt_metric(out_tps, 1)}, "
            f"AccRate={fmt_metric(acc_rate, 1)}%, "
            f"AccLen={fmt_metric(acc_len, 2)}, "
            f"Mem={fmt_metric(gpu_mem, 2)}GB"
        )

    # Averages
    # Averages
    avg = {}

    metric_keys = [
        "TPOT_ms",
        "Batch_Avg_Token_Latency_ms",
        "Output_TPS",
        "Acceptance_Rate_percent",
        "Acceptance_Length",
        "GPU_Memory_GB",
    ]

    for key in metric_keys:
        vals = [
            r.get(key)
            for r in round_results
            if r.get(key) is not None
        ]

        avg[key] = sum(vals) / len(vals) if vals else None
    # avg = {}
    # for key in ['TPOT_ms', 'Output_TPS', 'Acceptance_Rate_percent', 'Acceptance_Length', 'GPU_Memory_GB']:
    #     vals = [r[key] for r in round_results if r[key] is not None]
    #     avg[key] = sum(vals)/len(vals) if vals else None

    # Cleanup
    del llm
    import torch
    torch.cuda.empty_cache()

    return {'name': name, 'method': method, 'rounds': round_results, 'avg': avg}

def fmt_metric(value, digits=2, default="N/A"):
    """安全格式化可能为 None 的数值。"""
    if value is None:
        return default

    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return default

# ============================================================
# Main
# ============================================================
def main():
    logger.info(f"vLLM {importlib.import_module('vllm').__version__}")
    prompts = load_prompts(DATASET_PATH, MAX_SAMPLES, RANDOM_SEED)
    gpu_mon = GPUMonitor(GPU_DEVICE_INDEX, ENABLE_GPU_MONITOR)

    all_results = []
    baseline_tpot = None
    for exp in EXPERIMENTS:
        res = run_experiment(exp, prompts, gpu_mon)
        all_results.append(res)
        if exp['method'] == 'baseline' and res['avg']['TPOT_ms']:
            baseline_tpot = res['avg']['TPOT_ms']

    # Build summary
    rows = []
    for res in all_results:
        row = {'Experiment': res['name'], 'Method': res['method']}
        for f in METRIC_FIELDS:
            if f == 'TPOT_Speedup':
                if baseline_tpot and res['avg']['TPOT_ms']:
                    row[f] = round(baseline_tpot / res['avg']['TPOT_ms'], 3)
                elif res['method'] == 'baseline':
                    row[f] = 1.00
                else:
                    row[f] = None
            else:
                row[f] = res['avg'].get(f)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULT_DIR, 'summary.csv'), index=False)
    with open(os.path.join(RESULT_DIR, 'results.json'), 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"\n{df.to_string(index=False)}")

if __name__ == '__main__':
    main()
