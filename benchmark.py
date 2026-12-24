# ============================================================
# benchmark.py  (fixed for vLLM 0.27.1)
# ===== 多维度显存统计 + 正文表/附录表分开导出 =====
# ===== 修订：日志捕获扩大 / KV统计多路径 / 使用率0~1统一 /
# =====        每轮重置峰值 / 附录增数据来源
# ============================================================

# CUDA_ROOT=/opt/cuda/cuda-13.0
# export PATH="$CUDA_ROOT/bin:$PATH"
# export LD_LIBRARY_PATH="$CUDA_ROOT/lib64"

import os, json, time, re, logging, importlib
import pandas as pd
import numpy as np
import torch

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
# ===== 修订1: vLLM 启动日志抓取器（正则锚定 + 扩大捕获范围）=====
# ============================================================
class VLLMLogCapture(logging.Handler):
    """
    捕获 vLLM 启动日志里的显存拆分数字：
        "Model weights took 10.23 GiB"
        "the rest of the memory reserved for KV Cache is 6.38GiB"
        "GPU KV cache size: 401226 tokens"
    注意：若这些日志由 vLLM 的 worker 子进程打印，父进程 handler 收不到，
    此时 weight_GB / kv_pool_GB 仍会是 None，需靠 block 估算 + torch 兜底。
    """
    def __init__(self):
        super().__init__(level=logging.INFO)
        self.weight_GB = None
        self.kv_pool_GB = None
        self.kv_cache_tokens = None
        self._pat_weight = re.compile(r"Model weights took\s+([\d.]+)\s*GiB", re.I)
        self._pat_kv = re.compile(r"reserved for KV Cache is\s+([\d.]+)\s*GiB", re.I)
        self._pat_tokens = re.compile(r"GPU KV cache size:\s*([\d,]+)\s*tokens", re.I)

    def emit(self, record):
        try:
            msg = record.getMessage()
        except Exception:
            return
        m = self._pat_weight.search(msg)
        if m and self.weight_GB is None:
            try:
                self.weight_GB = float(m.group(1))
            except ValueError:
                pass
        m = self._pat_kv.search(msg)
        if m and self.kv_pool_GB is None:
            try:
                self.kv_pool_GB = float(m.group(1))
            except ValueError:
                pass
        m = self._pat_tokens.search(msg)
        if m and self.kv_cache_tokens is None:
            try:
                self.kv_cache_tokens = int(m.group(1).replace(",", ""))
            except ValueError:
                pass

# ============================================================
# ===== 修订3: vLLM 内部显存构成采集（多路径读 CacheConfig + 单位统一）=====
# ============================================================
def get_vllm_mem_breakdown(llm, cap=None):
    """
    读取 vLLM 内部显存构成。
    数据来源优先级：
      - weight / KV总量：启动日志(cap) > block估算
      - KV使用率：get_metrics() 的 vllm:kv_cache_usage_perc（内部统一 0~1）
    返回 dict，单位 GB；KV_Source 标注 KV总量来源，便于溯源。
    """
    info = {
        "weight_GB": None,
        "kv_cache_total_GB": None,
        "kv_cache_used_GB": None,
        "kv_cache_usage_perc": None,     # 内部统一 0~1
        "num_gpu_blocks": None,
        "block_size": None,
        "gpu_mem_util": None,
        "torch_allocated_GB": None,
        "torch_reserved_GB": None,
        "torch_peak_allocated_GB": None,
        "KV_Source": "unavailable",
    }

    # ---- Torch 显存（.cuda.is_available 守卫）----
    if torch.cuda.is_available():
        info["torch_allocated_GB"] = torch.cuda.memory_allocated() / 1024**3
        info["torch_reserved_GB"] = torch.cuda.memory_reserved() / 1024**3
        info["torch_peak_allocated_GB"] = torch.cuda.max_memory_allocated() / 1024**3

    # ---- 日志捕获数据（优先级最高）----
    if cap is not None:
        info["weight_GB"] = cap.weight_GB
        info["kv_cache_total_GB"] = cap.kv_pool_GB
        if cap.kv_pool_GB is not None:
            info["KV_Source"] = "startup_log"

    # ---- Engine / CacheConfig（多路径兼容）----
    try:
        engine = llm.llm_engine
    except Exception as e:
        logger.warning("Cannot access llm_engine: %s", e)
        return info

    cache_cfg = getattr(engine, "cache_config", None)
    if cache_cfg is None:
        engine_core = getattr(engine, "engine_core", None)
        if engine_core is not None:
            cache_cfg = getattr(engine_core, "cache_config", None)
    if cache_cfg is None:
        logger.warning("CacheConfig not found. Engine type=%s", type(engine).__name__)
    else:
        info["num_gpu_blocks"] = getattr(cache_cfg, "num_gpu_blocks", None)
        info["block_size"] = getattr(cache_cfg, "block_size", None)
        info["gpu_mem_util"] = getattr(cache_cfg, "gpu_memory_utilization", None)

        # 仅当日志没抓到 KV 总量时，用 block 数估算
        if (info["kv_cache_total_GB"] is None
                and info["num_gpu_blocks"] is not None
                and info["block_size"] is not None):
            try:
                model_cfg = engine.model_config
                hf = model_cfg.hf_config
                num_layers = hf.num_hidden_layers
                num_kv_heads = getattr(hf, "num_key_value_heads", hf.num_attention_heads)
                head_size = getattr(hf, "head_dim", hf.hidden_size // hf.num_attention_heads)
                kv_dtype = str(getattr(cache_cfg, "cache_dtype", "auto")).lower()
                dtype_size = 1 if "fp8" in kv_dtype else 2
                bytes_per_block = (
                    2 * num_layers * info["block_size"]
                    * num_kv_heads * head_size * dtype_size
                )
                info["kv_cache_total_GB"] = info["num_gpu_blocks"] * bytes_per_block / 1024**3
                info["KV_Source"] = "estimated_from_gpu_blocks"
            except Exception as e:
                logger.warning("KV cache estimation failed: %s", e)

    # ---- 运行时 KV 使用率（内部统一 0~1）----
    try:
        metrics = llm.get_metrics()
        perc = None
        if isinstance(metrics, (list, tuple)):
            for metric in metrics:
                if str(getattr(metric, "name", "")) == "vllm:kv_cache_usage_perc":
                    perc = _to_float(getattr(metric, "value", None))
                    break
        elif isinstance(metrics, dict):
            perc = _to_float(metrics.get("vllm:kv_cache_usage_perc"))

        if perc is not None:
            if perc > 1:            # 兼容 0~100 与 0~1 两种上报
                perc = perc / 100.0
            info["kv_cache_usage_perc"] = perc
            if info["kv_cache_total_GB"] is not None:
                info["kv_cache_used_GB"] = perc * info["kv_cache_total_GB"]
    except Exception as e:
        logger.debug("KV metrics unavailable: %s", e)

    return info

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
    """TPOT = (last_token_ts - first_token_ts) / (num_generation_tokens - 1)"""
    tpot_list = []
    reasons = {
        "no_metrics": 0, "no_outputs": 0, "missing_timestamps": 0,
        "invalid_token_count": 0, "invalid_timestamp": 0,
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
        first_ts = getattr(metrics, "first_token_ts", None)
        last_ts = getattr(metrics, "last_token_ts", None)
        n_tok = getattr(metrics, "num_generation_tokens", None)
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
        if n_tok <= 1 or last_ts < first_ts:
            reasons["invalid_token_count"] += 1
            continue
        tpot_ms = (last_ts - first_ts) / (n_tok - 1) * 1000.0
        if tpot_ms >= 0:
            tpot_list.append(tpot_ms)
        if debug:
            logger.info(
                "Output %d TPOT: first_ts=%.6f, last_ts=%.6f, num_tokens=%d, TPOT=%.3f ms",
                i, first_ts, last_ts, n_tok, tpot_ms,
            )
    if debug:
        logger.info("TPOT extraction: valid=%d, reasons=%s", len(tpot_list), reasons)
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
# 派生指标计算
# ============================================================
def calc_delta(base_avg, cur_avg, key):
    """相对 baseline 的增量（cur - base）。"""
    if not base_avg or not cur_avg:
        return None
    b, c = base_avg.get(key), cur_avg.get(key)
    if b is None or c is None:
        return None
    return round(c - b, 3)

# ============================================================
# Experiment
# ============================================================
def run_experiment(exp, prompts, gpu_mon):
    name = exp['name']
    method = exp['method']
    spec = exp.get('config')
    logger.info(f"\n{'='*60}\nExperiment: {name}\n{'='*60}")

    # ===== 修订2: 同时监听 root + vllm logger =====
    cap = VLLMLogCapture()
    root_logger = logging.getLogger()
    vllm_logger = logging.getLogger("vllm")
    prev_root_level = root_logger.level
    prev_vllm_level = vllm_logger.level
    root_logger.addHandler(cap)
    vllm_logger.addHandler(cap)
    root_logger.setLevel(logging.INFO)
    vllm_logger.setLevel(logging.INFO)

    # Build LLM（try/finally 保证 logger 一定被恢复）
    kwargs = {"model": MODEL_PATHS['target'], **VLLM_CONFIG}
    if spec:
        kwargs['speculative_config'] = spec
    try:
        llm = LLM(**kwargs)
    finally:
        root_logger.removeHandler(cap)
        vllm_logger.removeHandler(cap)
        root_logger.setLevel(prev_root_level)
        vllm_logger.setLevel(prev_vllm_level)

    logger.info(
        f"[LogCapture] weights={cap.weight_GB} GiB, "
        f"KV_pool={cap.kv_pool_GB} GiB, KV_tokens={cap.kv_cache_tokens}"
    )

    sp = SamplingParams(temperature=TEMPERATURE, max_tokens=MAX_NEW_TOKENS, ignore_eos=IGNORE_EOS)

    # Warmup
    for _ in range(WARMUP_ROUNDS):
        llm.generate(prompts[:4], sp)
    llm.get_metrics()

    # warmup 后重置一次 torch 峰值统计（每轮还会再重置）
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # ---- 稳定显存采样（warmup 后，正式测试前）----
    gpu_mon.reset()
    gpu_mon.sample()
    stable_gpu_mem = gpu_mon.get_max()
    logger.info(f"Stable GPU memory after warmup: {stable_gpu_mem:.2f} GB")

    # 采集一次启动后的显存构成（权重/KV池不随轮次变）
    base_bd = get_vllm_mem_breakdown(llm, cap=cap)
    logger.info(
        "Mem breakdown: weight=%s GB, KV_total=%s GB (source=%s), "
        "blocks=%s, block_size=%s, util=%s",
        fmt_metric(base_bd["weight_GB"], 2),
        fmt_metric(base_bd["kv_cache_total_GB"], 2),
        base_bd["KV_Source"],
        base_bd["num_gpu_blocks"],
        base_bd["block_size"],
        base_bd["gpu_mem_util"],
    )

    # Test rounds
    round_results = []
    for rnd in range(TEST_ROUNDS):
        # ===== 修订5: 每轮重置 torch 峰值 =====
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        gpu_mon.reset()
        gpu_mon.sample()

        spec_before_raw = llm.get_metrics()
        spec_before = parse_spec_metrics(spec_before_raw)
        logger.info(
            "Spec metrics before round %d: drafts=%.0f, draft_tokens=%.0f, accepted_tokens=%.0f",
            rnd + 1, *spec_before,
        )

        t0 = time.time()
        outputs = llm.generate(prompts, sp)
        elapsed = time.time() - t0

        spec_after_raw = llm.get_metrics()
        spec_after = parse_spec_metrics(spec_after_raw)
        logger.info(
            "Spec metrics after round %d: drafts=%.0f, draft_tokens=%.0f, accepted_tokens=%.0f",
            rnd + 1, *spec_after,
        )

        gpu_mon.sample()
        peak_gpu_mem = gpu_mon.get_max()   # 本轮 NVML 采样峰值（离散采样，非严格瞬时峰值）
        gpu_mem = peak_gpu_mem             # 修订5: 正文 GPU_Memory_GB 记本轮峰值
        stable_gpu_mem_r = stable_gpu_mem  # 稳定值另存，进附录

        bd = get_vllm_mem_breakdown(llm, cap=cap)

        total_tok = sum(len(o.outputs[0].token_ids) for o in outputs if o.outputs)
        tpot = extract_tpot_ms(outputs)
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
        out_tps = total_tok / elapsed if elapsed > 0 else None

        nd = spec_after[0] - spec_before[0]
        ndt = spec_after[1] - spec_before[1]
        na = spec_after[2] - spec_before[2]
        if nd < 0 or ndt < 0 or na < 0:
            logger.warning("Speculative counters decreased: before=%s, after=%s", spec_before, spec_after)
            nd, ndt, na = max(0.0, nd), max(0.0, ndt), max(0.0, na)

        acc_rate = na / ndt * 100.0 if ndt > 0 else None
        acc_len = 1.0 + na / nd if nd > 0 else None

        logger.info(
            "Round %d speculative delta: drafts=%.0f, draft_tokens=%.0f, accepted_tokens=%.0f, "
            "acceptance_rate=%.3f%%, acceptance_length=%.3f",
            rnd + 1, nd, ndt, na,
            acc_rate if acc_rate is not None else float("nan"),
            acc_len if acc_len is not None else float("nan"),
        )

        round_results.append({
            "round": rnd + 1,
            "TPOT_ms": tpot,
            "TPOT_source": tpot_source,
            "Batch_Avg_Token_Latency_ms": batch_avg_token_latency,
            "Output_TPS": out_tps,
            "Acceptance_Rate_percent": acc_rate,
            "Acceptance_Length": acc_len,
            "GPU_Memory_GB": gpu_mem,
            "Weight_GB": bd["weight_GB"],
            "KV_Cache_Total_GB": bd["kv_cache_total_GB"],
            "KV_Cache_Used_GB": bd["kv_cache_used_GB"],
            "KV_Cache_Usage_Perc": bd["kv_cache_usage_perc"],   # 0~1
            "Torch_Allocated_GB": bd["torch_allocated_GB"],
            "Torch_Peak_Allocated_GB": bd["torch_peak_allocated_GB"],
            # ===== 修订6: 附录新增字段 =====
            "KV_Source": bd["KV_Source"],
            "GPU_Stable_Memory_GB": stable_gpu_mem_r,
            "GPU_Peak_Sampled_GB": peak_gpu_mem,
            "Torch_Reserved_GB": bd["torch_reserved_GB"],
        })
        # 修订4: 日志显示 KVuse 时 ×100；内部/CSV 保持 0~1
        logger.info(
            f"Round {rnd + 1}: "
            f"TPOT={fmt_metric(tpot, 1)}ms, "
            f"BatchAvgToken={fmt_metric(batch_avg_token_latency, 1)}ms, "
            f"TPS={fmt_metric(out_tps, 1)}, "
            f"AccRate={fmt_metric(acc_rate, 1)}%, "
            f"AccLen={fmt_metric(acc_len, 2)}, "
            f"Mem={fmt_metric(gpu_mem, 2)}GB (stable={fmt_metric(stable_gpu_mem_r, 2)}GB), "
            f"KVuse={fmt_metric(bd['kv_cache_usage_perc']*100 if bd['kv_cache_usage_perc'] is not None else None, 1)}%, "
            f"Alloc={fmt_metric(bd['torch_allocated_GB'], 2)}GB, "
            f"KVsrc={bd['KV_Source']}"
        )

    # Averages
    avg = {}
    metric_keys = [
        "TPOT_ms", "Batch_Avg_Token_Latency_ms", "Output_TPS",
        "Acceptance_Rate_percent", "Acceptance_Length", "GPU_Memory_GB",
        "Weight_GB", "KV_Cache_Total_GB", "KV_Cache_Used_GB",
        "KV_Cache_Usage_Perc", "Torch_Allocated_GB", "Torch_Peak_Allocated_GB",
        # ===== 修订6 =====
        "GPU_Stable_Memory_GB", "GPU_Peak_Sampled_GB", "Torch_Reserved_GB",
    ]
    for key in metric_keys:
        vals = [r.get(key) for r in round_results if r.get(key) is not None]
        avg[key] = sum(vals) / len(vals) if vals else None

    # ===== 修订6: TPOT_source 单独聚合（非数值，不能求平均）=====
    if round_results and all(
        r.get("TPOT_source") == "per_request_timestamp" for r in round_results
    ):
        avg["TPOT_source"] = "per_request_timestamp"
    else:
        avg["TPOT_source"] = "mixed_or_unavailable"

    # 保留 KV_Source（取最后一轮即可，同实验内来源一致）
    avg["KV_Source"] = round_results[-1].get("KV_Source") if round_results else None

    del llm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {'name': name, 'method': method, 'rounds': round_results, 'avg': avg}

def fmt_metric(value, digits=2, default="N/A"):
    if value is None:
        return default
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return default

# ============================================================
# 正文表 / 附录表 列定义
# ============================================================
# 正文结论表：进论文（性能3 + 投机质量2 + 显存构成2 = 7列）
MAIN_FIELDS = [
    "TPOT_ms",
    "TPOT_Speedup",
    "Output_TPS",
    "Acceptance_Rate_percent",
    "Acceptance_Length",
    "Weight_GB",
    "KV_Cache_Total_GB",
]
# 附录表：可追溯、防质疑（修订6: 增数据来源与显存口径）
APPENDIX_FIELDS = [
    "TPOT_source",
    "Batch_Avg_Token_Latency_ms",
    "KV_Cache_Used_GB",
    "KV_Cache_Usage_Perc",
    "Torch_Allocated_GB",
    "Torch_Peak_Allocated_GB",
    "Torch_Reserved_GB",
    "GPU_Memory_GB",
    "GPU_Stable_Memory_GB",
    "GPU_Peak_Sampled_GB",
    "Delta_Weight_GB",
    "Delta_KV_Pool_GB",
    "KV_Source",
]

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

    baseline_avg = next(
        (r['avg'] for r in all_results if r['method'] == 'baseline'), None
    )

    main_rows, appendix_rows = [], []
    for res in all_results:
        # ---- 正文行 ----
        main_row = {'Experiment': res['name'], 'Method': res['method']}
        for f in MAIN_FIELDS:
            if f == 'TPOT_Speedup':
                if baseline_tpot and res['avg'].get('TPOT_ms'):
                    main_row[f] = round(baseline_tpot / res['avg']['TPOT_ms'], 3)
                elif res['method'] == 'baseline':
                    main_row[f] = 1.00
                else:
                    main_row[f] = None
            else:
                main_row[f] = res['avg'].get(f)
        main_rows.append(main_row)

        # ---- 附录行 ----
        app_row = {'Experiment': res['name'], 'Method': res['method']}
        for f in APPENDIX_FIELDS:
            if f == 'Delta_Weight_GB':
                app_row[f] = calc_delta(baseline_avg, res['avg'], 'Weight_GB')
            elif f == 'Delta_KV_Pool_GB':
                app_row[f] = calc_delta(baseline_avg, res['avg'], 'KV_Cache_Total_GB')
            else:
                app_row[f] = res['avg'].get(f)
        appendix_rows.append(app_row)

    df_main = pd.DataFrame(main_rows)
    df_app = pd.DataFrame(appendix_rows)

    df_main.to_csv(os.path.join(RESULT_DIR, 'summary.csv'), index=False)          # 正文
    df_app.to_csv(os.path.join(RESULT_DIR, 'summary_appendix.csv'), index=False)  # 附录
    with open(os.path.join(RESULT_DIR, 'results.json'), 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    logger.info(f"\n===== 正文结论表 (summary.csv) =====")
    logger.info(f"\n{df_main.to_string(index=False)}")
    logger.info(f"\n===== 附录表 (summary_appendix.csv) =====")
    logger.info(f"\n{df_app.to_string(index=False)}")

if __name__ == '__main__':
    main()
