# ============================================================
# benchmark.py  (fixed for vLLM 0.27.1)
# ============================================================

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
def extract_tpot_ms(outputs):
    """Strict TPOT from per-request timestamps. Falls back to estimation if unavailable."""
    tpot_list = []
    for out in outputs:
        if out.metrics is not None:
            ft = getattr(out.metrics, 'first_token_time', None)
            fin = getattr(out.metrics, 'finished_time', None)
            n_tok = len(out.outputs[0].token_ids) if out.outputs else 0
            if ft and fin and n_tok > 1:
                tpot_list.append((fin - ft) / (n_tok - 1) * 1000)
    if tpot_list:
        return sum(tpot_list) / len(tpot_list)
    # Fallback: estimate from total tokens / total time (rough)
    total_tok = sum(len(o.outputs[0].token_ids) for o in outputs if o.outputs)
    if total_tok == 0:
        return None
    # We don't have total_time here, so return None and let caller handle
    return None

def parse_spec_metrics(metrics_obj):
    """Parse speculative decode counters from llm.get_metrics()."""
    num_drafts = num_draft_tokens = num_accepted = 0.0
    # Case 1: dict
    if isinstance(metrics_obj, dict):
        for k, v in metrics_obj.items():
            kl = str(k).lower()
            if 'drafts' in kl and 'total' in kl and 'token' not in kl and 'accept' not in kl:
                num_drafts = float(v)
            elif 'draft_token' in kl and 'total' in kl:
                num_draft_tokens = float(v)
            elif 'accepted_token' in kl and 'total' in kl:
                num_accepted = float(v)
    # Case 2: string (Prometheus text)
    else:
        text = str(metrics_obj)
        m1 = re.search(r'spec_decode_num_drafts_total\s+([\d.]+)', text)
        m2 = re.search(r'spec_decode_num_draft_tokens_total\s+([\d.]+)', text)
        m3 = re.search(r'spec_decode_num_accepted_tokens_total\s+([\d.]+)', text)
        if m1: num_drafts = float(m1.group(1))
        if m2: num_draft_tokens = float(m2.group(1))
        if m3: num_accepted = float(m3.group(1))
    return num_drafts, num_draft_tokens, num_accepted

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
        t0 = time.time()
        outputs = llm.generate(prompts, sp)
        elapsed = time.time() - t0
        gpu_mon.sample()
        gpu_mem = gpu_mon.get_max()

        # TPOT
        tpot = extract_tpot_ms(outputs)
        if tpot is None:
            # Fallback estimation using total output tokens / elapsed
            total_tok = sum(len(o.outputs[0].token_ids) for o in outputs if o.outputs)
            tpot = (elapsed / total_tok * 1000) if total_tok > 0 else None
            if tpot:
                logger.warning(f"Round {rnd+1}: TPOT estimated from batch totals (timestamps unavailable)")

        # Output TPS
        total_tok = sum(len(o.outputs[0].token_ids) for o in outputs if o.outputs)
        out_tps = total_tok / elapsed if elapsed > 0 else 0

        # Speculative metrics (delta after this round)
        nd, ndt, na = parse_spec_metrics(llm.get_metrics())
        acc_rate = (na / ndt * 100) if ndt > 0 else None
        acc_len = (1 + na / nd) if nd > 0 else None

        round_results.append({
            'round': rnd+1,
            'TPOT_ms': tpot,
            'Output_TPS': out_tps,
            'Acceptance_Rate_percent': acc_rate,
            'Acceptance_Length': acc_len,
            'GPU_Memory_GB': gpu_mem,
        })
        logger.info(f"Round {rnd+1}: TPOT={tpot:.1f}ms, TPS={out_tps:.1f}, AccRate={acc_rate:.1f}%, AccLen={acc_len:.2f}, Mem={gpu_mem:.2f}GB")

    # Averages
    avg = {}
    for key in ['TPOT_ms', 'Output_TPS', 'Acceptance_Rate_percent', 'Acceptance_Length', 'GPU_Memory_GB']:
        vals = [r[key] for r in round_results if r[key] is not None]
        avg[key] = sum(vals)/len(vals) if vals else None

    # Cleanup
    del llm
    import torch
    torch.cuda.empty_cache()

    return {'name': name, 'method': method, 'rounds': round_results, 'avg': avg}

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
