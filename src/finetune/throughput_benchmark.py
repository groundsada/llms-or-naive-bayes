"""
Throughput + ENERGY benchmark: NB (CPU) vs small models (GPU) on the same machine.

Closes reviews 3.1 (same model on both axes — DistilBERT is benchmarked here for
throughput AND is an accuracy model in Tables 1-3), 5.1/5.2 (measured watts/J via
NVML+RAPL, not nameplate), 3.3 (records the serving path), 4.x (batch-size sweep to
the memory-bandwidth knee).

Models:
  - ComplementNB (CPU, TF-IDF bigrams)         — the baseline
  - DistilBERT  (GPU, sequence-classification)  — shared accuracy+throughput model
  - OLMo-2-1B   (GPU, last-token + linear head) — the small generative probe

Each measurement runs >= MIN_SECONDS under an EnergyMeter so power sampling is stable,
and reports throughput, ms/sample, avg board power (W) and J/sample.
Output: /results/throughput_<gpu>.json
"""
import json
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import (AutoModelForCausalLM, AutoModelForSequenceClassification,
                          AutoTokenizer)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.util.power import EnergyMeter

OLMO_ID   = "allenai/OLMo-2-0425-1B-Instruct"
DISTIL_ID = "distilbert-base-uncased"
N_WARMUP  = 64
N_POOL    = 20000
MIN_SECONDS = 5.0           # repeat the pass until at least this long (stable power)
BATCH_SIZES = [1, 8, 32, 128]
OUT_DIR = "/results"
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
gpu_slug = re.sub(r"[^A-Za-z0-9]+", "-", gpu_name).strip("-").lower()
print(f"GPU: {gpu_name}")

print("Loading AG News (fancyzhx/ag_news)...")
ds = load_dataset("fancyzhx/ag_news")
train = ds["train"]
train_texts = [e["text"] for e in train.select(range(10000))]
train_lbls  = [e["label"] for e in train.select(range(10000))]
pool = [e["text"] for e in train.select(range(10000, 10000 + N_WARMUP + N_POOL))]
warm_texts = pool[:N_WARMUP]
meas_texts = pool[N_WARMUP:]


def timed_energy(run_once_fn, n_per_pass, device_index=0):
    """Run run_once_fn() repeatedly for >= MIN_SECONDS under an EnergyMeter."""
    # warmup
    run_once_fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    passes, total = 0, 0.0
    with EnergyMeter(device_index=device_index) as m:
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) < MIN_SECONDS:
            run_once_fn()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            passes += 1
        total = time.perf_counter() - t0
    n = passes * n_per_pass
    rep = m.report(n)
    rep.update({"throughput_samples_per_sec": n / total, "avg_latency_ms": total / n * 1000,
                "n_samples": n, "elapsed_s": total})
    return rep


# ── NB (CPU) ───────────────────────────────────────────────────────────────────
print("\n=== ComplementNB (CPU) ===")
nb = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=100_000,
                                         sublinear_tf=True)), ("clf", ComplementNB())])
nb.fit(train_texts, train_lbls)
nb_batch = meas_texts[:5000]
nb_rep = timed_energy(lambda: nb.predict(nb_batch), len(nb_batch))
nb_tput = nb_rep["throughput_samples_per_sec"]
print(f"  {nb_tput:,.0f} samp/s | {nb_rep['avg_latency_ms']:.4f} ms | "
      f"CPU {nb_rep['cpu_avg_power_w']} W | {nb_rep['cpu_j_per_sample']} J/sample")
nb_rep["model"] = "ComplementNB (CPU)"
nb_rep["serving"] = "sklearn predict (vectorized)"


def gpu_sweep(name, forward_fn, tok, max_len=128):
    results = []
    for bs in BATCH_SIZES:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mb = []
            for i in range(0, len(meas_texts[:4096]), bs):
                enc = tok(meas_texts[i:i + bs], truncation=True, max_length=max_len,
                          padding=True, return_tensors="pt")
                mb.append((enc["input_ids"].to(device), enc["attention_mask"].to(device)))
            n_per_pass = sum(ids.shape[0] for ids, _ in mb)

            def one_pass():
                for ids, mask in mb:
                    forward_fn(ids, mask)
            rep = timed_energy(one_pass, n_per_pass)
            rep.update({"model": name, "batch_size": bs,
                        "ratio_vs_nb": rep["throughput_samples_per_sec"] / nb_tput})
            print(f"  {name} bs={bs:4d}: {rep['throughput_samples_per_sec']:8,.0f} samp/s | "
                  f"{rep['avg_latency_ms']:7.3f} ms | GPU {rep['gpu_avg_power_w']} W | "
                  f"{rep['gpu_j_per_sample']} J/s | {rep['ratio_vs_nb']:.3f}x NB")
            results.append(rep)
            del mb
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            print(f"  {name} bs={bs}: OOM — skipped")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return results


# ── DistilBERT (GPU) — shared accuracy+throughput model (fixes 3.1) ─────────────
print(f"\n=== DistilBERT (GPU {gpu_name}) ===")
d_tok = AutoTokenizer.from_pretrained(DISTIL_ID)
d_model = AutoModelForSequenceClassification.from_pretrained(DISTIL_ID, num_labels=4).to(device)
d_model.eval()
@torch.no_grad()
def distil_fwd(ids, mask):
    return d_model(input_ids=ids, attention_mask=mask).logits
distil_results = gpu_sweep("DistilBERT", distil_fwd, d_tok)
del d_model
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# ── OLMo-2-1B (GPU) — small generative probe ────────────────────────────────────
print(f"\n=== OLMo-2-1B (GPU {gpu_name}) ===")
o_tok = AutoTokenizer.from_pretrained(OLMO_ID, trust_remote_code=True)
if o_tok.pad_token is None:
    o_tok.pad_token = o_tok.eos_token
o_tok.padding_side = "left"
o_base = AutoModelForCausalLM.from_pretrained(
    OLMO_ID, trust_remote_code=True,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto").eval()


class OlmoClf(nn.Module):
    def __init__(self, m, h):
        super().__init__()
        self.m = m
        self.head = nn.Linear(h, 4).to(device)
    @torch.no_grad()
    def forward(self, ids, mask):
        out = self.m(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        return self.head(out.hidden_states[-1][:, -1, :].to(torch.float32))


olmo = OlmoClf(o_base, o_base.config.hidden_size).eval()
olmo_results = gpu_sweep("OLMo-2-1B", lambda ids, mask: olmo(ids, mask), o_tok)

out = {"gpu": gpu_name, "nb_cpu": nb_rep, "distilbert_gpu": distil_results,
       "olmo_gpu": olmo_results,
       "notes": "DistilBERT = HF SequenceClassification forward; OLMo = last-token+linear head; "
                "power via NVML(GPU)+RAPL(CPU); each point >=5s for stable sampling."}
path = os.path.join(OUT_DIR, f"throughput_{gpu_slug}.json")
with open(path, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nSaved to {path}")
