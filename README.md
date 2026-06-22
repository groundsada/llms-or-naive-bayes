# LLMs or Naive Bayes? Old Gems or New Ways

Reproduction artifact for the PEARC '26 short paper
**"LLMs or Naive Bayes? Old Gems or New Ways."**

We benchmark Complement Naive Bayes (CNB) with TF-IDF bigrams against zero-/few-shot
LLMs spanning **four model families and a 37× range in scale (27B–1T)** across three
text-classification tasks, plus a low-contamination control. The headline: LLMs hold a
structural advantage **only when labeled data is absent**; once labels exist, CNB matches
or beats every LLM tested (including a 397B frontier MoE) at 40–486× higher CPU
throughput and ~two orders of magnitude lower energy per sample.

Every number printed in the paper traces to a committed JSON in [`results/`](results/);
this repo contains the code, manifests, and configs to regenerate them.

## Repository layout

```
run_benchmark.py        Main runner: CNB/LR + LLM rows for one dataset
data/prepare.py         Dataset loaders (amazon_sentiment, ag_news, 20newsgroups, finance_sentiment)
src/
  baselines/            Complement NB + Logistic Regression (TF-IDF bigrams)
  llm/                  vLLM / OpenAI-compatible zero-/few-shot inference
  finetune/             DistilBERT, Qwen3-8B LoRA head, OLMo throughput probe, SetFit
  eval/                 metrics, McNemar + paired-bootstrap significance, ncurve, cascade
  figures/              Figure generation from result JSONs
  util/                 NVML power sampling
operator/               Kubernetes Helm operator (Fig. 3): policy/metrics router + Prometheus
k8s/                    PVC, vLLM serving pod, batch jobs (one per result family), secret template
scripts/                operator microbench, result collection, secret creation
results/                Ground-truth JSONs: every printed number (incl. secondfamily/ + finance)
figures/                The three figures used in the paper (PDF)
paper.pdf               Camera-ready PDF
```

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Classical baselines only (fast, CPU):
python run_benchmark.py --dataset ag_news --baselines-only

# Full run (CNB/LR + LLM rows). LLM rows need an OpenAI-compatible endpoint:
export LLM_MODEL=...            LLM_BASE_URL=...            LLM_API_KEY=...            # 27B primary
export LLM_MODEL_FRONTIER=...   LLM_BASE_URL_FRONTIER=...   LLM_API_KEY_FRONTIER=...   # 397B frontier
python run_benchmark.py --dataset ag_news --frontier --llm-max-samples 500
```

On the cluster, each result family is a batch job under [`k8s/jobs/`](k8s/jobs/) (namespace
quotas; secrets created via `scripts/create_secret.sh`, never committed). Accuracy uses the
shared **managed** vLLM endpoint; throughput/power use **self-hosted** GPUs so NVML board
power is attributable to one co-located workload.

## Results → paper map

| Paper element | Result JSON | Produces |
|---|---|---|
| Table 1 (Amazon) | `results/amazon_sentiment_results.json`, `amazon_sentiment_qwenft.json` | CNB/LR/DistilBERT/Qwen3-8B/27B/397B acc·F1·latency |
| Table 2 (AG News) | `results/ag_news_results.json`, `ag_news_qwenft.json` | same row set |
| Table 3 (20 Newsgroups) | `results/20newsgroups_results.json`, `20newsgroups_qwenft.json` | same row set |
| Table 4 (cross-family) | `results/secondfamily/{gpt_oss_,glm_5_,kimi}/*_results.json` | gpt-oss-120B, GLM-5.2 744B, Kimi-K2 1T |
| Table 5 (throughput/power) | `results/throughput_{nvidia-geforce-rtx-3090,tesla-v100-sxm2-32gb}.json` | samp/s + NVML watts |
| Significance (all prose p-values) | `results/*_significance.json`, `secondfamily/**/*_significance.json` | McNemar + paired bootstrap |
| Fig. 1 (decision line) | `results/ncurve_{amazon_sentiment,ag_news,20newsgroups}.json` | accuracy vs. N labels |
| Fig. 2 (cascade) | `results/cascade_*.json` | accuracy–cost frontier |
| Fig. 3 (operator) overhead | `results/operator_microbench.json` | 7.2 µs / 211 requests |
| Contamination control (§ Contamination) | `results/finance_sentiment_*.json` | financial-news sentiment reversal |

Per-sample predictions are in the `*_preds.json` files so significance can be recomputed
independently via `src/eval/significance.py`.

## Models & endpoints

| Role | Model | Served as |
|---|---|---|
| Primary generative | Qwen3.6-27B (`Qwen/Qwen3.6-27B`, dense) | managed vLLM endpoint |
| Frontier generative | Qwen3.5-397B-A17B-FP8 (397B MoE, 17B active) | managed vLLM endpoint |
| Cross-family | gpt-oss-120B (OpenAI MoE), GLM-5.2 (Z.ai, 744B MoE), Kimi-K2 (Moonshot, 1T MoE) | managed endpoint |
| Discriminative | Qwen3-8B LoRA sequence classifier | self-hosted |
| Throughput probe | OLMo-2-1B (`allenai/OLMo-2-0425-1B-Instruct`) | self-hosted GPU |
| Encoder baseline | DistilBERT (66M) | self-hosted GPU |
| Classical | Complement NB + Logistic Regression, TF-IDF bigrams | CPU |

All generative inference uses temperature 0. Endpoint aliases are configured via the
`LLM_MODEL*` / `LLM_BASE_URL*` environment variables.

## Citation

```bibtex
@inproceedings{sada2026llmsnaivebayes,
  title     = {LLMs or Naive Bayes? Old Gems or New Ways},
  author    = {Sada, Mohammad Firas and Graham, John and Tatineni, Mahidhar and
               Mishin, Dmitry and Kim, Seungmin and W{\"u}rthwein, Frank},
  booktitle = {Practice and Experience in Advanced Research Computing (PEARC '26)},
  year      = {2026},
  publisher = {Association for Computing Machinery}
}
```

## License

Code and artifacts are released under the [MIT License](LICENSE). The paper text is
© the authors under CC-BY via the ACM Digital Library.
