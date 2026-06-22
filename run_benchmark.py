"""
Main benchmark runner: Naive Bayes vs LLM for text classification.

Model + endpoint are env-driven so the same code targets either the self-hosted
vLLM Service (primary, e.g. Qwen3.6-27B) or the managed NRP endpoint (frontier, qwen3 397B):
    LLM_MODEL / LLM_BASE_URL / LLM_API_KEY                 -> primary rows
    LLM_MODEL_FRONTIER / LLM_BASE_URL_FRONTIER / LLM_API_KEY_FRONTIER -> frontier row

Usage:
    python run_benchmark.py --dataset amazon_sentiment
    python run_benchmark.py --dataset 20newsgroups --llm-max-samples 500
    python run_benchmark.py --dataset ag_news --full --baselines-only
    python run_benchmark.py --dataset ag_news --frontier   # also run the 397B frontier row
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from src.baselines.naive_bayes import build_nb_pipeline, build_lr_pipeline, train_and_evaluate
from src.llm.inference import run_llm_benchmark
from src.eval.metrics import evaluate_predictions, save_results
from data.prepare import DATASETS


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="amazon_sentiment", choices=list(DATASETS.keys()))
    p.add_argument("--output-dir", default="results")
    p.add_argument("--llm-model", default=os.environ.get("LLM_MODEL", "qwen3.6-27b"),
                   help="Primary LLM model name (default from $LLM_MODEL)")
    p.add_argument("--llm-max-samples", type=int, default=500,
                   help="Max test samples for LLM (API cost control)")
    p.add_argument("--baselines-only", action="store_true",
                   help="Skip LLM evaluation (fast local run)")
    p.add_argument("--skip-fewshot", action="store_true",
                   help="Run only the LLM zero-shot row (skip few-shot); for fast cross-family checks")
    p.add_argument("--frontier", action="store_true",
                   help="Also run a zero-shot row on the frontier model ($LLM_MODEL_FRONTIER)")
    p.add_argument("--frontier-model", default=os.environ.get("LLM_MODEL_FRONTIER", "qwen3"),
                   help="Frontier LLM model name (default from $LLM_MODEL_FRONTIER)")
    p.add_argument("--full", action="store_true",
                   help="Use the FULL train/test split instead of the 10K subsample")
    p.add_argument("--n-train", type=int, default=10000)
    p.add_argument("--n-test", type=int, default=2000)
    return p.parse_args()


def main():
    args = parse_args()

    print(f"\n{'='*60}\nBenchmark: {args.dataset}\n{'='*60}")

    # Load dataset. 20newsgroups is always the full canonical 20-class split;
    # amazon/ag_news honor n_train/n_test (or --full => None => whole split).
    loader = DATASETS[args.dataset]
    if args.dataset == "20newsgroups":
        X_train, y_train, X_test, y_test, labels, label_names, task_desc = loader()
    else:
        n_train = None if args.full else args.n_train
        n_test = None if args.full else args.n_test
        X_train, y_train, X_test, y_test, labels, label_names, task_desc = \
            loader(n_train=n_train, n_test=n_test)

    print(f"Train: {len(X_train)} samples | Test: {len(X_test)} samples")
    print(f"Labels ({len(labels)}): {label_names}")

    all_results = []
    # Per-sample predictions on the shared LLM-evaluated subset, for McNemar/bootstrap.
    k = min(args.llm_max_samples, len(X_test))
    preds_out = {"dataset": args.dataset, "n_compared": k,
                 "y_true": [str(y) for y in y_test[:k]], "models": {}}

    # --- Naive Bayes ---
    print("\n[1/4] Training Complement Naive Bayes...")
    nb_pipe = build_nb_pipeline(use_complement=True)
    nb_res = train_and_evaluate(nb_pipe, X_train, y_train, X_test, y_test,
                                model_name="ComplementNB (TF-IDF bigrams)")
    nb_res["avg_latency_ms"] = nb_res["inference_per_sample_ms"]
    preds_out["models"]["ComplementNB"] = nb_res["predictions"][:k]
    all_results.append(nb_res)
    print(f"  Accuracy: {nb_res['accuracy']:.4f} | F1: {nb_res['f1']:.4f}")

    # --- Logistic Regression ---
    print("\n[2/4] Training Logistic Regression...")
    lr_pipe = build_lr_pipeline()
    lr_res = train_and_evaluate(lr_pipe, X_train, y_train, X_test, y_test,
                                model_name="LogisticRegression (TF-IDF bigrams)")
    lr_res["avg_latency_ms"] = lr_res["inference_per_sample_ms"]
    preds_out["models"]["LogisticRegression"] = lr_res["predictions"][:k]
    all_results.append(lr_res)
    print(f"  Accuracy: {lr_res['accuracy']:.4f} | F1: {lr_res['f1']:.4f}")

    if not args.baselines_only:
        # --- LLM Zero-Shot (primary) ---
        print(f"\n[3/4] LLM zero-shot ({args.llm_model}, {k} samples)...")
        zs_preds, zs_lat = run_llm_benchmark(
            X_test[:k], y_test[:k], X_train, y_train,
            labels=labels, task_description=task_desc, model=args.llm_model,
            mode="zero_shot", max_samples=k, verbose=True)
        zs_res = evaluate_predictions(y_test[:k], zs_preds,
                                      model_name=f"{args.llm_model} (zero-shot)", latencies=zs_lat)
        preds_out["models"][f"{args.llm_model}-zeroshot"] = [str(p) for p in zs_preds]
        all_results.append(zs_res)
        print(f"  Accuracy: {zs_res['accuracy']:.4f} | F1: {zs_res['f1']:.4f} | "
              f"{zs_res['avg_latency_ms']:.0f}ms/sample")

        # --- LLM Few-Shot (primary) ---
        if not args.skip_fewshot:
            print(f"\n[4/4] LLM few-shot ({args.llm_model}, k=5, {k} samples)...")
            fs_preds, fs_lat = run_llm_benchmark(
                X_test[:k], y_test[:k], X_train, y_train,
                labels=labels, task_description=task_desc, model=args.llm_model,
                mode="few_shot", few_shot_k=5, max_samples=k, verbose=True)
            fs_res = evaluate_predictions(y_test[:k], fs_preds,
                                          model_name=f"{args.llm_model} (few-shot k=5)", latencies=fs_lat)
            preds_out["models"][f"{args.llm_model}-fewshot"] = [str(p) for p in fs_preds]
            all_results.append(fs_res)
            print(f"  Accuracy: {fs_res['accuracy']:.4f} | F1: {fs_res['f1']:.4f} | "
                  f"{fs_res['avg_latency_ms']:.0f}ms/sample")

        # --- Frontier zero-shot (managed 397B) ---
        if args.frontier:
            fbase = os.environ.get("LLM_BASE_URL_FRONTIER")
            fkey = os.environ.get("LLM_API_KEY_FRONTIER") or os.environ.get("NRP_LLM_TOKEN")
            print(f"\n[+] Frontier zero-shot ({args.frontier_model} @ "
                  f"{fbase or 'default endpoint'}, {k} samples)...")
            fr_preds, fr_lat = run_llm_benchmark(
                X_test[:k], y_test[:k], X_train, y_train,
                labels=labels, task_description=task_desc, model=args.frontier_model,
                mode="zero_shot", max_samples=k, verbose=True,
                base_url=fbase, api_key=fkey)
            fr_res = evaluate_predictions(y_test[:k], fr_preds,
                                          model_name=f"{args.frontier_model} (zero-shot, frontier)",
                                          latencies=fr_lat)
            preds_out["models"][f"{args.frontier_model}-frontier-zeroshot"] = [str(p) for p in fr_preds]
            all_results.append(fr_res)
            print(f"  Accuracy: {fr_res['accuracy']:.4f} | F1: {fr_res['f1']:.4f}")

    # Save aggregate results + per-sample predictions.
    save_results(all_results, args.output_dir, args.dataset)
    os.makedirs(args.output_dir, exist_ok=True)
    preds_path = os.path.join(args.output_dir, f"{args.dataset}_preds.json")
    with open(preds_path, "w") as f:
        json.dump(preds_out, f, indent=2)
    print(f"Per-sample predictions saved to {preds_path}")


if __name__ == "__main__":
    main()
