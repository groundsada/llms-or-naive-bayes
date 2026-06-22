"""
NB->LLM confidence cascade (review 13.3): turn the "future work" hybrid into a result.

Run NB on every sample; accept NB's label when its max class probability >= tau, otherwise
escalate to the LLM. Sweeping tau traces an accuracy-vs-cost frontier between standalone NB
(0% escalation, cheap) and standalone LLM (100% escalation, expensive). The escalation
fraction is a direct proxy for cost/throughput, since only escalated samples pay LLM latency.

CPU + managed-LLM only (no GPU). Output: /results/cascade_<dataset>.json
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from data.prepare import DATASETS
from src.llm.inference import run_llm_benchmark

TAUS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]


def run_dataset(name, n_test, llm_model):
    loader = DATASETS[name]
    # Bound the train set (n_train=10000) so NB.fit doesn't load/vectorize millions of rows
    # (Amazon is 3.6M) and OOM the pod.
    Xtr, ytr, Xte, yte, labels, _, task = (loader() if name == "20newsgroups"
                                           else loader(n_train=10000, n_test=n_test))
    Xte, yte = Xte[:n_test], yte[:n_test]

    nb = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=100_000,
                                             sublinear_tf=True)), ("clf", ComplementNB())])
    nb.fit(Xtr, ytr)
    proba = nb.predict_proba(Xte)
    nb_classes = list(nb.classes_)
    nb_pred = [nb_classes[i] for i in proba.argmax(1)]
    conf = proba.max(1)

    # LLM zero-shot on the SAME test samples (managed endpoint).
    llm_pred, _ = run_llm_benchmark(Xte, yte, Xtr, ytr, labels=labels, task_description=task,
                                    model=llm_model, mode="zero_shot", max_samples=n_test, verbose=False)

    nb_acc = accuracy_score(yte, nb_pred)
    llm_acc = accuracy_score(yte, llm_pred)
    rows = []
    for tau in TAUS:
        escalate = conf < tau
        merged = [llm_pred[i] if escalate[i] else nb_pred[i] for i in range(len(yte))]
        rows.append({"tau": tau, "accuracy": float(accuracy_score(yte, merged)),
                     "escalation_frac": float(escalate.mean())})
    return {"dataset": name, "n_test": len(yte), "llm_model": llm_model,
            "nb_only_acc": float(nb_acc), "llm_only_acc": float(llm_acc), "cascade": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS.keys()))
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--llm-model", default=os.environ.get("LLM_MODEL", "qwen3-small"))
    ap.add_argument("--output-dir", default="/results")
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    for name in args.datasets:
        print(f"\n===== Cascade: {name} =====")
        res = run_dataset(name, args.n_test, args.llm_model)
        for r in res["cascade"]:
            print(f"  tau={r['tau']:.2f}: acc={r['accuracy']:.4f} escalate={r['escalation_frac']:.2%}")
        with open(os.path.join(args.output_dir, f"cascade_{name}.json"), "w") as f:
            json.dump(res, f, indent=2)
        print(f"  NB-only={res['nb_only_acc']:.4f}  LLM-only={res['llm_only_acc']:.4f}  saved.")


if __name__ == "__main__":
    main()
