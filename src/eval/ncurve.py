"""
Decision-line evidence (reviews 1.1/1.2/1.3, the #1 unanimous ask): accuracy vs number
of labeled training examples N, for CNB and a fine-tuned DistilBERT, on ALL THREE datasets.

The LLM is a (label-free) CONSTANT reference line taken from the P2 results
(<dataset>_results.json: the qwen3-small zero-shot / few-shot accuracy) — so this job makes
NO slow LLM calls; it only sweeps the trainable models. The per-dataset decision-N is then
the smallest N at which CNB's accuracy crosses the LLM zero-shot line (computed in analysis,
P3-T2), replacing the unsupported universal "N>=500".

Output: /results/ncurve_<dataset>.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from functools import partial
from torch.utils.data import DataLoader, Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from data.prepare import DATASETS

SEED = 42
N_GRID = [50, 100, 250, 500, 1000, 2000, 5000, 10000]
N_TEST = 2000
DISTIL_ID = "distilbert-base-uncased"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TextDS(Dataset):
    def __init__(self, texts, labels):
        self.texts, self.labels = texts, labels
    def __len__(self): return len(self.texts)
    def __getitem__(self, i): return self.texts[i], self.labels[i]


def collate(batch, tok):
    texts, labels = zip(*batch)
    enc = tok(list(texts), truncation=True, max_length=128, padding=True, return_tensors="pt")
    enc["labels"] = torch.tensor(labels, dtype=torch.long)
    return enc


def train_distilbert(X_tr, y_tr, X_te, y_te, n_labels):
    tok = AutoTokenizer.from_pretrained(DISTIL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(DISTIL_ID, num_labels=n_labels).to(device)
    epochs = max(2, min(6, int(300 / max(len(X_tr) // 4, 1))))
    bs = min(32, max(2, len(X_tr)))
    cfn = partial(collate, tok=tok)
    tr = DataLoader(TextDS(X_tr, y_tr), batch_size=bs, shuffle=True, collate_fn=cfn)
    te = DataLoader(TextDS(X_te, y_te), batch_size=64, shuffle=False, collate_fn=cfn)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    steps = len(tr) * epochs
    sched = get_linear_schedule_with_warmup(opt, max(1, steps // 10), steps)
    model.train()
    for _ in range(epochs):
        for b in tr:
            b = {k: v.to(device) for k, v in b.items()}
            out = model(**b); out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
    model.eval()
    preds = []
    with torch.no_grad():
        for b in te:
            b = {k: v.to(device) for k, v in b.items()}
            preds.extend(model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits.argmax(-1).cpu().tolist())
    del model
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return accuracy_score(y_te, preds), f1_score(y_te, preds, average="weighted"), epochs


def run_dataset(name):
    loader = DATASETS[name]
    Xtr, ytr, Xte, yte, labels, _, _ = (loader() if name == "20newsgroups"
                                        else loader(n_train=None, n_test=N_TEST))
    # encode labels to ints
    classes = sorted(set(ytr))
    l2i = {l: i for i, l in enumerate(classes)}
    ytr_i = [l2i[y] for y in ytr]; yte_i = [l2i[y] for y in yte]
    Xte2, yte2 = Xte[:N_TEST], yte_i[:N_TEST]
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(Xtr))
    Xtr = [Xtr[i] for i in order]; ytr_i = [ytr_i[i] for i in order]

    res = {"dataset": name, "n_labels": len(classes), "n_grid": [], "nb": [], "distilbert": [],
           "note": "LLM zero/few-shot line is the constant from <dataset>_results.json (P2)."}
    for N in N_GRID:
        if N > len(Xtr): break
        Xn, yn = Xtr[:N], ytr_i[:N]
        nb = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=100_000, sublinear_tf=True)),
                       ("clf", ComplementNB())])
        nb.fit(Xn, yn)
        p = nb.predict(Xte2)
        nb_acc = accuracy_score(yte2, p); nb_f1 = f1_score(yte2, p, average="weighted")
        d_acc, d_f1, ep = train_distilbert(Xn, yn, Xte2, yte2, len(classes))
        res["n_grid"].append(N)
        res["nb"].append({"n": N, "accuracy": float(nb_acc), "f1": float(nb_f1)})
        res["distilbert"].append({"n": N, "accuracy": float(d_acc), "f1": float(d_f1), "epochs": ep})
        print(f"  {name} N={N:6d}: NB={nb_acc:.4f}  DistilBERT={d_acc:.4f} (ep={ep})")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS.keys()))
    ap.add_argument("--output-dir", default="/results")
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Device: {device}")
    for name in args.datasets:
        print(f"\n===== N-curve: {name} =====")
        res = run_dataset(name)
        with open(os.path.join(args.output_dir, f"ncurve_{name}.json"), "w") as f:
            json.dump(res, f, indent=2)
        print(f"  saved ncurve_{name}.json")


if __name__ == "__main__":
    main()
