"""
SetFit few-shot baseline (review 12.2): the missing "few-shot WITHOUT prompts" point in the
sub-500-label regime. SetFit (Tunstall et al., 2022) contrastively fine-tunes a sentence
transformer on K examples/class + a logistic head — no prompt engineering, tiny label budgets.

This fills the <500 regime of the decision line: it shows what a label-efficient discriminative
method achieves where the paper claims LLMs win, strengthening/​scoping the N>=500 story.

For each dataset and each shots-per-class K, train on a balanced K*|classes| sample, eval on a
fixed test set. Output: /results/setfit_<dataset>.json
"""
import argparse
import json
import os
import sys

import numpy as np
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from data.prepare import DATASETS

SEED = 42
SHOTS = [8, 16, 32, 64]
N_TEST = 1000
ST_MODEL = "sentence-transformers/paraphrase-MiniLM-L6-v2"


def balanced_sample(X, y, k, classes, rng):
    idx = []
    for c in classes:
        ci = [i for i, yy in enumerate(y) if yy == c]
        rng.shuffle(ci)
        idx += ci[:k]
    rng.shuffle(idx)
    return [X[i] for i in idx], [y[i] for i in idx]


def run_dataset(name):
    from setfit import SetFitModel, Trainer, TrainingArguments
    loader = DATASETS[name]
    Xtr, ytr, Xte, yte, labels, _, _ = (loader() if name == "20newsgroups"
                                        else loader(n_train=None, n_test=N_TEST))
    classes = sorted(set(ytr))
    l2i = {l: i for i, l in enumerate(classes)}
    ytr_i = [l2i[y] for y in ytr]
    yte_i = [l2i[y] for y in yte][:N_TEST]
    Xte = Xte[:N_TEST]
    rng = np.random.default_rng(SEED)

    res = {"dataset": name, "model": ST_MODEL, "n_labels": len(classes), "shots": []}
    for k in SHOTS:
        Xs, ys = balanced_sample(Xtr, ytr_i, k, list(range(len(classes))), rng)
        train_ds = Dataset.from_dict({"text": Xs, "label": ys})
        model = SetFitModel.from_pretrained(ST_MODEL)
        args = TrainingArguments(batch_size=16, num_epochs=1, num_iterations=20,
                                 seed=SEED, report_to="none")
        trainer = Trainer(model=model, args=args, train_dataset=train_ds)
        trainer.train()
        preds = model.predict(Xte)
        preds = [int(p) for p in preds]
        acc = accuracy_score(yte_i, preds)
        f1 = f1_score(yte_i, preds, average="weighted")
        n_total = k * len(classes)
        print(f"  {name} K={k}/class (N={n_total}): acc={acc:.4f} f1={f1:.4f}")
        res["shots"].append({"shots_per_class": k, "n_total": n_total,
                             "accuracy": float(acc), "f1": float(f1)})
        del model, trainer
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS.keys()))
    ap.add_argument("--output-dir", default="/results")
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    for name in args.datasets:
        print(f"\n===== SetFit: {name} =====")
        res = run_dataset(name)
        with open(os.path.join(args.output_dir, f"setfit_{name}.json"), "w") as f:
            json.dump(res, f, indent=2)
        print(f"  saved setfit_{name}.json")


if __name__ == "__main__":
    main()
