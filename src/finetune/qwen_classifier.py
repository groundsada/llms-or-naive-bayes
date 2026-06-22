"""
Fine-tune a *discriminative* large-model classifier to refute the "apples-to-oranges"
critique (B1 / 3.2): LoRA on Qwen3ForSequenceClassification — a single classification
head, one forward pass per sample (no generative decode). This is the fair large-model
discriminative row for Tables 1-3 and the discriminative throughput point (P4-T5).

Loads the base in 4-bit (bitsandbytes) + LoRA r=16 so a 27B fits/trains on one A100-80GB.
Saves: accuracy / weighted-F1 / per-class report / confusion, per-sample predictions
(for significance), single-forward-pass latency, and the LoRA adapter.

Usage:
    python -m src.finetune.qwen_classifier --dataset ag_news --output-dir /results
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          BitsAndBytesConfig, get_linear_schedule_with_warmup)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from data.prepare import DATASETS


class TextDS(Dataset):
    def __init__(self, texts, labels):
        self.texts, self.labels = texts, labels
    def __len__(self): return len(self.texts)
    def __getitem__(self, i): return self.texts[i], self.labels[i]


def make_collate(tok, max_len):
    def collate(batch):
        texts, labels = zip(*batch)
        enc = tok(list(texts), truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        return enc
    return collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS.keys()))
    ap.add_argument("--base-model", default=os.environ.get("FT_BASE_MODEL", "Qwen/Qwen3.6-27B"))
    ap.add_argument("--output-dir", default="/results")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-train", type=int, default=10000)
    ap.add_argument("--max-eval", type=int, default=2000)
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | base: {args.base_model} | dataset: {args.dataset}")

    # ── Data ────────────────────────────────────────────────────────────────────
    loader = DATASETS[args.dataset]
    X_tr, y_tr, X_te, y_te, labels, label_names, _ = (
        loader() if args.dataset == "20newsgroups"
        else loader(n_train=args.max_train, n_test=args.max_eval))
    label_list = sorted(set(y_tr))
    l2i = {l: i for i, l in enumerate(label_list)}
    y_tr_i = [l2i[y] for y in y_tr]
    y_te_i = [l2i[y] for y in y_te]
    if args.dataset != "20newsgroups":
        X_tr, y_tr_i = X_tr[:args.max_train], y_tr_i[:args.max_train]
        X_te, y_te_i = X_te[:args.max_eval], y_te_i[:args.max_eval]
    n_labels = len(label_list)
    print(f"  train={len(X_tr)} eval={len(X_te)} n_labels={n_labels}")

    # ── Model (4-bit base + LoRA classification head) ────────────────────────────
    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=n_labels, quantization_config=bnb,
        trust_remote_code=True, device_map="auto")
    model.config.pad_token_id = tok.pad_token_id
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(task_type="SEQ_CLS", r=args.lora_r, lora_alpha=2 * args.lora_r,
                      lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, lora)
    # Gradient checkpointing so a 27B (4-bit) + activations fits on a 24GB 3090.
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    collate = make_collate(tok, args.max_len)
    tr_loader = DataLoader(TextDS(X_tr, y_tr_i), batch_size=args.batch_size,
                           shuffle=True, collate_fn=collate)
    te_loader = DataLoader(TextDS(X_te, y_te_i), batch_size=32,
                           shuffle=False, collate_fn=collate)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(tr_loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, max(1, total_steps // 10), total_steps)

    # ── Train ────────────────────────────────────────────────────────────────────
    model.train()
    for ep in range(args.epochs):
        running = 0.0
        for step, batch in enumerate(tr_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            running += out.loss.item()
            if step % 50 == 0:
                print(f"  epoch {ep} step {step}/{len(tr_loader)} loss={out.loss.item():.4f}")
        print(f"  epoch {ep} avg loss={running/max(1,len(tr_loader)):.4f}")

    # ── Eval (single forward pass; time it for the discriminative throughput point) ─
    model.eval()
    preds, t_total = [], 0.0
    with torch.no_grad():
        for batch in te_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits = model(input_ids=batch["input_ids"],
                           attention_mask=batch["attention_mask"]).logits
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t_total += time.perf_counter() - t0
            preds.extend(logits.argmax(-1).cpu().tolist())

    acc = accuracy_score(y_te_i, preds)
    f1 = f1_score(y_te_i, preds, average="weighted")
    pred_labels = [label_list[p] for p in preds]
    result = {
        "model": f"{args.base_model} (LoRA discriminative head)",
        "dataset": args.dataset, "n_labels": n_labels,
        "accuracy": float(acc), "f1": float(f1),
        "n_eval": len(y_te_i),
        "avg_latency_ms": (t_total / len(y_te_i)) * 1000,
        "throughput_samples_per_sec": len(y_te_i) / t_total,
        "confusion_matrix": confusion_matrix(y_te_i, preds).tolist(),
        "classification_report": classification_report(y_te_i, preds,
                                                       target_names=[str(l) for l in label_list]),
        "label_list": [str(l) for l in label_list],
    }
    print(f"\n  ACC={acc:.4f}  F1={f1:.4f}  {result['avg_latency_ms']:.2f} ms/sample")

    with open(os.path.join(args.output_dir, f"{args.dataset}_qwenft.json"), "w") as f:
        json.dump(result, f, indent=2)
    # per-sample preds for significance
    with open(os.path.join(args.output_dir, f"{args.dataset}_qwenft_preds.json"), "w") as f:
        json.dump({"dataset": args.dataset, "y_true": [str(label_list[i]) for i in y_te_i],
                   "models": {f"{args.base_model}-ft-discriminative": pred_labels}}, f, indent=2)
    model.save_pretrained(os.path.join(args.output_dir, f"{args.dataset}_qwenft_adapter"))
    print("  saved results + adapter.")


if __name__ == "__main__":
    main()
