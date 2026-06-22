"""
Fine-tune OLMo-2-0425-1B-Instruct on AG News (or Amazon Polarity) for text classification.
Uses LoRA via PEFT for memory-efficient training on a single GPU.

Usage:
    python src/finetune/train_olmo.py --dataset ag_news --output-dir /results
    python src/finetune/train_olmo.py --dataset amazon_sentiment --output-dir /results
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


MODEL_ID = "allenai/OLMo-2-0425-1B-Instruct"


def load_ag_news_data(n_train=10000, n_test=2000, seed=42):
    ds = load_dataset("ag_news")
    label_map = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
    id2label = label_map
    label2id = {v: k for k, v in label_map.items()}

    train = ds["train"].shuffle(seed=seed).select(range(n_train))
    test  = ds["test"].shuffle(seed=seed).select(range(min(n_test, len(ds["test"]))))

    return train, test, id2label, label2id, 4


def load_amazon_data(n_train=10000, n_test=2000, seed=42):
    ds = load_dataset("amazon_polarity")
    id2label = {0: "negative", 1: "positive"}
    label2id = {"negative": 0, "positive": 1}

    train = ds["train"].shuffle(seed=seed).select(range(n_train))
    test  = ds["test"].shuffle(seed=seed).select(range(n_test))

    # Rename 'content' -> 'text' for AG News compatibility
    def merge_text(ex):
        return {"text": ex["title"] + " " + ex["content"]}
    train = train.map(merge_text)
    test  = test.map(merge_text)

    return train, test, id2label, label2id, 2


def tokenize_dataset(dataset, tokenizer, max_length=256):
    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )
    return dataset.map(tokenize, batched=True, remove_columns=[
        c for c in dataset.column_names if c not in ("label",)
    ])


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    f1  = f1_score(labels, preds, average="weighted")
    result = {"accuracy": acc, "f1": f1}
    try:
        proba = torch.softmax(torch.tensor(logits, dtype=torch.float32), dim=-1).numpy()
        n_classes = logits.shape[1]
        if n_classes == 2:
            auc = roc_auc_score(labels, proba[:, 1])
        else:
            auc = roc_auc_score(labels, proba, multi_class="ovr", average="weighted")
        result["auc"] = auc
    except Exception:
        pass
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ag_news", choices=["ag_news", "amazon_sentiment"])
    parser.add_argument("--output-dir", default="/results")
    parser.add_argument("--n-train", type=int, default=10000)
    parser.add_argument("--n-test",  type=int, default=2000)
    parser.add_argument("--epochs",  type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--no-lora", action="store_true", help="Full fine-tune instead of LoRA")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"Fine-tuning {MODEL_ID} on {args.dataset}")
    print(f"LoRA: {not args.no_lora} | Epochs: {args.epochs} | LR: {args.lr}")
    print(f"{'='*60}\n")

    # Load data
    if args.dataset == "ag_news":
        train_ds, test_ds, id2label, label2id, num_labels = load_ag_news_data(args.n_train, args.n_test)
    else:
        train_ds, test_ds, id2label, label2id, num_labels = load_amazon_data(args.n_train, args.n_test)

    print(f"Train: {len(train_ds)} | Test: {len(test_ds)} | Labels: {id2label}")

    # Tokenizer
    print(f"Loading tokenizer from {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_tok = tokenize_dataset(train_ds, tokenizer, args.max_length)
    test_tok  = tokenize_dataset(test_ds,  tokenizer, args.max_length)

    # Model
    print(f"Loading model {MODEL_ID}...")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    if not args.no_lora:
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            bias="none",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    # Training
    training_args = TrainingArguments(
        output_dir=os.path.join(args.output_dir, "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        report_to="none",
        dataloader_num_workers=4,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=test_tok,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    print("\nStarting training...")
    t0 = time.perf_counter()
    trainer.train()
    train_time = time.perf_counter() - t0
    print(f"\nTraining complete in {train_time:.1f}s")

    # Evaluation
    print("\nEvaluating...")
    t0 = time.perf_counter()
    eval_results = trainer.evaluate()
    inference_time = time.perf_counter() - t0
    ms_per_sample  = (inference_time / len(test_ds)) * 1000

    results = {
        "model": f"OLMo-2-1B-Instruct (LoRA fine-tuned)" if not args.no_lora else "OLMo-2-1B-Instruct (full fine-tune)",
        "dataset": args.dataset,
        "accuracy": eval_results.get("eval_accuracy"),
        "f1":       eval_results.get("eval_f1"),
        "auc":      eval_results.get("eval_auc"),
        "train_time_s": train_time,
        "inference_time_s": inference_time,
        "avg_latency_ms": ms_per_sample,
        "n_train": len(train_ds),
        "n_test":  len(test_ds),
        "epochs":  args.epochs,
        "lora_r":  args.lora_r if not args.no_lora else None,
    }

    out_path = os.path.join(args.output_dir, f"olmo_finetune_{args.dataset}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"RESULTS: OLMo-2-1B-Instruct fine-tuned on {args.dataset}")
    print(f"{'='*60}")
    print(f"  Accuracy:        {results['accuracy']:.4f}")
    print(f"  F1 (weighted):   {results['f1']:.4f}")
    print(f"  AUC:             {results.get('auc', 'N/A')}")
    print(f"  Train time:      {train_time:.1f}s")
    print(f"  ms/sample:       {ms_per_sample:.2f}")
    print(f"  Saved to:        {out_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
