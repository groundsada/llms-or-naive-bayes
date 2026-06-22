"""
Evaluation metrics and result serialization.
"""
import json
import os
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report
)


def evaluate_predictions(y_true, y_pred, y_proba=None, model_name="model", latencies=None):
    classes = sorted(set(list(y_true) + list(y_pred)))
    multi = len(classes) > 2
    avg = "weighted" if multi else "binary"
    pos_label = classes[-1] if not multi else 1  # only used for binary

    auc = None
    if y_proba is not None:
        try:
            if multi:
                auc = roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
            else:
                auc = roc_auc_score(y_true, np.array(y_proba)[:, 1])
        except Exception:
            pass

    avg_latency = float(np.mean(latencies)) if latencies else None
    total_latency = float(np.sum(latencies)) if latencies else None

    return {
        "model": model_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average=avg,
                             **({} if multi else {"pos_label": pos_label}))),
        "auc": float(auc) if auc is not None else None,
        "avg_latency_s": avg_latency,
        "total_inference_time_s": total_latency,
        "avg_latency_ms": avg_latency * 1000 if avg_latency else None,
        "n_samples": len(y_true),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred),
    }


def save_results(results: list[dict], output_dir: str, dataset_name: str):
    os.makedirs(output_dir, exist_ok=True)

    # Save full JSON
    path = os.path.join(output_dir, f"{dataset_name}_results.json")
    serializable = []
    for r in results:
        # Drop the bulky per-sample predictions here; they live in <dataset>_preds.json.
        row = {k: v for k, v in r.items() if k not in ("confusion_matrix", "predictions")}
        row["confusion_matrix"] = r.get("confusion_matrix")
        serializable.append(row)
    with open(path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"Results saved to {path}")

    # Print summary table
    print(f"\n{'='*70}")
    print(f"RESULTS: {dataset_name}")
    print(f"{'='*70}")
    print(f"{'Model':<30} {'Accuracy':>10} {'F1':>10} {'AUC':>10} {'ms/sample':>12}")
    print(f"{'-'*70}")
    for r in results:
        ms = f"{r['avg_latency_ms']:.1f}" if r.get("avg_latency_ms") else "N/A"
        auc = f"{r['auc']:.4f}" if r.get("auc") else "N/A"
        print(
            f"{r['model']:<30} {r['accuracy']:>10.4f} {r['f1']:>10.4f} "
            f"{auc:>10} {ms:>12}"
        )
    print(f"{'='*70}\n")
