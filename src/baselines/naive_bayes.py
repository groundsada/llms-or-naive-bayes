"""
Naive Bayes and Logistic Regression baselines for text classification.
"""
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report
)
from sklearn.pipeline import Pipeline


def build_nb_pipeline(alpha=1.0, use_complement=True):
    clf = ComplementNB(alpha=alpha) if use_complement else MultinomialNB(alpha=alpha)
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=100_000,
            sublinear_tf=True,
            strip_accents="unicode",
            analyzer="word",
            min_df=2,
        )),
        ("clf", clf),
    ])


def build_lr_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=100_000,
            sublinear_tf=True,
            strip_accents="unicode",
            analyzer="word",
            min_df=2,
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver="lbfgs",
        )),
    ])


def train_and_evaluate(pipeline, X_train, y_train, X_test, y_test, model_name="model"):
    # Train
    t0 = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    # Predict
    t0 = time.perf_counter()
    y_pred = pipeline.predict(X_test)
    inference_time = time.perf_counter() - t0

    y_proba = None
    try:
        y_proba = pipeline.predict_proba(X_test)
    except AttributeError:
        pass

    classes = np.unique(y_train)
    multi = len(classes) > 2
    avg = "weighted" if multi else "binary"
    pos_label = classes[-1]  # last class (e.g., "1" or 1)

    auc = None
    if y_proba is not None:
        try:
            if multi:
                auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")
            else:
                auc = roc_auc_score(y_test, y_proba[:, 1])
        except Exception:
            pass

    results = {
        "model": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred, average=avg, pos_label=pos_label),
        "auc": auc,
        "train_time_s": train_time,
        "inference_time_s": inference_time,
        "inference_per_sample_ms": (inference_time / len(X_test)) * 1000,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred),
        "predictions": [str(p) for p in y_pred],  # per-sample preds for significance tests
    }
    return results
