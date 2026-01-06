from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import precision_recall_curve

from src.preprocess import batch_normalize
from src.load_phishing_dataset import load_phishing_folder

THRESHOLDS_PATH = Path("config/thresholds.json")


def _hash_text(s: str) -> str:
    import hashlib
    return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()


def choose_threshold_for_precision(y_true: np.ndarray, probs: np.ndarray, target_precision: float) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probs)
    # precision/recall arrays are length n+1, thresholds length n
    # Align by using precision[:-1] and recall[:-1] with thresholds
    precision = precision[:-1]
    recall = recall[:-1]

    ok = np.where(precision >= target_precision)[0]
    if len(ok) == 0:
        # fallback: highest threshold (most conservative)
        return float(thresholds.max())

    # Among thresholds meeting precision, choose the one with best recall
    best_idx = ok[np.argmax(recall[ok])]
    return float(thresholds[best_idx])


def choose_threshold_for_recall(y_true: np.ndarray, probs: np.ndarray, target_recall: float) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probs)
    precision = precision[:-1]
    recall = recall[:-1]

    ok = np.where(recall >= target_recall)[0]
    if len(ok) == 0:
        # fallback: lowest threshold (most sensitive)
        return float(thresholds.min())

    # Among thresholds meeting recall, choose the one with best precision
    best_idx = ok[np.argmax(precision[ok])]
    return float(thresholds[best_idx])


def main() -> None:
    # Load model
    import joblib
    model = joblib.load("models/phishing_logreg_word+char_tfidf.joblib")

    # Recreate the same split logic as training
    df, _ = load_phishing_folder("data/raw/phishing")
    y = df["label"].astype(int).to_numpy()
    X = batch_normalize(df["text"].astype(str).tolist())
    groups = np.array([_hash_text(t) for t in X])

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    _, test_idx = next(splitter.split(X, y, groups=groups))

    X_test = [X[i] for i in test_idx]
    y_test = y[test_idx]

    probs = model.predict_proba(X_test)[:, 1]

    danger = choose_threshold_for_precision(y_test, probs, target_precision=0.999)
    review = choose_threshold_for_recall(y_test, probs, target_recall=0.995)
    

    # Make sure review <= danger
    review = min(review, danger)

    # Load existing thresholds and update phishing
    data = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
    data["phishing"]["review"] = round(float(review), 4)
    data["phishing"]["danger"] = round(float(danger), 4)

    THRESHOLDS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")

    # Print report
    print("Updated config/thresholds.json (phishing):")
    print("review =", data["phishing"]["review"])
    print("danger =", data["phishing"]["danger"])

    # Quick check at those thresholds
    preds_review = (probs >= review).astype(int)
    preds_danger = (probs >= danger).astype(int)

    def pr(yhat):
        tp = int(((yhat == 1) & (y_test == 1)).sum())
        fp = int(((yhat == 1) & (y_test == 0)).sum())
        fn = int(((yhat == 0) & (y_test == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        return tp, fp, fn, prec, rec

    tp, fp, fn, prec, rec = pr(preds_review)
    print("\nAt REVIEW threshold:")
    print("TP, FP, FN =", tp, fp, fn)
    print(f"precision={prec:.4f} recall={rec:.4f}")

    tp, fp, fn, prec, rec = pr(preds_danger)
    print("\nAt DANGER threshold:")
    print("TP, FP, FN =", tp, fp, fn)
    print(f"precision={prec:.4f} recall={rec:.4f}")


if __name__ == "__main__":
    main()
