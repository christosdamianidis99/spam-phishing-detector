from __future__ import annotations

from pathlib import Path
import hashlib
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
)

from src.preprocess import batch_normalize
from src.load_phishing_dataset import load_phishing_folder


def _hash_text(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()


def main() -> None:
    df, summary = load_phishing_folder("data/raw/phishing")

    # Ensure correct types
    y = df["label"].astype(int).to_numpy()
    X_raw = df["text"].astype(str).tolist()

    # Normalize
    X = batch_normalize(X_raw)

    # Group by normalized text hash (reduces duplicate leakage)
    groups = np.array([_hash_text(t) for t in X])

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train = [X[i] for i in train_idx]
    X_test = [X[i] for i in test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]

    print("Train size:", len(X_train), "Test size:", len(X_test))
    print("Train label counts:", pd.Series(y_train).value_counts().to_dict())
    print("Test  label counts:", pd.Series(y_test).value_counts().to_dict())

    features = FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=3,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
        ]
    )

    clf = LogisticRegression(
        max_iter=4000,
        class_weight="balanced",
        solver="liblinear",
    )

    model = Pipeline(
        steps=[
            ("features", features),
            ("clf", clf),
        ]
    )

    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    print("\nConfusion matrix:\n", confusion_matrix(y_test, preds))
    print("\nClassification report:\n")
    print(classification_report(y_test, preds, digits=4))

    pr_auc = average_precision_score(y_test, probs)
    roc_auc = roc_auc_score(y_test, probs)

    print(f"\nPR-AUC (Average Precision): {pr_auc:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")

    # Save
    out_dir = Path("models")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phishing_logreg_word+char_tfidf.joblib"
    joblib.dump(model, out_path)
    print(f"\nSaved model to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
