from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.preprocess import batch_normalize
from src.load_sms_dataset import load_sms_spam_collection



def main() -> None:
    dataset_path = Path("data/raw/sms_spam/SMSSpamCollection")
    df = load_sms_spam_collection(dataset_path)

    y = (df["label"] == "spam").astype(int).to_numpy()
    X = df["text"].astype(str).tolist()
    X = batch_normalize(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Combine word n-grams + char n-grams
    features = FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
        ]
    )

    clf = LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        n_jobs=None,  # keep None for Windows compatibility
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

    print("Confusion matrix:\n", confusion_matrix(y_test, preds))
    print("\nClassification report:\n")
    print(classification_report(y_test, preds, digits=4))

    # Useful ranking metrics (more meaningful than accuracy for imbalanced data)
    pr_auc = average_precision_score(y_test, probs)
    try:
        roc_auc = roc_auc_score(y_test, probs)
    except ValueError:
        roc_auc = float("nan")

    print(f"\nPR-AUC (Average Precision): {pr_auc:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")

    # Show a few highest-risk examples
    top_idx = np.argsort(-probs)[:5]
    print("\nTop 5 highest predicted spam probabilities (index, prob, true_label):")
    for i in top_idx:
        print(i, f"{probs[i]:.4f}", int(y_test[i]))

    out_dir = Path("models")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "sms_spam_logreg_word+char_tfidf.joblib"
    joblib.dump(model, out_path)
    print(f"\nSaved model to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
