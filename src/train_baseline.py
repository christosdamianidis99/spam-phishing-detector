from __future__ import annotations

from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from src.preprocess import batch_normalize
from src.load_sms_dataset import load_sms_spam_collection



def main() -> None:
    dataset_path = Path("data/raw/sms_spam/SMSSpamCollection")
    df = load_sms_spam_collection(dataset_path)

    # Label encode: spam=1, ham=0
    y = (df["label"] == "spam").astype(int)
    X = df["text"].astype(str)

    # Normalize text
    X_norm = batch_normalize(X.tolist())

    # Stratified split (keeps spam ratio)
    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y, test_size=0.2, random_state=42, stratify=y
    )

    # Strong baseline: word + char n-grams
    # LinearSVC is fast and very strong for spam.
    model = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            ("clf", LinearSVC()),
        ]
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    print("Confusion matrix:\n", confusion_matrix(y_test, preds))
    print("\nClassification report:\n")
    print(classification_report(y_test, preds, digits=4))

    # Save model
    out_dir = Path("models")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "sms_spam_linearsvc_word_tfidf.joblib"
    joblib.dump(model, out_path)
    print(f"\nSaved model to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
