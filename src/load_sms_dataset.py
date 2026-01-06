from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_sms_spam_collection(path: str | Path) -> pd.DataFrame:
    """
    Loads the UCI SMS Spam Collection dataset.

    Expected format (tab-separated, no header):
        label \t text
    label is: 'ham' or 'spam'
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path.resolve()}")

    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "text"],
        encoding="utf-8",
        quoting=3,  # csv.QUOTE_NONE equivalent without importing csv
        on_bad_lines="skip",
    )

    # Basic sanity cleaning
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str)

    valid = df["label"].isin(["ham", "spam"])
    df = df.loc[valid].reset_index(drop=True)

    return df


if __name__ == "__main__":
    dataset_path = Path("data/raw/sms_spam/SMSSpamCollection")
    df = load_sms_spam_collection(dataset_path)

    print("Rows:", len(df))
    print(df["label"].value_counts())
    print()
    print("Example row:")
    print(df.iloc[0].to_dict())
