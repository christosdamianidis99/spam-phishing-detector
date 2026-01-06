from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple
import pandas as pd


TEXT_CANDIDATES = [
    "text", "body", "email_body", "emailbody", "message", "content",
    "mail", "email", "email_text", "emailtext", "raw_text", "raw",
    "subject_and_body", "combined", "payload",
]

LABEL_CANDIDATES = [
    "label", "class", "category", "type", "target", "is_phishing",
    "phishing", "spam", "y",
]


def _normalize_colname(name: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_")


def _pick_best_column(columns: list[str], candidates: list[str]) -> Optional[str]:
    """
    Pick the best matching column name from candidates, using normalized matching.
    """
    norm_map = {_normalize_colname(c): c for c in columns}
    norm_cols = set(norm_map.keys())

    # exact normalized match first
    for cand in candidates:
        c = _normalize_colname(cand)
        if c in norm_cols:
            return norm_map[c]

    # substring fallback
    for cand in candidates:
        c = _normalize_colname(cand)
        for col_norm, original in norm_map.items():
            if c in col_norm or col_norm in c:
                return original

    return None


def _coerce_label_to_binary(series: pd.Series) -> Optional[pd.Series]:
    """
    Try to turn a label column into 0/1 phishing labels.
    Returns None if it cannot confidently parse.
    """
    s = series.copy()

    # numeric labels
    if pd.api.types.is_numeric_dtype(s):
        # If values look like {0,1} or {1,0}
        uniq = set(pd.Series(s.dropna().unique()).astype(float).tolist())
        if uniq.issubset({0.0, 1.0}):
            return s.astype(int)
        # Sometimes labels are {0,2} etc. Not safe to guess.
        return None

    # string labels
    s_str = s.astype(str).str.strip().str.lower()

    # common mappings
    mapping = {
        "phishing": 1,
        "phish": 1,
        "malicious": 1,
        "fraud": 1,
        "scam": 1,
        "spam": 1,          # WARNING: some datasets use spam; here we treat as malicious
        "ham": 0,
        "legit": 0,
        "legitimate": 0,
        "benign": 0,
        "normal": 0,
        "not_phishing": 0,
        "not phishing": 0,
        "non_phishing": 0,
        "non phishing": 0,
        "0": 0,
        "1": 1,
        "false": 0,
        "true": 1,
        "no": 0,
        "yes": 1,
    }

    mapped = s_str.map(mapping)
    # If too many unmapped values, refuse
    unmapped_ratio = mapped.isna().mean()
    if unmapped_ratio > 0.2:
        return None

    # fill remaining as NaN and drop later
    return mapped


def _load_one_csv(path: Path) -> Tuple[Optional[pd.DataFrame], dict]:
    info: dict = {"file": str(path.name)}
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as e:
        info["error"] = f"read_csv failed: {e}"
        return None, info

    info["rows"] = int(len(df))
    info["cols"] = list(df.columns)

    text_col = _pick_best_column(df.columns.tolist(), TEXT_CANDIDATES)
    label_col = _pick_best_column(df.columns.tolist(), LABEL_CANDIDATES)

    info["text_col"] = text_col
    info["label_col"] = label_col

    if text_col is None or label_col is None:
        info["error"] = "Could not auto-detect text or label column"
        return None, info

    y = _coerce_label_to_binary(df[label_col])
    if y is None:
        info["error"] = "Label column found but could not be coerced to binary 0/1 safely"
        return None, info

    out = pd.DataFrame(
        {
            "label": y,
            "text": df[text_col].astype(str),
            "source_file": path.name,
        }
    )

    # drop unknown labels
    out = out.dropna(subset=["label"]).copy()
    out["label"] = out["label"].astype(int)

    # basic cleanup
    out["text"] = out["text"].astype(str).str.strip()
    out = out[out["text"].str.len() > 0].reset_index(drop=True)

    info["usable_rows"] = int(len(out))
    info["label_counts"] = out["label"].value_counts().to_dict()
    return out, info


def load_phishing_folder(folder: str | Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder.resolve()}")

    csvs = sorted(folder.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV files found in: {folder.resolve()}")

    frames: list[pd.DataFrame] = []
    infos: list[dict] = []

    for p in csvs:
        df, info = _load_one_csv(p)
        infos.append(info)
        if df is not None and len(df) > 0:
            frames.append(df)

    summary = pd.DataFrame(infos)
    if not frames:
        raise RuntimeError(
            "No usable datasets were detected. Check summary for errors."
        )

    merged = pd.concat(frames, ignore_index=True)
    return merged, summary


if __name__ == "__main__":
    merged, summary = load_phishing_folder("data/raw/phishing")

    print("=== Loader Summary (per file) ===")
    # Print a compact view
    cols_to_show = ["file", "rows", "usable_rows", "text_col", "label_col", "error"]
    existing = [c for c in cols_to_show if c in summary.columns]
    print(summary[existing].to_string(index=False))

    print("\n=== Merged Dataset ===")
    print("Total rows:", len(merged))
    print("Label counts:", merged["label"].value_counts().to_dict())
    print("\nSample rows:")
    print(merged.sample(3, random_state=42)[["label", "source_file", "text"]].to_string(index=False)[:1200])
