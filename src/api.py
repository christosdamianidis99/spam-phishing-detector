from __future__ import annotations

import json
from pathlib import Path
import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field
from src.explain import explain_logreg_tfidf_union
from fastapi.middleware.cors import CORSMiddleware

from src.preprocess import normalize

SPAM_MODEL_PATH = Path("models/sms_spam_logreg_word+char_tfidf.joblib")
PHISHING_MODEL_PATH = Path("models/phishing_logreg_word+char_tfidf.joblib")
THRESHOLDS_PATH = Path("config/thresholds.json")

app = FastAPI(
    title="Spam & Phishing Detector",
    version="0.3.0",
    description="Probability-based spam + phishing intent detection with risk policy",
)
# CORS: allow the static UI to call this API from the browser.
# For production, restrict to your Netlify domain.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:9999",
        "http://localhost:9999",
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw email or message text")


class PredictResponse(BaseModel):
    spam_probability: float
    phishing_probability: float
    spam_label: str
    phishing_label: str
    risk_level: str
    reasons: list[str]
    thresholds: dict
    spam_explanations: list[dict]
    phishing_explanations: list[dict]
    normalized_preview: str




def _load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path.resolve()}")
    return joblib.load(path)


def _load_thresholds(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Thresholds config not found: {path.resolve()}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Minimal validation
    for key in ["spam", "phishing"]:
        if key not in data or "review" not in data[key] or "danger" not in data[key]:
            raise ValueError(f"Invalid thresholds.json structure for '{key}'")
        if not (0.0 <= data[key]["review"] <= 1.0 and 0.0 <= data[key]["danger"] <= 1.0):
            raise ValueError(f"Thresholds must be in [0,1] for '{key}'")
        if data[key]["review"] > data[key]["danger"]:
            raise ValueError(f"'review' must be <= 'danger' for '{key}'")

    return data


spam_model = _load_model(SPAM_MODEL_PATH)
phishing_model = _load_model(PHISHING_MODEL_PATH)


def _policy_label(prob: float, review: float, danger: float, low_label: str, high_label: str) -> str:
    return high_label if prob >= review else low_label


def _risk_level(spam_prob: float, phishing_prob: float, thr: dict) -> str:
    s_rev, s_dan = thr["spam"]["review"], thr["spam"]["danger"]
    p_rev, p_dan = thr["phishing"]["review"], thr["phishing"]["danger"]

    # Danger if either is very high
    if spam_prob >= s_dan or phishing_prob >= p_dan:
        return "danger"

    # Review if either is medium-high
    if spam_prob >= s_rev or phishing_prob >= p_rev:
        return "review"

    return "safe"


def _reasons(text_norm: str, spam_prob: float, phishing_prob: float, thr: dict) -> list[str]:
    reasons: list[str] = []

    if "[url]" in text_norm:
        reasons.append("Contains a link token ([URL]).")
    if "[email]" in text_norm:
        reasons.append("Contains an email token ([EMAIL]).")
    if "[money]" in text_norm:
        reasons.append("Contains money-related token ([MONEY]).")

    # Simple intent keywords (lightweight, transparent)
    phishing_keywords = ["verify", "password", "login", "account", "suspended", "confirm", "identity", "urgent", "immediately"]
    if any(k in text_norm for k in phishing_keywords):
        reasons.append("Contains common phishing-intent keywords (verify/login/account/urgent).")

    # Model-driven reasons
    if phishing_prob >= thr["phishing"]["danger"]:
        reasons.append("Phishing probability is above danger threshold.")
    elif phishing_prob >= thr["phishing"]["review"]:
        reasons.append("Phishing probability is above review threshold.")

    if spam_prob >= thr["spam"]["danger"]:
        reasons.append("Spam probability is above danger threshold.")
    elif spam_prob >= thr["spam"]["review"]:
        reasons.append("Spam probability is above review threshold.")

    return reasons[:6]


@app.get("/health")
def health():
    thr = _load_thresholds(THRESHOLDS_PATH)
    return {
        "status": "ok",
        "spam_model": str(SPAM_MODEL_PATH),
        "phishing_model": str(PHISHING_MODEL_PATH),
        "thresholds": thr,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    thr = _load_thresholds(THRESHOLDS_PATH)

    text_norm = normalize(req.text)

    spam_prob = float(spam_model.predict_proba([text_norm])[0, 1])
    phishing_prob = float(phishing_model.predict_proba([text_norm])[0, 1])
    spam_exp = explain_logreg_tfidf_union(spam_model, text_norm, top_k=8)
    phish_exp = explain_logreg_tfidf_union(phishing_model, text_norm, top_k=8)

    spam_explanations = [
        {"feature": e.feature, "weight": e.weight, "value": e.value, "contribution": e.contribution}
        for e in spam_exp
    ]
    phishing_explanations = [
        {"feature": e.feature, "weight": e.weight, "value": e.value, "contribution": e.contribution}
        for e in phish_exp
    ]

    spam_label = _policy_label(
        spam_prob,
        review=thr["spam"]["review"],
        danger=thr["spam"]["danger"],
        low_label="ham",
        high_label="spam",
    )
    phishing_label = _policy_label(
        phishing_prob,
        review=thr["phishing"]["review"],
        danger=thr["phishing"]["danger"],
        low_label="legitimate",
        high_label="phishing",
    )

    risk = _risk_level(spam_prob, phishing_prob, thr)
    reasons = _reasons(text_norm, spam_prob, phishing_prob, thr)

    return PredictResponse(
        spam_probability=spam_prob,
        phishing_probability=phishing_prob,
        spam_label=spam_label,
        phishing_label=phishing_label,
        risk_level=risk,
        reasons=reasons,
        thresholds=thr,
        spam_explanations=spam_explanations,
        phishing_explanations=phishing_explanations,
        normalized_preview=text_norm[:300],
    )
