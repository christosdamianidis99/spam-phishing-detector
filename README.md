# Spam & Phishing Detector (ML + FastAPI)

A deployable NLP classifier that detects **spam** and **phishing intent** with:
- Probability scores
- Risk policy (**safe / review / danger**) using configurable thresholds
- Explainability (top contributing TF-IDF n-grams)

## Features
- **Spam model**: TF-IDF (word + char n-grams) + Logistic Regression (probabilities)
- **Phishing model**: TF-IDF (word + char n-grams) + Logistic Regression trained on multiple email corpora
- **Risk policy**:
  - safe: below `review`
  - review: between `review` and `danger`
  - danger: above `danger`
- **Explainability**: returns top positive feature contributions for each model

## API
- `GET /health`  
  Returns status + model paths + thresholds.
- `POST /predict`  
  Input: `{ "text": "..." }`  
  Output: spam + phishing probabilities, labels, risk level, reasons, and explanations.

Swagger UI: `http://127.0.0.1:8000/docs`

## Run locally (Python)
1. Install deps:
   ```bash
   pip install -r requirements.txt
Production mode:
   uvicorn src.api:app --host 0.0.0.0 --port 8000

## Run UI + API with Docker Compose

Start everything:
```bash
docker compose up --build

