import os
import json
import requests
import streamlit as st
from mailparser import MailParser

DEFAULT_API_BASE = "http://api:8000"
API_BASE = os.getenv("SPAM_PHISH_API_BASE", DEFAULT_API_BASE).rstrip("/")


def get_health():
    r = requests.get(f"{API_BASE}/health", timeout=10)
    r.raise_for_status()
    return r.json()


def predict(text: str):
    payload = {"text": text}
    r = requests.post(f"{API_BASE}/predict", json=payload, timeout=20)
    r.raise_for_status()
    return r.json()


def fmt_prob(x):
    try:
        return f"{float(x):.4f}"
    except Exception:
        return str(x)

st.subheader("Upload an email (.eml) (optional)")
uploaded = st.file_uploader("Choose a .eml file", type=["eml"])

if uploaded is not None:
    try:
        raw_bytes = uploaded.read()
        mail = MailParser.from_bytes(raw_bytes)

        subject = (mail.subject or "").strip()
        body = (mail.body or "").strip()

        combined = ""
        if subject:
            combined += f"Subject: {subject}\n\n"
        combined += body

        if combined.strip():
            st.success("Loaded .eml content into the text box.")
            text = combined  # overwrite the text area content
        else:
            st.warning("Could not extract text from this .eml. Try another file.")
    except Exception as e:
        st.error(f"Failed to parse .eml: {e}")

st.set_page_config(page_title="Spam & Phishing Detector", layout="wide")

st.title("Spam & Phishing Detector")
st.caption(f"API base: {API_BASE}")

with st.sidebar:
    st.subheader("Connection")
    st.write("If your API runs elsewhere, set environment variable:")
    st.code('setx SPAM_PHISH_API_BASE "http://127.0.0.1:8001"')
    st.write("Then reopen terminal and run Streamlit again.")

    if st.button("Check API /health"):
        try:
            health = get_health()
            st.success("API is reachable.")
            st.json(health)
        except Exception as e:
            st.error(f"Health check failed: {e}")

st.subheader("Paste message or email text")
default_text = "Your account has been suspended. Verify your identity immediately by clicking the secure link below to restore access."
text = st.text_area("Text to analyze", value=default_text, height=180)

colA, colB = st.columns([1, 1])
with colA:
    run = st.button("Analyze", type="primary")
with colB:
    st.write("")

if run:
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        try:
            result = predict(text)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

        # Top summary
        st.subheader("Result")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Risk level", result.get("risk_level", ""))
        c2.metric("Phishing probability", fmt_prob(result.get("phishing_probability")))
        c3.metric("Spam probability", fmt_prob(result.get("spam_probability")))
        c4.metric("Phishing label / Spam label", f'{result.get("phishing_label")} / {result.get("spam_label")}')

        # Reasons
        st.subheader("Reasons")
        reasons = result.get("reasons", [])
        if reasons:
            for r in reasons:
                st.write(f"- {r}")
        else:
            st.write("No reasons returned.")

        # Thresholds
        st.subheader("Thresholds")
        st.json(result.get("thresholds", {}))

        # Explanations
        st.subheader("Model explanations (top signals)")

        left, right = st.columns(2)

        with left:
            st.markdown("### Spam explanations")
            spam_exp = result.get("spam_explanations", [])
            if spam_exp:
                for e in spam_exp:
                    st.write(
                        f"- **{e.get('feature')}** | contrib={fmt_prob(e.get('contribution'))} | "
                        f"w={fmt_prob(e.get('weight'))} | tfidf={fmt_prob(e.get('value'))}"
                    )
            else:
                st.write("No spam explanations.")

        with right:
            st.markdown("### Phishing explanations")
            phish_exp = result.get("phishing_explanations", [])
            if phish_exp:
                for e in phish_exp:
                    st.write(
                        f"- **{e.get('feature')}** | contrib={fmt_prob(e.get('contribution'))} | "
                        f"w={fmt_prob(e.get('weight'))} | tfidf={fmt_prob(e.get('value'))}"
                    )
            else:
                st.write("No phishing explanations.")

        # Normalized preview
        st.subheader("Normalized preview")
        st.code(result.get("normalized_preview", ""))

        # Raw JSON
        with st.expander("Raw JSON response"):
            st.code(json.dumps(result, indent=2))
