"""
streamlit_app.py
Simple web demo for the fake news detector.

Run with:
    streamlit run app/streamlit_app.py
"""

import sys
import os
import joblib
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from preprocess import clean_text  # noqa: E402

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

st.set_page_config(page_title="Fake News Detector", page_icon="📰")
st.title("📰 AI-Powered Fake News Detector")
st.write(
    "Paste a news headline or article below to see whether the model "
    "predicts it as **real** or **fake**, with a confidence score."
)

st.warning(
    "This model detects writing style and lexical patterns, not factual "
    "truth. Treat predictions as a signal, not a verdict."
)


@st.cache_resource
def load_model():
    model = joblib.load(f"{MODELS_DIR}/baseline_model.joblib")
    vectorizer = joblib.load(f"{MODELS_DIR}/tfidf_vectorizer.joblib")
    return model, vectorizer


text_input = st.text_area("Article text", height=200, placeholder="Paste article text here...")

if st.button("Classify", type="primary") and text_input.strip():
    try:
        model, vectorizer = load_model()
        cleaned = clean_text(text_input)
        X = vectorizer.transform([cleaned])
        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0]

        label = "REAL ✅" if pred == 1 else "FAKE ⚠️"
        confidence = proba[pred] * 100

        st.subheader(f"Prediction: {label}")
        st.metric("Confidence", f"{confidence:.1f}%")
        st.progress(int(confidence))
    except FileNotFoundError:
        st.error(
            "Model files not found. Run `python src/preprocess.py` and "
            "`python src/train_baseline.py` first."
        )
