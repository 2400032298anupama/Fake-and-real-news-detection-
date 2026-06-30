"""
predict.py
Simple CLI to classify a piece of text as fake or real using the trained
TF-IDF + Logistic Regression baseline model.

Usage:
    python src/predict.py --text "Some news article text here"
"""

import argparse
import joblib
from preprocess import clean_text

MODELS_DIR = "models"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, required=True, help="Article text to classify")
    args = parser.parse_args()

    model = joblib.load(f"{MODELS_DIR}/baseline_model.joblib")
    vectorizer = joblib.load(f"{MODELS_DIR}/tfidf_vectorizer.joblib")

    cleaned = clean_text(args.text)
    X = vectorizer.transform([cleaned])

    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0]

    label = "REAL" if pred == 1 else "FAKE"
    confidence = proba[pred] * 100

    print(f"\nPrediction: {label}")
    print(f"Confidence: {confidence:.1f}%")


if __name__ == "__main__":
    main()
