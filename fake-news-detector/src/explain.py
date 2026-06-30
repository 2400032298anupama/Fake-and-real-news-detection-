"""
explain.py
Uses LIME to explain individual predictions from the TF-IDF baseline model,
showing which words pushed the prediction toward fake vs real.
"""

import joblib
import argparse
from lime.lime_text import LimeTextExplainer

MODELS_DIR = "models"
CLASS_NAMES = ["fake", "real"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, required=True, help="Article text to explain")
    args = parser.parse_args()

    model = joblib.load(f"{MODELS_DIR}/baseline_model.joblib")
    vectorizer = joblib.load(f"{MODELS_DIR}/tfidf_vectorizer.joblib")

    def predict_proba(texts):
        X = vectorizer.transform(texts)
        return model.predict_proba(X)

    explainer = LimeTextExplainer(class_names=CLASS_NAMES)
    exp = explainer.explain_instance(args.text, predict_proba, num_features=10)

    print("\nTop contributing words:")
    for word, weight in exp.as_list():
        direction = "real" if weight > 0 else "fake"
        print(f"  {word:20s} {weight:+.4f}  (pushes toward '{direction}')")

    exp.save_to_file(f"{MODELS_DIR}/lime_explanation.html")
    print(f"\nSaved full visual explanation to {MODELS_DIR}/lime_explanation.html")


if __name__ == "__main__":
    main()
