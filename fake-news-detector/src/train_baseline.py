"""
train_baseline.py
Trains a TF-IDF + Logistic Regression baseline classifier and saves the
fitted vectorizer + model to models/.
"""

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = "data"
MODELS_DIR = "models"


def main():
    train_df = pd.read_csv(f"{DATA_DIR}/processed_train.csv")
    test_df = pd.read_csv(f"{DATA_DIR}/processed_test.csv")

    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(train_df["content"])
    X_test = vectorizer.transform(test_df["content"])

    y_train = train_df["label"]
    y_test = test_df["label"]

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print(classification_report(y_test, preds, target_names=["fake", "real"]))

    cm = confusion_matrix(y_test, preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["fake", "real"], yticklabels=["fake", "real"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Baseline Confusion Matrix")
    plt.tight_layout()
    plt.savefig(f"{MODELS_DIR}/baseline_confusion_matrix.png")
    print(f"Saved confusion matrix to {MODELS_DIR}/baseline_confusion_matrix.png")

    joblib.dump(model, f"{MODELS_DIR}/baseline_model.joblib")
    joblib.dump(vectorizer, f"{MODELS_DIR}/tfidf_vectorizer.joblib")
    print(f"Saved model + vectorizer to {MODELS_DIR}/")


if __name__ == "__main__":
    main()
