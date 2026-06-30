# AI-Powered Fake News Detector

A machine learning project that classifies news articles as **real** or **fake**, using both classical NLP (TF-IDF + Logistic Regression) and a deep learning approach (fine-tuned DistilBERT), with explainability built in via LIME.

## Overview

This project compares a fast, interpretable baseline against a stronger transformer-based model, and is explicit about what these models actually learn: lexical and stylistic patterns common to each source, not ground-truth factual accuracy. See **Limitations** below.

## Dataset

Uses the [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) (Kaggle), ~40k labeled articles (`Fake.csv` / `True.csv`).

Download the CSVs and place them in `data/`:
```
data/Fake.csv
data/True.csv
```

## Project Structure
```
fake-news-detector/
├── README.md
├── requirements.txt
├── .gitignore
├── data/              # place Fake.csv / True.csv here (gitignored)
├── notebooks/         # exploratory analysis
├── src/
│   ├── preprocess.py      # cleaning + train/test split
│   ├── train_baseline.py  # TF-IDF + Logistic Regression
│   ├── train_bert.py      # DistilBERT fine-tuning
│   ├── explain.py         # LIME explanations
│   └── predict.py         # CLI prediction on new text
├── models/             # saved model artifacts (gitignored)
└── app/
    └── streamlit_app.py   # simple web demo
```

## Setup

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

1. Preprocess data:
   ```bash
   python src/preprocess.py
   ```
2. Train baseline model:
   ```bash
   python src/train_baseline.py
   ```
3. Train BERT model (optional, slower, GPU recommended):
   ```bash
   python src/train_bert.py
   ```
4. Predict on new text:
   ```bash
   python src/predict.py --text "Your article text here"
   ```
5. Run the web demo:
   ```bash
   streamlit run app/streamlit_app.py
   ```

## Results

| Model | Accuracy | F1 |
|---|---|---|
| TF-IDF + Logistic Regression | _fill in after training_ | _fill in_ |
| DistilBERT (fine-tuned) | _fill in_ | _fill in_ |

Add a confusion matrix image here after training.

## Limitations

These models primarily detect **writing style and source-specific patterns**, not factual truth. A well-written fabricated article can fool them, and a poorly written genuine article can be misflagged. Accuracy also tends to drop significantly when testing on a dataset different from the one trained on (e.g. training on this Kaggle set and testing on LIAR), since the model is partly memorizing source style rather than learning generalizable truthfulness signals. This is discussed further in `notebooks/`.

## License

MIT
