"""
train_bert.py
Fine-tunes a DistilBERT model on the fake/real news classification task.
GPU strongly recommended. Saves the fine-tuned model to models/bert_model/.
"""

import pandas as pd
import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from sklearn.metrics import accuracy_score, f1_score

DATA_DIR = "data"
MODELS_DIR = "models"
MODEL_NAME = "distilbert-base-uncased"


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds),
    }


def main():
    train_df = pd.read_csv(f"{DATA_DIR}/processed_train.csv")
    test_df = pd.read_csv(f"{DATA_DIR}/processed_test.csv")

    # Use a subset for faster iteration; remove .sample() for full training
    train_df = train_df.sample(n=min(8000, len(train_df)), random_state=42)
    test_df = test_df.sample(n=min(2000, len(test_df)), random_state=42)

    train_ds = Dataset.from_pandas(train_df[["content", "label"]])
    test_ds = Dataset.from_pandas(test_df[["content", "label"]])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(batch["content"], padding="max_length", truncation=True, max_length=256)

    train_ds = train_ds.map(tokenize, batched=True)
    test_ds = test_ds.map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    args = TrainingArguments(
        output_dir=f"{MODELS_DIR}/bert_checkpoints",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        load_best_model_at_end=True,
        logging_steps=50,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()
    print(metrics)

    model.save_pretrained(f"{MODELS_DIR}/bert_model")
    tokenizer.save_pretrained(f"{MODELS_DIR}/bert_model")
    print(f"Saved fine-tuned BERT model to {MODELS_DIR}/bert_model")


if __name__ == "__main__":
    main()
