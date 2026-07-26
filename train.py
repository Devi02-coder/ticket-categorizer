"""
train.py
--------
Trains ticket-category classifiers for the Auto Email / Ticket Categorizer.

Pipeline:
    1. Load dataset/tickets.csv
    2. Preprocess text (utils.TextPreprocessor)
    3. Vectorize with TF-IDF
    4. Train Multinomial Naive Bayes AND Logistic Regression
    5. Evaluate both (accuracy, precision, recall, F1, classification report,
       confusion matrix)
    6. Automatically select the better-performing model
    7. Persist model.pkl and vectorizer.pkl with joblib

Run:
    python train.py
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from utils import TextPreprocessor, combine_subject_body

# --------------------------------------------------------------------------- #
# Paths / constants
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "tickets.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "model.pkl"
VECTORIZER_PATH = MODELS_DIR / "vectorizer.pkl"
LABEL_INFO_PATH = MODELS_DIR / "model_info.pkl"

RANDOM_STATE = 42
TEST_SIZE = 0.25


@dataclass
class EvalResult:
    """Container for a single model's evaluation metrics."""

    name: str
    model: object
    accuracy: float
    precision: float
    recall: float
    f1: float
    report: str
    confusion: object


class DatasetError(Exception):
    """Raised when the dataset cannot be loaded or is malformed."""


def load_dataset(path: Path) -> pd.DataFrame:
    """
    Load and validate the tickets dataset.

    Args:
        path: Path to tickets.csv.

    Returns:
        A validated pandas DataFrame with columns [subject, body, category].

    Raises:
        DatasetError: If the file is missing or required columns are absent.
    """
    if not path.exists():
        raise DatasetError(
            f"Dataset not found at {path}. Run dataset/generate_dataset.py first "
            "or provide your own tickets.csv with columns: subject, body, category."
        )

    try:
        df = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001 - surface a clear, actionable error
        raise DatasetError(f"Failed to read dataset CSV: {exc}") from exc

    required_cols = {"subject", "body", "category"}
    missing = required_cols - set(df.columns)
    if missing:
        raise DatasetError(f"Dataset is missing required columns: {missing}")

    df = df.dropna(subset=["category"]).reset_index(drop=True)
    if df.empty:
        raise DatasetError("Dataset is empty after dropping rows with no category.")

    return df


def build_features(df: pd.DataFrame, preprocessor: TextPreprocessor) -> pd.Series:
    """Combine subject+body and apply the full text cleaning pipeline."""
    combined = df.apply(
        lambda row: combine_subject_body(row["subject"], row["body"]), axis=1
    )
    return combined.apply(preprocessor.clean)


def evaluate_model(name: str, model, X_test, y_test) -> EvalResult:
    """Compute the full evaluation-metric suite for a fitted model."""
    y_pred = model.predict(X_test)
    return EvalResult(
        name=name,
        model=model,
        accuracy=accuracy_score(y_test, y_pred),
        precision=precision_score(y_test, y_pred, average="weighted", zero_division=0),
        recall=recall_score(y_test, y_pred, average="weighted", zero_division=0),
        f1=f1_score(y_test, y_pred, average="weighted", zero_division=0),
        report=classification_report(y_test, y_pred, zero_division=0),
        confusion=confusion_matrix(y_test, y_pred),
    )


def print_evaluation(result: EvalResult) -> None:
    """Pretty-print a single model's evaluation results."""
    print(f"\n{'=' * 60}")
    print(f"Model: {result.name}")
    print(f"{'=' * 60}")
    print(f"Accuracy : {result.accuracy:.4f}")
    print(f"Precision: {result.precision:.4f}")
    print(f"Recall   : {result.recall:.4f}")
    print(f"F1 Score : {result.f1:.4f}")
    print("\nClassification Report:")
    print(result.report)
    print("Confusion Matrix:")
    print(result.confusion)


def select_best_model(results: Tuple[EvalResult, EvalResult]) -> EvalResult:
    """Pick the model with the higher weighted F1 score (tie-break: accuracy)."""
    return max(results, key=lambda r: (r.f1, r.accuracy))


def main() -> None:
    """End-to-end training entry point."""
    print("Loading dataset...")
    try:
        df = load_dataset(DATASET_PATH)
    except DatasetError as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)

    print(f"Loaded {len(df)} tickets across {df['category'].nunique()} categories.")
    print(df["category"].value_counts().to_string())

    print("\nPreprocessing text (lowercase, punctuation removal, stopwords, "
          "stemming, lemmatization)...")
    preprocessor = TextPreprocessor()
    X_text = build_features(df, preprocessor)
    y = df["category"]

    print("Splitting train/test sets...")
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    print("Vectorizing with TF-IDF...")
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.9,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    print("\nTraining Multinomial Naive Bayes...")
    nb_model = MultinomialNB(alpha=0.1)
    nb_model.fit(X_train, y_train)
    nb_result = evaluate_model("Multinomial Naive Bayes", nb_model, X_test, y_test)

    print("Training Logistic Regression...")
    lr_model = LogisticRegression(
        max_iter=2000, C=5.0, random_state=RANDOM_STATE
    )
    lr_model.fit(X_train, y_train)
    lr_result = evaluate_model("Logistic Regression", lr_model, X_test, y_test)

    print_evaluation(nb_result)
    print_evaluation(lr_result)

    best = select_best_model((nb_result, lr_result))
    print(f"\n{'#' * 60}")
    print(f"Best model selected: {best.name} "
          f"(accuracy={best.accuracy:.4f}, f1={best.f1:.4f})")
    print(f"{'#' * 60}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best.model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(
        {
            "model_name": best.name,
            "classes": list(best.model.classes_),
            "accuracy": best.accuracy,
            "f1": best.f1,
        },
        LABEL_INFO_PATH,
    )

    print(f"\nSaved model      -> {MODEL_PATH}")
    print(f"Saved vectorizer -> {VECTORIZER_PATH}")
    print(f"Saved model info -> {LABEL_INFO_PATH}")


if __name__ == "__main__":
    main()
