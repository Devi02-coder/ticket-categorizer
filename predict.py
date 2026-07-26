"""
predict.py
----------
Loads the trained model + vectorizer and provides a `TicketPredictor` class
for categorizing new support tickets, complete with confidence scoring,
a human-review flag, and priority detection.

CLI usage:
    python predict.py "My payment failed and the server is down, this is urgent"
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from utils import TextPreprocessor, detect_priority

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "model.pkl"
VECTORIZER_PATH = MODELS_DIR / "vectorizer.pkl"

CONFIDENCE_THRESHOLD = 60.0  # percent


class ModelNotFoundError(Exception):
    """Raised when model.pkl / vectorizer.pkl are missing on disk."""


@dataclass
class PredictionResult:
    """Structured result returned by TicketPredictor.predict()."""

    category: str
    confidence: float
    priority: str
    needs_human_review: bool

    def to_dict(self) -> dict:
        return asdict(self)


class TicketPredictor:
    """
    Wraps the trained classifier + TF-IDF vectorizer to categorize
    free-form ticket text into (category, confidence, priority, review flag).
    """

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        vectorizer_path: Path = VECTORIZER_PATH,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.preprocessor = TextPreprocessor()
        self.model = self._load(model_path, "model")
        self.vectorizer = self._load(vectorizer_path, "vectorizer")

    @staticmethod
    def _load(path: Path, label: str):
        """Load a joblib artifact, raising a clear error if missing."""
        if not path.exists():
            raise ModelNotFoundError(
                f"Could not find {label} at {path}. Run `python train.py` first."
            )
        try:
            return joblib.load(path)
        except Exception as exc:  # noqa: BLE001
            raise ModelNotFoundError(f"Failed to load {label} from {path}: {exc}") from exc

    def predict(self, text: str) -> PredictionResult:
        """
        Predict the category, confidence, and priority for a raw ticket text.

        Args:
            text: Raw ticket text. Can be subject + body concatenated, or
                  just the body — works with any free-form text.

        Returns:
            A PredictionResult with category, confidence (%), priority,
            and whether the ticket needs human review (confidence < 60%).

        Raises:
            ValueError: If the input text is empty or not a string.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input ticket text must be a non-empty string.")

        cleaned = self.preprocessor.clean(text)
        if not cleaned:
            # Text was entirely stopwords/punctuation after cleaning
            cleaned = text.lower()

        vector = self.vectorizer.transform([cleaned])

        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(vector)[0]
            classes = self.model.classes_
            best_idx = int(np.argmax(probabilities))
            category = classes[best_idx]
            confidence = float(probabilities[best_idx]) * 100.0
        else:
            # Fallback for models without predict_proba
            category = self.model.predict(vector)[0]
            confidence = 100.0

        priority = detect_priority(text)
        needs_review = confidence < self.confidence_threshold

        return PredictionResult(
            category=str(category),
            confidence=round(confidence, 2),
            priority=priority,
            needs_human_review=needs_review,
        )


def _format_result(result: PredictionResult) -> str:
    """Human-readable console output for a PredictionResult."""
    lines = [
        f"Predicted Category : {result.category}",
        f"Confidence         : {result.confidence:.2f}%",
        f"Priority           : {result.priority}",
        f"Human Review       : {'Needs Human Review' if result.needs_human_review else 'Not required'}",
    ]
    return "\n".join(lines)


def main(argv: Optional[list] = None) -> None:
    """CLI entry point: `python predict.py "some ticket text"`."""
    argv = argv if argv is not None else sys.argv[1:]

    if not argv:
        print('Usage: python predict.py "<ticket text>"')
        sys.exit(1)

    text = " ".join(argv)

    try:
        predictor = TicketPredictor()
        result = predictor.predict(text)
    except (ModelNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)

    print(_format_result(result))


if __name__ == "__main__":
    main()
