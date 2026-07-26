"""
utils.py
--------
Shared utility functions used across the Auto Email / Ticket Categorizer
project: text preprocessing, priority detection, and small helper classes.

Kept dependency-light and framework-agnostic so it can be imported by
train.py, predict.py, and app.py without circular imports.
"""

from __future__ import annotations

import re
import string
from functools import lru_cache
from typing import List

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize


# --------------------------------------------------------------------------- #
# NLTK resource bootstrap
# --------------------------------------------------------------------------- #
_REQUIRED_NLTK_RESOURCES = [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
]


def ensure_nltk_resources() -> None:
    """
    Download required NLTK corpora if they are not already present locally.

    This makes the project runnable on a fresh machine with a single command
    (no manual `nltk.download(...)` step required by the user).
    """
    for resource_path, package_name in _REQUIRED_NLTK_RESOURCES:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)


ensure_nltk_resources()


# --------------------------------------------------------------------------- #
# Priority detection
# --------------------------------------------------------------------------- #
HIGH_PRIORITY_KEYWORDS: List[str] = [
    "urgent",
    "critical",
    "server down",
    "payment failed",
    "not working",
    "error",
    "asap",
]


def detect_priority(text: str) -> str:
    """
    Detect ticket priority based on the presence of urgency keywords.

    Args:
        text: Raw ticket text (subject + body recommended for best recall).

    Returns:
        "HIGH" if any urgency keyword is present (case-insensitive),
        otherwise "NORMAL".
    """
    if not isinstance(text, str) or not text.strip():
        return "NORMAL"

    lowered = text.lower()
    for keyword in HIGH_PRIORITY_KEYWORDS:
        if keyword in lowered:
            return "HIGH"
    return "NORMAL"


# --------------------------------------------------------------------------- #
# Text preprocessing
# --------------------------------------------------------------------------- #
class TextPreprocessor:
    """
    Encapsulates the full NLP preprocessing pipeline used before
    TF-IDF vectorization:

        1. Lowercasing
        2. Punctuation / digit / special-character removal
        3. Tokenization
        4. Stopword removal
        5. Stemming (Porter Stemmer)
        6. Lemmatization (WordNet Lemmatizer)

    Both stemming and lemmatization are applied (stemming first, then
    lemmatization on the stemmed tokens) to satisfy the assessment
    requirement that both techniques be demonstrated, while still
    producing clean, normalized tokens for the vectorizer.
    """

    def __init__(self) -> None:
        self._stop_words = set(stopwords.words("english"))
        self._stemmer = PorterStemmer()
        self._lemmatizer = WordNetLemmatizer()
        self._punct_table = str.maketrans("", "", string.punctuation)

    def clean(self, text: str) -> str:
        """
        Run the full preprocessing pipeline on a single piece of text.

        Args:
            text: Raw input text (e.g. ticket subject + body).

        Returns:
            A cleaned, space-joined string of processed tokens, ready to be
            fed into a TfidfVectorizer.
        """
        if not isinstance(text, str):
            return ""

        # 1. Lowercase
        text = text.lower()

        # 2. Remove URLs / emails / digits, then punctuation
        text = re.sub(r"http\S+|www\S+|\S+@\S+", " ", text)
        text = re.sub(r"\d+", " ", text)
        text = text.translate(self._punct_table)
        text = re.sub(r"\s+", " ", text).strip()

        # 3. Tokenize
        tokens = word_tokenize(text)

        # 4. Stopword removal (keep tokens with length > 1)
        tokens = [t for t in tokens if t not in self._stop_words and len(t) > 1]

        # 5. Stemming
        tokens = [self._stemmer.stem(t) for t in tokens]

        # 6. Lemmatization (applied on top of stemmed tokens)
        tokens = [self._lemmatizer.lemmatize(t) for t in tokens]

        return " ".join(tokens)

    @lru_cache(maxsize=4096)
    def clean_cached(self, text: str) -> str:
        """Cached variant of `clean`, useful for repeated predict() calls."""
        return self.clean(text)


def combine_subject_body(subject: str, body: str) -> str:
    """
    Combine subject and body into a single text field for modeling.
    Subject is repeated to give it slightly more weight, since subjects
    tend to be short but highly informative for categorization.
    """
    subject = subject or ""
    body = body or ""
    return f"{subject} {subject} {body}".strip()
