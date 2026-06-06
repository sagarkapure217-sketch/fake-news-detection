"""
preprocess.py
=============
Text preprocessing pipeline for Fake News Detection.

Steps:
  1. Lowercase
  2. Remove punctuation & special characters
  3. Tokenization
  4. Stopword removal
  5. Rejoin tokens into a clean string (ready for TF-IDF)
"""

import re
import string
import nltk

# ── Download required NLTK data (runs once) ──────────────────────────────────
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# ── Stopword set ──────────────────────────────────────────────────────────────
STOP_WORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    """
    Full preprocessing pipeline for a raw news article string.

    Parameters
    ----------
    text : str
        Raw news article text.

    Returns
    -------
    str
        Cleaned, normalised text ready for TF-IDF vectorisation.
    """
    if not isinstance(text, str) or text.strip() == "":
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)

    # 3. Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # 4. Remove punctuation & special characters (keep letters and spaces)
    text = re.sub(r"[^a-z\s]", "", text)

    # 5. Collapse multiple whitespace into a single space
    text = re.sub(r"\s+", " ", text).strip()

    # 6. Tokenize
    tokens = word_tokenize(text)

    # 7. Remove stopwords and very short tokens (length <= 2)
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]

    # 8. Rejoin into a clean string
    return " ".join(tokens)


def preprocess_series(series):
    """
    Apply clean_text() to every element of a pandas Series.

    Parameters
    ----------
    series : pd.Series
        Series of raw news article strings.

    Returns
    -------
    pd.Series
        Series of cleaned strings.
    """
    return series.fillna("").apply(clean_text)
