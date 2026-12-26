import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", re.IGNORECASE)
CURRENCY_RE = re.compile(r"[$€£₹¥]")
NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
HTML_TAG_RE = re.compile(r"<[^>]+>")
NON_WORD_RE = re.compile(r"[^a-z0-9\s_]")
MULTI_SPACE_RE = re.compile(r"\s+")


def clean_email_text(text: str) -> str:
    """Normalize raw email text while preserving spam-relevant patterns."""
    if not isinstance(text, str):
        return ""

    text = HTML_TAG_RE.sub(" ", text)
    text = URL_RE.sub(" urltoken ", text)
    text = EMAIL_RE.sub(" emailtoken ", text)
    text = CURRENCY_RE.sub(" currencytoken ", text)
    text = NUMBER_RE.sub(" numtoken ", text)
    text = re.sub(r"^\s*subject\s*:\s*", "", text, flags=re.IGNORECASE)

    text = text.lower()
    text = NON_WORD_RE.sub(" ", text)
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    return text


class TextSeriesCleaner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [clean_email_text(text) for text in X]


class StructuralFeatureExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for raw in X:
            text = raw if isinstance(raw, str) else ""
            length = len(text)
            letters = sum(1 for c in text if c.isalpha())
            upper_letters = sum(1 for c in text if c.isupper())

            url_count = len(URL_RE.findall(text))
            currency_count = len(CURRENCY_RE.findall(text))
            exclamation_count = text.count("!")
            upper_ratio = upper_letters / max(letters, 1)
            log_length = np.log1p(length)

            rows.append([
                url_count,
                currency_count,
                exclamation_count,
                upper_ratio,
                log_length,
            ])
        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features=None):
        return np.array([
            "url_count",
            "currency_count",
            "exclamation_count",
            "upper_ratio",
            "log_length",
        ])