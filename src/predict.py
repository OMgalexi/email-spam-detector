import json
import joblib
import numpy as np
from src.config import METRICS_PATH, MODEL_PATH


def load_artifacts():
    pipeline = joblib.load(MODEL_PATH)
    threshold = 0.5
    if METRICS_PATH.exists():
        meta = json.loads(METRICS_PATH.read_text())
        threshold = float(meta.get("threshold", 0.5))
    return pipeline, threshold


def _top_contributing_terms(pipeline, text: str, top_k: int = 8):
    """Return top words/features pushing this email toward Spam or Ham."""
    clf = pipeline.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return []

    features = pipeline.named_steps["features"]
    transformers = dict(features.transformer_list)
    tfidf = transformers["text_tfidf"].named_steps["tfidf"]
    structural_names = transformers["structural"].named_steps["stats"].get_feature_names_out()
    feature_names = np.concatenate([tfidf.get_feature_names_out(), structural_names])

    row = features.transform([text])
    row_vec = row.toarray()[0] if hasattr(row, "toarray") else np.asarray(row)[0]
    coefs = clf.coef_[0]
    contributions = row_vec * coefs

    non_zero_idx = np.where(row_vec != 0)[0]
    ranked = sorted(non_zero_idx, key=lambda i: abs(contributions[i]), reverse=True)[:top_k]

    return [
        {
            "feature": str(feature_names[i]),
            "contribution": round(float(contributions[i]), 4),
            "direction": "Spam" if contributions[i] > 0 else "Ham",
        }
        for i in ranked
    ]


def predict_email(text: str, pipeline=None, threshold: float | None = None) -> dict:
    if not text or not text.strip():
        raise ValueError("Email text cannot be empty.")

    if pipeline is None or threshold is None:
        loaded_pipe, loaded_thresh = load_artifacts()
        pipeline = pipeline or loaded_pipe
        threshold = loaded_thresh if threshold is None else threshold

    spam_prob = float(pipeline.predict_proba([text])[0][1])
    is_spam = spam_prob >= threshold

    return {
        "label": "SPAM" if is_spam else "HAM (Not Spam)",
        "is_spam": is_spam,
        "spam_probability": round(spam_prob, 4),
        "ham_probability": round(1.0 - spam_prob, 4),
        "threshold": threshold,
        "top_factors": _top_contributing_terms(pipeline, text),
    }