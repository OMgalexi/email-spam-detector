import pytest
from src.preprocess import clean_email_text, StructuralFeatureExtractor
from src.predict import predict_email


def test_clean_email_preserves_spam_signals():
    raw = "URGENT! Claim $500 NOW at https://example.com/win or mail win@test.com"
    cleaned = clean_email_text(raw)
    assert "urltoken" in cleaned
    assert "emailtoken" in cleaned
    assert "currencytoken" in cleaned
    assert "numtoken" in cleaned


def test_structural_features_shape_and_counts():
    extractor = StructuralFeatureExtractor()
    samples = [
        "WIN $100 NOW!!! https://spam.example",
        "Hi team, attached are the notes for Monday's standup.",
    ]
    feats = extractor.transform(samples)
    assert feats.shape == (2, 5)
    assert feats[0, 0] == 1
    assert feats[0, 1] == 1
    assert feats[0, 2] == 3


def test_predict_empty_raises_value_error():
    with pytest.raises(ValueError):
        predict_email("   ")