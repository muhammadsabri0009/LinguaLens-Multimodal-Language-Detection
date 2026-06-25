"""Confidence scoring helpers."""


def normalize_confidence(score: float) -> float:
    """Clamp a confidence score between 0 and 1."""
    return max(0.0, min(1.0, float(score)))
