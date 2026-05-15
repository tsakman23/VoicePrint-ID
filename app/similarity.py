from __future__ import annotations

import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    """Cosine similarity in [-1, 1]."""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + eps
    if denom <= eps:
        return 0.0
    return float(np.dot(a, b) / denom)


def decision(similarity: float, threshold: float = 0.83) -> bool:
    """
    Decision function for speaker verification.
    """
    return similarity >= threshold
