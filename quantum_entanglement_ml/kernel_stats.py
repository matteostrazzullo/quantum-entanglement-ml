"""Descriptive statistics of a kernel (Gram) matrix."""
from __future__ import annotations

import numpy as np


def kernel_target_alignment(K: np.ndarray, y: np.ndarray) -> float:
    """<K, yy^T>_F / (||K||_F ||yy^T||_F) with labels mapped to +-1."""
    s = 2.0 * np.asarray(y, dtype=float) - 1.0  # labels {0, 1} -> {-1, +1}
    Y = np.outer(s, s)
    return float(np.sum(K * Y) / (np.linalg.norm(K) * np.linalg.norm(Y)))


def kernel_properties(K: np.ndarray, y: np.ndarray) -> dict:
    """Off-diagonal mean/std (small values = nearly diagonal kernel), alignment, smallest eigenvalue."""
    n = K.shape[0]
    off = K[~np.eye(n, dtype=bool)]
    return {
        "offdiag_mean": float(off.mean()),
        "offdiag_std": float(off.std()),
        "alignment": kernel_target_alignment(K, y),
        "min_eigenvalue": float(np.linalg.eigvalsh((K + K.T) / 2).min()),
    }
