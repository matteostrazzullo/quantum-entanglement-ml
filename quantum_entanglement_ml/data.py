"""Dataset generation. Scaling is NOT done here.

`make_split` returns raw (unscaled) features. Every scaler is created through
`make_scaler` and fitted inside the model pipeline (see models.py) on the
training partition only: the outer training set for the final model, the inner
training fold for every cross-validation fold.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

N_SAMPLES = 100
NOISE=0.2  # std of the Gaussian noise added to the 2-D coordinates (classical dataset noise)
TEST_SIZE= 0.3


@dataclass(frozen=True)
class Split:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    X_all: np.ndarray  # all samples, original order (raw)
    y_all: np.ndarray


def make_split(seed: int, n_samples: int = N_SAMPLES, noise: float = NOISE,
               test_size: float = TEST_SIZE) -> Split:
    """make_moons -> stratified train/test split. Raw features."""
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=seed)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed)
    return Split(X_tr, X_te, y_tr, y_te, X, y)


def make_scaler(scale_max: float) -> MinMaxScaler:
    """Unfitted min-max scaler to [0, scale_max]."""
    return MinMaxScaler(feature_range=(0.0, float(scale_max)))
