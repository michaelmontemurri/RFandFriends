from typing import Optional, Tuple

import numpy as np


def bootstrap_sample(
    X: np.ndarray, y: np.ndarray, rng: Optional[np.random.RandomState] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create a bootstrap sample of X and y.
    Returns:
        X_bootstrap, y_bootstrap, oob_mask
    where oob_mask is a boolean array indicating out-of-bag samples.
    """
    if X is None or y is None:
        raise ValueError("X and y cannot be None.")

    n_samples = X.shape[0]
    if y.shape[0] != n_samples:
        raise ValueError("X and y must have the same number of samples.")

    rng = np.random if rng is None else rng
    indices = rng.choice(n_samples, size=n_samples, replace=True)
    oob_mask = np.ones(n_samples, dtype=bool)
    oob_mask[indices] = False

    return X[indices], y[indices], oob_mask
