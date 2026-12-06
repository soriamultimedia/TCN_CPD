"""Training objective of the TCN, written in numpy for tests and documentation.

The torch training loop uses nn.MSELoss, which averages over every element (samples,
latent dimensions and steps). This function does the same.
"""

import numpy as np


def dense_mse(pred: np.ndarray, target: np.ndarray) -> float:
    diff = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return float(np.mean(diff**2))
