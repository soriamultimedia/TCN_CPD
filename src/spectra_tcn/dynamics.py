"""Finite-difference descriptors of the latent trajectory (report section 3.3).

velocity:      v_t = z_{t+1} - z_t                       (T-1 rows)
acceleration:  a_t = v_{t+1} - v_t                       (T-2 rows)
turning_index: 1 - <v_{t-1}, v_t> / (|v_{t-1}| |v_t| + eps)   (T-2 values)
local_dispersion: mean of |z_j - mean| over a window of 2m+1 frames, truncated at the edges.

The turning index measures change of direction only; it is not a curvature in the
geometric sense, and the report now calls it that.
"""

import numpy as np


def velocity(Z: np.ndarray) -> np.ndarray:
    return np.diff(np.asarray(Z, dtype=np.float64), axis=0)


def acceleration(Z: np.ndarray) -> np.ndarray:
    return np.diff(velocity(Z), axis=0)


def turning_index(Z: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    v = velocity(Z)
    a, b = v[:-1], v[1:]
    dot = np.sum(a * b, axis=1)
    norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return 1.0 - dot / (norms + eps)


def local_dispersion(Z: np.ndarray, m: int = 2) -> np.ndarray:
    Z = np.asarray(Z, dtype=np.float64)
    T = len(Z)
    out = np.zeros(T)
    for t in range(T):
        window = Z[max(0, t - m):min(T, t + m + 1)]
        centre = window.mean(axis=0)
        out[t] = np.linalg.norm(window - centre, axis=1).mean()
    return out
