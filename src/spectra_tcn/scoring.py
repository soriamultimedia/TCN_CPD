"""Residual change score and its alignment in time.

The residual of predicting z_{t+1} is assigned to the centre of window t+1, the window
that was predicted. Score index j therefore refers to target window j+1. Overlapping
segments are averaged, and transitions that no segment covers are NaN.
"""

from typing import List, Sequence, Tuple

import numpy as np

from .timeaxis import TimeAxis


def residual_score(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    diff = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return np.linalg.norm(diff, axis=-1)


def score_times(time_axis: TimeAxis, T: int) -> np.ndarray:
    return time_axis.window_center_seconds(T)[1:]


def accumulate_segment_scores(
    T: int, starts: Sequence[int], seg_scores: Sequence[np.ndarray], segment_len: int
) -> Tuple[np.ndarray, np.ndarray]:
    total = np.zeros(T - 1)
    counts = np.zeros(T - 1)
    for t0, s in zip(starts, seg_scores):
        s = np.asarray(s, dtype=np.float64)
        total[t0:t0 + segment_len] += s
        counts[t0:t0 + segment_len] += 1.0
    mean = np.full(T - 1, np.nan)
    covered = counts > 0
    mean[covered] = total[covered] / counts[covered]
    return mean, counts
