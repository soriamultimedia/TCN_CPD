"""Input/target segments for next-step prediction.

A segment of length L starting at t0 gives inputs z[t0 : t0+L] and targets z[t0+1 : t0+L+1],
so the target of every position is the following latent. A sequence that is too short for
one segment is listed in the report instead of disappearing silently.
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np


def segment_starts(T: int, segment_len: int, stride: int) -> np.ndarray:
    last = T - (segment_len + 1)  # the last segment needs t0 + L + 1 <= T
    if last < 0:
        return np.zeros(0, dtype=int)
    return np.arange(0, last + 1, stride)


def shifted_pair(z: np.ndarray, t0: int, segment_len: int) -> Tuple[np.ndarray, np.ndarray]:
    x = z[t0:t0 + segment_len]
    y = z[t0 + 1:t0 + segment_len + 1]
    return x, y


def build_segments(
    sequences: Sequence[np.ndarray], segment_len: int, stride: int
) -> Tuple[List[Tuple[int, int]], Dict]:
    records: List[Tuple[int, int]] = []
    per_sequence: List[int] = []
    dropped: List[int] = []
    for i, z in enumerate(sequences):
        starts = segment_starts(len(z), segment_len, stride)
        if len(starts) == 0:
            dropped.append(i)
        per_sequence.append(len(starts))
        records.extend((i, int(t0)) for t0 in starts)
    report = {
        "segment_len": segment_len,
        "stride": stride,
        "n_segments": len(records),
        "per_sequence": per_sequence,
        "dropped_sequences": dropped,
    }
    return records, report
