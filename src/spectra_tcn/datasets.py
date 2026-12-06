"""Torch dataset of next-step segments built from the latent sequences."""

from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .segments import build_segments, shifted_pair


class LatentSegments(Dataset):
    def __init__(self, sequences: Sequence[np.ndarray], segment_len: int = 30, stride: int = 15):
        self.sequences = [np.asarray(s, dtype=np.float32) for s in sequences]
        self.segment_len = segment_len
        self.records, self.report = build_segments(self.sequences, segment_len, stride)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        seq_idx, t0 = self.records[idx]
        x, y = shifted_pair(self.sequences[seq_idx], t0, self.segment_len)
        # Conv1d expects (channels, length).
        return torch.from_numpy(np.ascontiguousarray(x.T)), torch.from_numpy(np.ascontiguousarray(y.T))
