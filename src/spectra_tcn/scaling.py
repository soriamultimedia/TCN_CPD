"""Per-dimension standardisation of the latent vectors.

The scaler is fitted on the training sequences only and then applied to every split.
Dimensions with (almost) zero spread keep their values centred, not divided by zero.
"""

from pathlib import Path
from typing import List, Sequence, Union

import numpy as np


class LatentScaler:
    def __init__(self) -> None:
        self.mean_ = None
        self.scale_ = None

    def fit(self, sequences: Sequence[np.ndarray]) -> "LatentScaler":
        X = np.concatenate([np.asarray(s, dtype=np.float64) for s in sequences], axis=0)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.scale_ = np.where(std < 1e-12, 1.0, std)
        return self

    def transform(self, z: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("LatentScaler is not fitted.")
        return (np.asarray(z, dtype=np.float64) - self.mean_) / self.scale_

    def transform_many(self, sequences: Sequence[np.ndarray]) -> List[np.ndarray]:
        return [self.transform(s) for s in sequences]

    def save(self, path: Union[str, Path]) -> None:
        np.savez(path, mean=self.mean_, scale=self.scale_)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "LatentScaler":
        data = np.load(path)
        sc = cls()
        sc.mean_ = data["mean"]
        sc.scale_ = data["scale"]
        return sc
