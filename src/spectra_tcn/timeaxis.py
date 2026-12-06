"""Mapping from latent-window indices to seconds.

The sample rate is the one used by the autoencoder stage (22050 Hz). Window i covers
mel frames i*stride ... i*stride + window - 1, and frame m is centred at sample m*hop.
Times are relative to the start of the slice unless an offset is added with `absolute`.
"""

from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 22050


@dataclass(frozen=True)
class TimeAxis:
    sr: int = SAMPLE_RATE
    hop: int = 512
    window: int = 64
    stride: int = 32

    def seconds_per_step(self) -> float:
        return self.stride * self.hop / self.sr

    def window_start_seconds(self, n: int) -> np.ndarray:
        return np.arange(n) * self.seconds_per_step()

    def window_center_seconds(self, n: int) -> np.ndarray:
        centre_frames = np.arange(n) * self.stride + (self.window - 1) / 2.0
        return centre_frames * self.hop / self.sr

    def absolute(self, offset_s: float, relative_s) -> np.ndarray:
        return float(offset_s) + np.asarray(relative_s)
