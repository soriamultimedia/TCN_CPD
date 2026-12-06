"""Receptive field of a stack of dilated causal convolutions.

Level i uses dilation 2**i. Each block holds `convs_per_block` convolutions with that
dilation (each TemporalBlock has two), so every convolution adds (k_i - 1) * 2**i
frames of context.
"""

from typing import Sequence

import numpy as np


def receptive_field(kernels: Sequence[int], convs_per_block: int = 2) -> int:
    context = sum((k - 1) * 2**i for i, k in enumerate(kernels))
    return 1 + convs_per_block * context


def simulated_receptive_field(kernels: Sequence[int], convs_per_block: int = 2) -> int:
    """Length of the composite impulse response, computed by convolving the kernels."""
    response = np.ones(1)
    for i, k in enumerate(kernels):
        d = 2**i
        kernel = np.zeros((k - 1) * d + 1)
        kernel[::d] = 1.0
        for _ in range(convs_per_block):
            response = np.convolve(response, kernel)
    return len(response)
