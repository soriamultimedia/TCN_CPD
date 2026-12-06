"""Seeds and deterministic kernels.

cudnn.deterministic is on and benchmark is off, as the reproducibility claim of the report requires.
"""

import os
import random

import numpy as np
import torch


def configure_determinism(seed: int = 42) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
