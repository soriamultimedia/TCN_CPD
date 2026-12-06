import os

import pytest

torch = pytest.importorskip("torch")

from spectra_tcn.model import MultiBranchTCN  # noqa: E402
from spectra_tcn.reproducibility import configure_determinism  # noqa: E402


def build():
    return MultiBranchTCN(4, [[5, 5]], [[3, 3]], [[0.0, 0.0]])


def test_flags_request_deterministic_kernels():
    configure_determinism(42)
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False
    assert torch.are_deterministic_algorithms_enabled()


def test_cublas_workspace_is_configured():
    configure_determinism(42)
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") in (":4096:8", ":16:8")


def test_same_seed_gives_same_initial_weights():
    configure_determinism(7)
    a = build().state_dict()
    configure_determinism(7)
    b = build().state_dict()
    for k in a:
        torch.testing.assert_close(a[k], b[k])
