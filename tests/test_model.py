import pytest

torch = pytest.importorskip("torch")

from spectra_tcn.model import MultiBranchTCN, measured_receptive_field  # noqa: E402
from spectra_tcn.receptive import receptive_field  # noqa: E402


def small_model(channels=3, kernels=(3, 3, 3)):
    return MultiBranchTCN(
        input_channels=channels,
        branches_channels=[[6] * len(kernels)],
        branches_kernels=[list(kernels)],
        branches_dropouts=[[0.0] * len(kernels)],
    ).eval()


def test_output_has_the_input_shape():
    m = small_model()
    x = torch.randn(2, 3, 20)
    assert m(x).shape == (2, 3, 20)


def test_model_is_causal():
    torch.manual_seed(0)
    m = small_model()
    x = torch.randn(1, 3, 30)
    y1 = m(x)
    x2 = x.clone()
    x2[:, :, 20:] += 5.0  # change only the future: t >= 20
    y2 = m(x2)
    torch.testing.assert_close(y1[:, :, :20], y2[:, :, :20])


def test_measured_receptive_field_matches_the_formula():
    torch.manual_seed(1)
    kernels = [3, 3, 3]
    m = small_model(kernels=kernels)
    assert measured_receptive_field(m, length=64) == receptive_field(kernels) == 29


def test_checkpoint_loads_with_weights_only(tmp_path):
    m = small_model()
    path = tmp_path / "tcn.pt"
    torch.save({"model": m.state_dict(), "epoch": 3, "val_loss": 0.01}, path)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    m2 = small_model()
    m2.load_state_dict(ckpt["model"])
    for k, v in m.state_dict().items():
        torch.testing.assert_close(m2.state_dict()[k], v)
