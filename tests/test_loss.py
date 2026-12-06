import numpy as np

from spectra_tcn.losses import dense_mse


def test_dense_mse_is_the_mean_over_all_elements():
    rng = np.random.default_rng(0)
    pred = rng.normal(size=(5, 4, 7))
    target = rng.normal(size=(5, 4, 7))
    np.testing.assert_allclose(dense_mse(pred, target), np.mean((pred - target) ** 2))


def test_perfect_prediction_has_zero_loss():
    x = np.random.default_rng(1).normal(size=(3, 2, 6))
    assert dense_mse(x, x) == 0.0


def test_normalisation_is_by_samples_steps_and_dimensions():
    # The report's eq. (9) sums squared norms over samples and steps; the code averages
    # over every element, which is the same sum divided by M * L * d.
    rng = np.random.default_rng(2)
    M, d, L = 4, 6, 5
    pred = rng.normal(size=(M, d, L))
    target = rng.normal(size=(M, d, L))
    sum_sq_norms = np.sum((pred - target) ** 2)
    np.testing.assert_allclose(dense_mse(pred, target), sum_sq_norms / (M * d * L))
    assert not np.isclose(dense_mse(pred, target), sum_sq_norms / (M * L))
