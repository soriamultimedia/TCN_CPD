import numpy as np

from spectra_tcn.scaling import LatentScaler


def test_fit_uses_only_the_training_sequences():
    rng = np.random.default_rng(0)
    train = [rng.normal(0.0, 1.0, (20, 4)) for _ in range(3)]
    test = [rng.normal(100.0, 1.0, (20, 4))]  # very different regime, never seen when fitting
    sc = LatentScaler().fit(train)
    np.testing.assert_allclose(sc.mean_, np.concatenate(train).mean(axis=0))
    assert np.all(np.abs(sc.mean_) < 1.0)
    assert test  # held out and unused by fit


def test_training_data_is_standardised_per_dimension():
    rng = np.random.default_rng(1)
    train = [rng.normal(3.0, 5.0, (30, 4)) for _ in range(2)]
    sc = LatentScaler().fit(train)
    out = np.concatenate(sc.transform_many(train))
    np.testing.assert_allclose(out.mean(axis=0), 0.0, atol=1e-10)
    np.testing.assert_allclose(out.std(axis=0), 1.0, atol=1e-10)


def test_constant_dimension_does_not_divide_by_zero():
    train = [np.column_stack([np.ones(10), np.arange(10.0)])]
    sc = LatentScaler().fit(train)
    out = sc.transform(train[0])
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out[:, 0], 0.0)


def test_save_and_load_roundtrip(tmp_path):
    rng = np.random.default_rng(2)
    train = [rng.normal(size=(15, 3))]
    sc = LatentScaler().fit(train)
    path = tmp_path / "latent_scaler.npz"
    sc.save(path)
    loaded = LatentScaler.load(path)
    np.testing.assert_array_equal(loaded.transform(train[0]), sc.transform(train[0]))
