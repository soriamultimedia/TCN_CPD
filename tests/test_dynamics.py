import numpy as np

from spectra_tcn.dynamics import acceleration, local_dispersion, turning_index, velocity


def test_velocity_and_acceleration_shapes():
    Z = np.random.default_rng(0).normal(size=(10, 4))
    assert velocity(Z).shape == (9, 4)
    assert acceleration(Z).shape == (8, 4)


def test_constant_velocity_gives_zero_acceleration_and_no_turning():
    Z = np.arange(8)[:, None] * np.array([[1.0, 2.0]])
    np.testing.assert_allclose(acceleration(Z), 0.0, atol=1e-12)
    np.testing.assert_allclose(turning_index(Z), 0.0, atol=1e-6)


def test_right_angle_turn_gives_turning_index_one():
    Z = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])  # velocities (1,0) then (0,1)
    np.testing.assert_allclose(turning_index(Z, eps=0.0), [1.0])


def test_reversal_gives_turning_index_two():
    Z = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]])  # velocities (1,0) then (-1,0)
    np.testing.assert_allclose(turning_index(Z, eps=0.0), [2.0])


def test_turning_index_has_one_value_per_pair_of_velocities():
    Z = np.random.default_rng(3).normal(size=(9, 2))
    assert turning_index(Z).shape == (7,)


def test_local_dispersion_interior_example():
    # Neighbourhood of t=1 with m=1 is {0, 2, 0} in 1-D: mean 2/3, deviations 2/3, 4/3, 2/3.
    z = np.array([0.0, 2.0, 0.0, 2.0, 0.0])[:, None]
    d = local_dispersion(z, m=1)
    np.testing.assert_allclose(d[1], (2 / 3 + 4 / 3 + 2 / 3) / 3)


def test_constant_sequence_has_zero_dispersion():
    np.testing.assert_allclose(local_dispersion(np.ones((6, 3)), m=2), 0.0)


def test_dispersion_neighbourhood_is_truncated_at_the_edges():
    z = np.random.default_rng(4).normal(size=(7, 2))
    assert local_dispersion(z, m=2).shape == (7,)
