import pytest

from spectra_tcn.receptive import receptive_field, simulated_receptive_field


@pytest.mark.parametrize("k,levels", [(3, 1), (3, 3), (5, 4), (9, 2)])
def test_closed_form_for_constant_kernel(k, levels):
    assert receptive_field([k] * levels) == 1 + 2 * (k - 1) * (2**levels - 1)


def test_single_block_with_two_convolutions():
    assert receptive_field([5]) == 1 + 2 * (5 - 1)


def test_one_convolution_per_block_matches_equation_1():
    # Eq. (1) of the report counts one convolution per level.
    assert receptive_field([5, 5, 5], convs_per_block=1) == 1 + 4 * (2**3 - 1)


def test_example_branch_k3_three_levels_is_29():
    assert receptive_field([3, 3, 3]) == 29


@pytest.mark.parametrize("kernels", [[3, 3, 3], [9, 9, 7], [7, 7, 5], [5, 3, 3], [2, 4]])
def test_formula_matches_impulse_response_simulation(kernels):
    assert receptive_field(kernels) == simulated_receptive_field(kernels)
