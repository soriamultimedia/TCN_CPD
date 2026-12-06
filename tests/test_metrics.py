import pytest

from spectra_tcn.metrics import boundary_f_measure


def test_identical_boundaries_score_one():
    assert boundary_f_measure([1.0, 2.0], [1.0, 2.0], tol=0.5)["f"] == 1.0


def test_offset_beyond_tolerance_is_a_miss():
    r = boundary_f_measure([1.0], [1.6], tol=0.5)
    assert r["tp"] == 0
    assert r["f"] == 0.0


def test_missing_reference_boundary_lowers_recall_only():
    r = boundary_f_measure([1.0, 5.0], [1.0], tol=0.5)
    assert r["precision"] == pytest.approx(1.0)
    assert r["recall"] == pytest.approx(0.5)
    assert r["f"] == pytest.approx(2 / 3)


def test_each_estimate_matches_at_most_one_reference():
    r = boundary_f_measure([1.0, 1.1], [1.05], tol=0.5)
    assert r["tp"] == 1
    assert r["precision"] == pytest.approx(1.0)
    assert r["recall"] == pytest.approx(0.5)


def test_empty_estimates_give_zero_f():
    assert boundary_f_measure([1.0], [], tol=0.5)["f"] == 0.0
