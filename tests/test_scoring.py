import numpy as np

from spectra_tcn.scoring import accumulate_segment_scores, residual_score, score_times
from spectra_tcn.timeaxis import TimeAxis


def test_residual_score_is_the_l2_norm_per_step():
    pred = np.array([[0.0, 0.0], [1.0, 1.0]])
    target = np.array([[3.0, 4.0], [1.0, 1.0]])
    np.testing.assert_allclose(residual_score(pred, target), [5.0, 0.0])


def test_score_times_are_the_centres_of_the_target_windows():
    ax = TimeAxis()
    times = score_times(ax, 6)
    assert len(times) == 5
    np.testing.assert_allclose(times, ax.window_center_seconds(6)[1:])


def test_overlapping_segments_are_averaged():
    # Segment starting at 0 scores targets 1,2; segment starting at 1 scores targets 2,3.
    seg_scores = [np.array([1.0, 3.0]), np.array([5.0, 7.0])]
    mean, counts = accumulate_segment_scores(T=4, starts=[0, 1], seg_scores=seg_scores, segment_len=2)
    np.testing.assert_allclose(counts, [1, 2, 1])
    np.testing.assert_allclose(mean, [1.0, 4.0, 7.0])


def test_uncovered_transitions_are_nan_not_zero():
    mean, counts = accumulate_segment_scores(T=5, starts=[0], seg_scores=[np.array([2.0, 2.0])], segment_len=2)
    assert np.isnan(mean[2]) and np.isnan(mean[3])
    np.testing.assert_allclose(mean[:2], 2.0)


def test_peak_is_reported_at_the_window_where_the_change_is_observed():
    ax = TimeAxis()
    T = 6
    # Score index j refers to target window j+1, so a peak at index 2 is window 3.
    scores = np.array([0.0, 0.0, 10.0, 0.0, 0.0])
    peak_time = score_times(ax, T)[int(np.argmax(scores))]
    np.testing.assert_allclose(peak_time, ax.window_center_seconds(T)[3])
