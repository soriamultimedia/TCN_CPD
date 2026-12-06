import numpy as np

from spectra_tcn.timeaxis import SAMPLE_RATE, TimeAxis


def test_default_sample_rate_matches_autoencoder_stage():
    assert SAMPLE_RATE == 22050
    assert TimeAxis().sr == 22050


def test_first_window_starts_at_zero():
    assert TimeAxis().window_start_seconds(3)[0] == 0.0


def test_center_of_first_window_is_midpoint_of_its_frames():
    ax = TimeAxis(sr=22050, hop=512, window=64, stride=32)
    expected = (64 - 1) / 2 * 512 / 22050
    np.testing.assert_allclose(ax.window_center_seconds(1)[0], expected)


def test_consecutive_windows_are_one_stride_apart():
    ax = TimeAxis(sr=22050, hop=512, window=64, stride=32)
    np.testing.assert_allclose(np.diff(ax.window_center_seconds(5)), ax.seconds_per_step())
    np.testing.assert_allclose(ax.seconds_per_step(), 32 * 512 / 22050)


def test_center_lies_inside_the_window_span():
    ax = TimeAxis()
    starts = ax.window_start_seconds(10)
    centers = ax.window_center_seconds(10)
    span = (ax.window - 1) * ax.hop / ax.sr
    assert np.all(centers >= starts)
    assert np.all(centers <= starts + span)


def test_absolute_time_adds_the_slice_offset():
    ax = TimeAxis()
    rel = ax.window_center_seconds(4)
    np.testing.assert_allclose(ax.absolute(12.5, rel), rel + 12.5)
