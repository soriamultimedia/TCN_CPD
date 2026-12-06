import numpy as np

from spectra_tcn.segments import build_segments, segment_starts, shifted_pair


def test_starts_leave_room_for_one_step_ahead():
    # With T=10 and L=3 the last segment needs t0 + L + 1 <= T, so t0 <= 6.
    starts = segment_starts(10, segment_len=3, stride=1)
    assert starts[0] == 0
    assert starts[-1] == 6
    assert len(starts) == 7


def test_stride_is_respected():
    assert segment_starts(10, 3, 2).tolist() == [0, 2, 4, 6]


def test_sequence_too_short_gives_no_starts():
    assert len(segment_starts(3, segment_len=3, stride=1)) == 0


def test_shifted_pair_is_one_step_ahead():
    z = np.arange(12, dtype=float)[:, None]
    x, y = shifted_pair(z, t0=2, segment_len=4)
    assert x[:, 0].tolist() == [2, 3, 4, 5]
    assert y[:, 0].tolist() == [3, 4, 5, 6]


def test_short_sequence_is_reported_not_dropped_silently():
    seqs = [np.zeros((10, 2)), np.zeros((3, 2))]
    records, report = build_segments(seqs, segment_len=3, stride=1)
    assert report["dropped_sequences"] == [1]
    assert report["n_segments"] == len(records) == 7
    assert all(seq_idx == 0 for seq_idx, _ in records)


def test_segment_count_is_reported_per_sequence():
    seqs = [np.zeros((10, 2)), np.zeros((10, 2))]
    _, report = build_segments(seqs, segment_len=3, stride=1)
    assert report["per_sequence"] == [7, 7]
