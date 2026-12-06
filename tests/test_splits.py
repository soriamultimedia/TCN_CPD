import numpy as np
import pytest

from spectra_tcn.splits import assert_no_song_overlap, split_by_song, split_from_assignment


def make_songs(n_songs=10, slices_per=3):
    return np.array([f"song{s:02d}" for s in range(n_songs) for _ in range(slices_per)])


def test_no_song_appears_in_two_splits():
    songs = make_songs()
    parts = split_by_song(songs, val_size=0.2, test_size=0.2, seed=42)
    assert_no_song_overlap(songs, parts)
    sets = {k: set(songs[idx]) for k, idx in parts.items()}
    assert sets["train"].isdisjoint(sets["val"])
    assert sets["train"].isdisjoint(sets["test"])
    assert sets["val"].isdisjoint(sets["test"])


def test_every_slice_is_assigned_exactly_once():
    songs = make_songs()
    parts = split_by_song(songs, 0.2, 0.2, 42)
    all_idx = np.concatenate(list(parts.values()))
    assert sorted(all_idx.tolist()) == list(range(len(songs)))


def test_split_sizes_follow_song_counts():
    parts = split_by_song(make_songs(10, 3), 0.2, 0.2, 42)
    assert len(parts["train"]) == 6 * 3
    assert len(parts["val"]) == 2 * 3
    assert len(parts["test"]) == 2 * 3


def test_split_is_reproducible_for_a_fixed_seed():
    songs = make_songs()
    a = split_by_song(songs, 0.2, 0.2, 7)
    b = split_by_song(songs, 0.2, 0.2, 7)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_assignment_from_the_autoencoder_is_reused_as_is():
    songs = make_songs(4, 2)
    assignment = {"train": ["song00", "song01"], "val": ["song02"], "test": ["song03"]}
    parts = split_from_assignment(songs, assignment)
    assert set(songs[parts["test"]]) == {"song03"}
    assert len(parts["train"]) == 4


def test_song_missing_from_assignment_is_an_error():
    songs = make_songs(3, 2)
    with pytest.raises(ValueError):
        split_from_assignment(songs, {"train": ["song00"], "val": ["song01"], "test": []})


def test_overlap_check_detects_a_song_split_across_partitions():
    songs = np.array(["s0", "s0", "s1", "s1", "s2", "s2"])
    leaky = {"train": np.array([0, 1, 2]), "test": np.array([3, 4])}  # s1 in train and test
    with pytest.raises(ValueError):
        assert_no_song_overlap(songs, leaky)
