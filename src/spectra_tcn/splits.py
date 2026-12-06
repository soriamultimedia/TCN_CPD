"""Song-level splits for the latent sequences.

Slices from the same recording are highly correlated, so every slice of a song goes to
the same partition. When the autoencoder stage has already split its recordings, the
TCN should reuse that assignment (`split_from_assignment`) so that its test songs were
never seen by the autoencoder either.
"""

from typing import Dict, Mapping, Sequence

import numpy as np


def split_by_song(
    slice_songs: Sequence[str], val_size: float = 0.2, test_size: float = 0.2, seed: int = 42
) -> Dict[str, np.ndarray]:
    songs = np.asarray(slice_songs).astype(str)
    unique = sorted(set(songs.tolist()))
    n = len(unique)
    holdout = val_size + test_size
    n_hold = int(round(holdout * n))
    n_test = min(max(int(round(n_hold * test_size / holdout)), 1), n_hold - 1)

    order = np.random.default_rng(seed).permutation(n)
    shuffled = [unique[i] for i in order]
    assignment = {
        "train": shuffled[n_hold:],
        "val": shuffled[n_test:n_hold],
        "test": shuffled[:n_test],
    }
    return split_from_assignment(songs, assignment)


def split_from_assignment(
    slice_songs: Sequence[str], assignment: Mapping[str, Sequence[str]]
) -> Dict[str, np.ndarray]:
    songs = np.asarray(slice_songs).astype(str)
    owner = {str(s): name for name, names in assignment.items() for s in names}
    missing = sorted(set(songs.tolist()) - set(owner))
    if missing:
        raise ValueError(f"songs without a split: {missing[:5]}")
    slice_owner = np.array([owner[s] for s in songs])
    return {name: np.where(slice_owner == name)[0] for name in assignment}


def assert_no_song_overlap(slice_songs: Sequence[str], parts: Mapping[str, np.ndarray]) -> None:
    songs = np.asarray(slice_songs).astype(str)
    seen: Dict[str, str] = {}
    for name, idx in parts.items():
        for song in set(songs[idx].tolist()):
            if song in seen and seen[song] != name:
                raise ValueError(f"song {song} appears in both {seen[song]} and {name}")
            seen[song] = name
