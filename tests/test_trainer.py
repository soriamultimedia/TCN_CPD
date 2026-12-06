import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectra_tcn.timeaxis import TimeAxis  # noqa: E402
from spectra_tcn.trainer import SpectraLatentTCNTrainer  # noqa: E402


def synthetic_run(seed=0, n_songs=4, slices=2, T=40, D=6):
    rng = np.random.default_rng(seed)
    sequences, song_ids, splits = [], [], []
    names = ["train", "train", "val", "test"]
    for s in range(n_songs):
        for _ in range(slices):
            drift = 0.05 * np.arange(T)[:, None]
            sequences.append((rng.normal(size=(T, D)) + drift).astype(np.float32))
            song_ids.append(f"song{s}")
            splits.append(names[s])
    sequences.append(rng.normal(size=(10, D)).astype(np.float32))  # too short for L=30
    song_ids.append("song9")
    splits.append("train")
    return sequences, song_ids, splits


def make_trainer(tmp_path):
    seqs, songs, splits = synthetic_run()
    tr = SpectraLatentTCNTrainer(time_axis=TimeAxis(), seed=42, device="cpu")
    tr.set_sequences(seqs, song_ids=songs, splits=splits, offsets_s=[0.0] * len(seqs))
    tr.fit_latent_scaler()
    return tr


def test_scaler_is_fitted_on_training_songs_only():
    seqs, songs, splits = synthetic_run()
    tr = SpectraLatentTCNTrainer(device="cpu")
    tr.set_sequences(seqs, song_ids=songs, splits=splits, offsets_s=[0.0] * len(seqs))
    tr.fit_latent_scaler()
    train_vectors = np.concatenate([s for s, p in zip(seqs, splits) if p == "train"])
    np.testing.assert_allclose(tr.latent_scaler.mean_, train_vectors.mean(axis=0), rtol=1e-5, atol=1e-6)


def test_no_song_is_shared_between_loaders(tmp_path):
    tr = make_trainer(tmp_path)
    loaders, _ = tr.make_dataloaders(batch_size=4, segment_len=30, segment_stride=15)
    songs_by_split = {k: set(tr.song_ids_for(k)) for k in ["train", "val", "test"]}
    assert songs_by_split["train"].isdisjoint(songs_by_split["test"])
    assert songs_by_split["val"].isdisjoint(songs_by_split["test"])
    assert set(loaders) == {"train", "val", "test"}


def test_short_sequences_are_reported(tmp_path):
    tr = make_trainer(tmp_path)
    _, report = tr.make_dataloaders(batch_size=4, segment_len=30, segment_stride=15)
    assert len(report["dropped_sequences"]["train"]) == 1


def test_training_runs_and_best_checkpoint_reloads(tmp_path):
    tr = make_trainer(tmp_path)
    loaders, _ = tr.make_dataloaders(batch_size=4, segment_len=30, segment_stride=15)
    tr.build_tcn(branches_channels=[[8, 8]], branches_kernels=[[3, 3]], branches_dropouts=[[0.0, 0.0]])
    hist = tr.train_tcn(loaders["train"], loaders["val"], num_epochs=2, patience=5, save_dir=tmp_path / "ck")
    assert len(hist["train_loss"]) == 2
    assert (tmp_path / "ck" / "tcn_best.pt").exists()
    tr.load_best_tcn(tmp_path / "ck" / "tcn_best.pt")


def test_envelope_has_one_score_per_target_window(tmp_path):
    tr = make_trainer(tmp_path)
    loaders, _ = tr.make_dataloaders(batch_size=4, segment_len=30, segment_stride=15)
    tr.build_tcn(branches_channels=[[8, 8]], branches_kernels=[[3, 3]], branches_dropouts=[[0.0, 0.0]])
    times, scores = tr.prediction_error_envelope(0, segment_len=30, segment_stride=1)
    T = len(tr.sequences[0])
    assert len(times) == len(scores) == T - 1
    np.testing.assert_allclose(times, TimeAxis().window_center_seconds(T)[1:])
    assert np.all(np.isfinite(scores))


def test_run_artifacts_are_written(tmp_path):
    tr = make_trainer(tmp_path)
    loaders, report = tr.make_dataloaders(batch_size=4, segment_len=30, segment_stride=15)
    tr.build_tcn(branches_channels=[[8, 8]], branches_kernels=[[3, 3]], branches_dropouts=[[0.0, 0.0]])
    tr.train_tcn(loaders["train"], loaders["val"], num_epochs=1, patience=5, save_dir=tmp_path / "ck")
    out = tmp_path / "run"
    tr.save_run_artifacts(out, report=report)
    assert (out / "latent_scaler.npz").exists()
    assert (out / "tcn_history.json").exists()
    assert json.loads((out / "run_report.json").read_text(encoding="utf-8"))["dropped_sequences"]
