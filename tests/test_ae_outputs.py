import json

import numpy as np
import pytest

from spectra_tcn.ae_outputs import load_ae_outputs, sequence_key


def write_fake_ae_run(folder):
    """Writes the two files the autoencoder stage produces, using its naming rule."""
    rows, arrays = [], {}
    for song in ["songA", "songB"]:
        for sid in [0, 1]:
            key = sequence_key(f"/data/{song}.wav", sid)
            arrays[key] = np.random.default_rng(sid).normal(size=(6, 3)).astype(np.float32)
            split = "train" if song == "songA" else "test"
            for w in range(6):
                rows.append({
                    "file": f"/data/{song}.wav", "slice_id": sid, "window_id": w,
                    "t_start_rel_s": w * 0.0, "t_start_abs_s": 10.0 * sid + w * 0.1,
                    "t_end_abs_s": 10.0 * sid + w * 0.1 + 0.2,
                    "song": song, "split": split,
                })
    np.savez(folder / "latent_sequences.npz", **arrays)
    (folder / "index_map.json").write_text(json.dumps(rows), encoding="utf-8")
    return arrays


def test_sequence_key_follows_the_autoencoder_rule():
    assert sequence_key("/data/Song One.wav", 3) == "Song One__slice3"


def test_loader_recovers_sequences_splits_and_slice_offsets(tmp_path):
    arrays = write_fake_ae_run(tmp_path)
    out = load_ae_outputs(tmp_path)
    assert len(out["sequences"]) == 4
    assert sorted(out["split"]) == ["test", "test", "train", "train"]
    for seq, song, split, offset, key in zip(
        out["sequences"], out["song"], out["split"], out["offset_s"], out["keys"]
    ):
        np.testing.assert_array_equal(seq, arrays[key])
        assert song in {"songA", "songB"}
        assert offset == pytest.approx(10.0 * int(key.split("slice")[-1]))


def test_missing_index_row_is_an_error(tmp_path):
    write_fake_ae_run(tmp_path)
    rows = json.loads((tmp_path / "index_map.json").read_text(encoding="utf-8"))
    rows = [r for r in rows if not (r["slice_id"] == 1 and r["file"] == "/data/songB.wav")]
    (tmp_path / "index_map.json").write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError):
        load_ae_outputs(tmp_path)
