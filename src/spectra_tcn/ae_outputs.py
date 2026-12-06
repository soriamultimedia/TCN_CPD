"""Reads the files that the autoencoder stage writes.

The TCN does not encode audio itself. It takes the latent sequences that the autoencoder
run produced (latent_sequences.npz and index_map.json), so both stages share the same
windows, the same song split and the same time offsets.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Union

import numpy as np


def sequence_key(file_path: str, slice_id: int) -> str:
    stem = os.path.splitext(os.path.basename(file_path))[0]
    return f"{stem}__slice{int(slice_id)}"


def load_ae_outputs(folder: Union[str, Path]) -> Dict[str, List]:
    folder = Path(folder)
    arrays = np.load(folder / "latent_sequences.npz")
    rows = json.loads((folder / "index_map.json").read_text(encoding="utf-8"))

    by_key: Dict[str, list] = {}
    for row in rows:
        by_key.setdefault(sequence_key(row["file"], row["slice_id"]), []).append(row)

    out: Dict[str, List] = {"keys": [], "sequences": [], "song": [], "split": [], "offset_s": []}
    for key in sorted(arrays.files):
        if key not in by_key:
            raise ValueError(f"no index_map rows for {key}")
        window_rows = sorted(by_key[key], key=lambda r: r["window_id"])
        seq = np.asarray(arrays[key])
        if len(window_rows) != len(seq):
            raise ValueError(f"{key}: {len(seq)} latents but {len(window_rows)} index rows")
        songs = {r["song"] for r in window_rows}
        splits = {r["split"] for r in window_rows}
        if len(songs) != 1 or len(splits) != 1:
            raise ValueError(f"{key} mixes songs or splits")
        first = window_rows[0]
        out["keys"].append(key)
        out["sequences"].append(seq)
        out["song"].append(songs.pop())
        out["split"].append(splits.pop())
        out["offset_s"].append(float(first["t_start_abs_s"] - first["t_start_rel_s"]))
    return out
