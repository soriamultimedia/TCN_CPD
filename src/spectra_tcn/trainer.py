"""Training and change-score pipeline for the latent TCN (second stage).

Input: the latent sequences and the song split written by the autoencoder run.
Output: a checkpoint, a per-transition residual score with absolute times, and the
artifacts needed to reproduce the split and the scaler.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .ae_outputs import load_ae_outputs
from .datasets import LatentSegments
from .model import MultiBranchTCN
from .reproducibility import configure_determinism
from .scaling import LatentScaler
from .scoring import accumulate_segment_scores, residual_score, score_times
from .segments import segment_starts, shifted_pair
from .timeaxis import TimeAxis

SPLITS = ("train", "val", "test")


class SpectraLatentTCNTrainer:
    def __init__(self, time_axis: Optional[TimeAxis] = None, seed: int = 42, device: Optional[str] = None):
        configure_determinism(seed)
        self.seed = seed
        self.time_axis = time_axis if time_axis is not None else TimeAxis()
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))

        self.sequences: List[np.ndarray] = []
        self.keys: List[str] = []
        self.song_ids: List[str] = []
        self.splits: List[str] = []
        self.offsets_s: List[float] = []
        self.scaled: Optional[List[np.ndarray]] = None
        self.latent_scaler: Optional[LatentScaler] = None
        self.tcn: Optional[MultiBranchTCN] = None
        self.history: Dict[str, List[float]] = {}

    # ------------------ Input ------------------

    def set_sequences(
        self,
        sequences: Sequence[np.ndarray],
        song_ids: Sequence[str],
        splits: Sequence[str],
        offsets_s: Optional[Sequence[float]] = None,
        keys: Optional[Sequence[str]] = None,
    ) -> None:
        n = len(sequences)
        if not (len(song_ids) == len(splits) == n):
            raise ValueError("sequences, song_ids and splits must have the same length")
        unknown = set(splits) - set(SPLITS)
        if unknown:
            raise ValueError(f"unknown split names: {sorted(unknown)}")
        self.sequences = [np.asarray(s, dtype=np.float64) for s in sequences]
        self.song_ids = [str(s) for s in song_ids]
        self.splits = list(splits)
        self.offsets_s = [float(o) for o in offsets_s] if offsets_s is not None else [0.0] * n
        self.keys = list(keys) if keys is not None else [f"seq{i}" for i in range(n)]
        self.scaled = None

    def load_from_ae_outputs(self, folder: Union[str, Path]) -> None:
        out = load_ae_outputs(folder)
        self.set_sequences(out["sequences"], out["song"], out["split"], out["offset_s"], out["keys"])

    def song_ids_for(self, split: str) -> List[str]:
        return sorted({s for s, p in zip(self.song_ids, self.splits) if p == split})

    # ------------------ Scaling ------------------

    def fit_latent_scaler(self) -> LatentScaler:
        train = [s for s, p in zip(self.sequences, self.splits) if p == "train"]
        if not train:
            raise ValueError("no training sequences: cannot fit the latent scaler")
        self.latent_scaler = LatentScaler().fit(train)
        self.scaled = self.latent_scaler.transform_many(self.sequences)
        return self.latent_scaler

    # ------------------ DataLoaders ------------------

    def make_dataloaders(
        self,
        batch_size: int = 16,
        segment_len: int = 30,
        segment_stride: int = 15,
        num_workers: int = 0,
    ) -> Tuple[Dict[str, DataLoader], Dict]:
        if self.scaled is None:
            raise RuntimeError("call fit_latent_scaler() before make_dataloaders()")
        loaders: Dict[str, DataLoader] = {}
        report: Dict[str, Dict] = {"dropped_sequences": {}, "n_segments": {}}
        for name in SPLITS:
            seqs = [s for s, p in zip(self.scaled, self.splits) if p == name]
            keys = [k for k, p in zip(self.keys, self.splits) if p == name]
            ds = LatentSegments(seqs, segment_len=segment_len, stride=segment_stride)
            report["dropped_sequences"][name] = [keys[i] for i in ds.report["dropped_sequences"]]
            report["n_segments"][name] = ds.report["n_segments"]
            loaders[name] = DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=(name == "train"),
                num_workers=num_workers,
                pin_memory=(self.device.type == "cuda"),
            )
        return loaders, report

    # ------------------ Model ------------------

    def build_tcn(
        self,
        latent_dim: Optional[int] = None,
        branches_channels: Optional[List[List[int]]] = None,
        branches_kernels: Optional[List[List[int]]] = None,
        branches_dropouts: Optional[List[List[float]]] = None,
    ) -> MultiBranchTCN:
        if latent_dim is None:
            if not self.sequences:
                raise RuntimeError("no sequences loaded: pass latent_dim explicitly")
            latent_dim = int(self.sequences[0].shape[1])
        if branches_channels is None:
            branches_channels = [[32, 64, 64], [64, 128, 128], [128, 256, 256]]
        if branches_kernels is None:
            branches_kernels = [[9, 9, 7], [7, 7, 5], [5, 3, 3]]
        if branches_dropouts is None:
            branches_dropouts = [[0.01] * 3, [0.05] * 3, [0.15] * 3]

        self.tcn = MultiBranchTCN(
            input_channels=latent_dim,
            branches_channels=branches_channels,
            branches_kernels=branches_kernels,
            branches_dropouts=branches_dropouts,
            output_channels=latent_dim,
        ).to(self.device)
        return self.tcn

    # ------------------ Training ------------------

    def train_tcn(
        self,
        train_dl: DataLoader,
        val_dl: DataLoader,
        num_epochs: int = 60,
        lr: float = 5e-4,
        weight_decay: float = 0.0,
        patience: int = 10,
        scheduler: str = "plateau",
        save_dir: Union[str, Path] = "./tcn_checkpoints",
    ) -> Dict[str, List[float]]:
        if self.tcn is None:
            raise RuntimeError("TCN not built. Call build_tcn() first.")

        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        best_path = save_dir / "tcn_best.pt"

        opt = torch.optim.Adam(self.tcn.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.MSELoss()  # mean over every element, see losses.dense_mse

        if scheduler == "plateau":
            sch = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode="min", factor=0.1, patience=max(1, patience // 2), min_lr=1e-6
            )
        elif scheduler == "cosine":
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_epochs, eta_min=1e-6)
        else:
            sch = None

        self.history = {"train_loss": [], "val_loss": [], "lr": []}
        best_val = float("inf")
        bad_epochs = 0

        for epoch in range(1, num_epochs + 1):
            self.tcn.train()
            train_loss = 0.0
            for xb, yb in train_dl:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad(set_to_none=True)
                loss = criterion(self.tcn(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.tcn.parameters(), max_norm=1.0)
                opt.step()
                train_loss += float(loss.item())
            train_loss /= max(1, len(train_dl))

            self.tcn.eval()
            val_loss = 0.0
            with torch.no_grad():
                for xb, yb in val_dl:
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    val_loss += float(criterion(self.tcn(xb), yb).item())
            val_loss /= max(1, len(val_dl))

            if sch is not None:
                if scheduler == "plateau":
                    sch.step(val_loss)
                else:
                    sch.step()

            cur_lr = float(opt.param_groups[0]["lr"])
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["lr"].append(cur_lr)
            print(f"Epoch {epoch:03d} | train {train_loss:.6f} | val {val_loss:.6f} | lr {cur_lr:.2e}")

            if val_loss < best_val - 1e-7:
                best_val = val_loss
                bad_epochs = 0
                torch.save({"model": self.tcn.state_dict(), "epoch": epoch, "val_loss": float(best_val)}, best_path)
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    print(f"Early stopping at epoch {epoch} (best val {best_val:.6f}).")
                    break

        print(f"Best checkpoint saved to: {best_path}")
        return self.history

    def load_best_tcn(self, checkpoint_path: Union[str, Path]) -> None:
        ckpt = torch.load(Path(checkpoint_path), map_location=self.device, weights_only=True)
        if self.tcn is None:
            self.build_tcn()
        self.tcn.load_state_dict(ckpt["model"])
        self.tcn.to(self.device)
        self.tcn.eval()

    # ------------------ Change-point readiness ------------------

    @torch.no_grad()
    def prediction_error_envelope(
        self, seq_index: int, segment_len: int = 30, segment_stride: int = 1
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.tcn is None:
            raise RuntimeError("TCN not built or loaded.")
        self.tcn.eval()
        Z = np.asarray(self.scaled[seq_index] if self.scaled is not None else self.sequences[seq_index], dtype=np.float32)
        T = len(Z)

        starts = segment_starts(T, segment_len, segment_stride)
        seg_scores = []
        for t0 in starts:
            x, y = shifted_pair(Z, int(t0), segment_len)
            xb = torch.from_numpy(np.ascontiguousarray(x.T)).unsqueeze(0).to(self.device)
            pred = self.tcn(xb).squeeze(0).cpu().numpy().T  # (L, D)
            seg_scores.append(residual_score(pred, y))

        mean, _ = accumulate_segment_scores(T, starts, seg_scores, segment_len)
        times = self.time_axis.absolute(self.offsets_s[seq_index], score_times(self.time_axis, T))
        return times, mean

    # ------------------ Persistence ------------------

    def save_run_artifacts(self, out_dir: Union[str, Path], report: Optional[Dict] = None) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        assignment = {name: [k for k, p in zip(self.keys, self.splits) if p == name] for name in SPLITS}
        with open(out_dir / "split_keys.json", "w", encoding="utf-8") as f:
            json.dump(assignment, f, indent=2)

        if self.latent_scaler is not None:
            self.latent_scaler.save(out_dir / "latent_scaler.npz")

        if self.history:
            with open(out_dir / "tcn_history.json", "w", encoding="utf-8") as f:
                json.dump(self.history, f, indent=2)

        with open(out_dir / "run_report.json", "w", encoding="utf-8") as f:
            json.dump(report if report is not None else {}, f, indent=2)

        print(f"Artifacts saved to: {out_dir}")
