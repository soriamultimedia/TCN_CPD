"""Train the latent TCN on the outputs of an autoencoder run and export change scores.

Usage:
    python examples/run_tcn.py --ae-run path/to/CNN_run --out runs/tcn_01 --epochs 60

The AE run folder must contain latent_sequences.npz and index_map.json, as written by
the CNN_AutoEncoder pipeline.
"""

import argparse
from pathlib import Path

import numpy as np

from spectra_tcn.trainer import SpectraLatentTCNTrainer


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ae-run", required=True, help="folder with latent_sequences.npz and index_map.json")
    p.add_argument("--out", required=True, help="output folder for checkpoints, scores and artifacts")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--segment-len", type=int, default=30, help="segment length in latent steps")
    p.add_argument("--segment-stride", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.out)

    trainer = SpectraLatentTCNTrainer(seed=args.seed)
    trainer.load_from_ae_outputs(args.ae_run)
    trainer.fit_latent_scaler()

    loaders, report = trainer.make_dataloaders(
        batch_size=args.batch_size,
        segment_len=args.segment_len,
        segment_stride=args.segment_stride,
    )
    print("segments per split:", report["n_segments"])
    print("dropped sequences:", report["dropped_sequences"])

    trainer.build_tcn()
    trainer.train_tcn(
        loaders["train"], loaders["val"],
        num_epochs=args.epochs,
        save_dir=out / "checkpoints",
    )
    trainer.load_best_tcn(out / "checkpoints" / "tcn_best.pt")

    scores_dir = out / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    for idx, (key, split) in enumerate(zip(trainer.keys, trainer.splits)):
        if split != "test":
            continue
        times, scores = trainer.prediction_error_envelope(idx, segment_len=args.segment_len)
        np.savez(scores_dir / f"{key}.npz", times_s=times, score=scores)
        print(f"wrote {key}: {len(scores)} transitions")

    trainer.save_run_artifacts(out, report=report)


if __name__ == "__main__":
    main()
