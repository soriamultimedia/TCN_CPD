# spectra-tcn

Latent-space temporal convolutional network (TCN) and residual change score for audio
change-point detection. This is the second stage of the pipeline. It reads the latent
sequences written by the autoencoder stage ([spectra-ae](../CNN_AutoEncoder/repo)) and does
not encode audio itself.

**Status.** The code is tested (72 tests). The change score has **not** been evaluated
against annotated boundaries, so this package makes no claim about detection quality.
See *Status and limits*.

## What it does

- Reads latent sequences, the song-level split and the time offsets of an autoencoder run.
- Standardises each latent dimension with statistics from the training recordings only.
- Trains a multi-branch causal TCN to predict the next latent at every position of a segment.
- Computes the residual score `s_{t+1} = ||z_{t+1} - ẑ_{t+1}||_2`, averaged over overlapping
  segments and attached to the centre of the predicted window, in absolute seconds.
- Provides latent descriptors (velocity, acceleration, turning index, local dispersion) and a
  boundary F-measure for a future evaluation.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Tested with Python 3.13, numpy 2.5.3, torch 2.15.0 and pytest 9.1.1 on Linux.

## Tests

```bash
pytest
```

The numerical tests run without torch. The tests of the network, determinism and trainer
are skipped when torch is not installed.

## Usage

Python:

```python
from spectra_tcn.trainer import SpectraLatentTCNTrainer

tr = SpectraLatentTCNTrainer(seed=42)
tr.load_from_ae_outputs("runs/cnn_01")          # latent_sequences.npz + index_map.json
tr.fit_latent_scaler()                          # training recordings only
loaders, report = tr.make_dataloaders(batch_size=16, segment_len=30, segment_stride=15)
tr.build_tcn()
tr.train_tcn(loaders["train"], loaders["val"], num_epochs=60,
             save_dir="runs/tcn_01/checkpoints")
tr.load_best_tcn("runs/tcn_01/checkpoints/tcn_best.pt")
times_s, score = tr.prediction_error_envelope(seq_index=0)
```

Command line:

```bash
python examples/run_tcn.py --ae-run runs/cnn_01 --out runs/tcn_01 --epochs 60
```

## Outputs

| File | Content |
|---|---|
| `checkpoints/tcn_best.pt` | Model state, epoch and validation loss. Loaded with `weights_only=True`. |
| `latent_scaler.npz` | Mean and scale of each latent dimension (training recordings only). |
| `split_keys.json` | Sequence keys assigned to each split. |
| `tcn_history.json` | Training loss, validation loss and learning rate per epoch. |
| `run_report.json` | Number of segments per split and the sequences too short to use. |
| `scores/<key>.npz` | `times_s` (absolute seconds) and `score` (one value per transition; NaN where no segment covers it). |

## Configuration notes

- Sample rate 22050 Hz, hop 512, window 64 frames, step 32 frames, as in the autoencoder
  stage. One window step is 0.743 s.
- The receptive field of a branch with kernels `k_i` is `R = 1 + 2 Σ_i (k_i − 1) 2^i`
  latent steps. The default branches have R = 97, 69 and 33 steps, about 72 s, 51 s and 25 s.
- The default segment length is 30 steps, about 22 s. That is shorter than the largest
  receptive field, so predictions near the start of a segment see zero padding. Use a
  segment length at least as long as the receptive field if that matters for your analysis.
- Deterministic cuDNN kernels are requested. Some CUDA operations may still be
  non-deterministic and emit a warning (`warn_only=True`).

## Layout

```
src/spectra_tcn/
  ae_outputs.py      reads the autoencoder run (latents, index map, offsets)
  timeaxis.py        window index to seconds (sample rate shared with the AE stage)
  receptive.py       receptive field, closed form and impulse-response check
  splits.py          song-level splits and checks for leakage
  segments.py        next-step segments and the report of dropped sequences
  scaling.py         per-dimension standardisation fitted on training data
  dynamics.py        velocity, acceleration, turning index, local dispersion
  scoring.py         residual score and its alignment in time
  losses.py          numerical form of the training loss
  metrics.py         boundary precision, recall and F-measure
  model.py           multi-branch causal TCN (torch)
  datasets.py        segment dataset (torch)
  reproducibility.py deterministic seeds and kernels (torch)
  trainer.py         SpectraLatentTCNTrainer (torch)
tests/               unit and integration tests
examples/run_tcn.py  command-line run
```

## Implementation notes

- The package consumes the outputs of the autoencoder stage. It does not load the AE checkpoint or re-encode audio.
- Splits are made by recording and reuse the autoencoder's partition, so windows from one recording never appear in both training and test.
- The sample rate is 22050 Hz in both stages.
- The window centre is `(iS + (W − 1)/2) h / f_s`. The score is attached to the centre of the predicted window `t + 1`.
- The receptive field counts two convolutions per block. Equation (1) of the report counts one, so the two counts differ.
- The loss is the mean over every element. The scaler is fitted on training data only.
- Short sequences are reported rather than dropped.
- The descriptors and the boundary F-measure are implemented and tested.
- Checkpoints are loaded with `weights_only=True`, and the cuDNN flags request determinism.

## Status and limits

- No annotated boundaries are available for the audio in the report. No evaluation or
  baseline result is reported.
- A residual cannot tell a change of regime from a region that is simply hard to predict.
- Scores on training recordings are optimistic. Only the test recordings give an honest score.
- The training curve shown in the report does not record its configuration.

## Citation

Olivares Soria, E. *Temporal Convolutional Networks for Audio Change-Point Detection: A latent
space analysis framework.* Technical report, IIMAS, UNAM (December 2026).

## Repository

[URL del repositorio pendiente de confirmar]

## License

To be decided by the author.
