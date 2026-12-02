# BeatAnchor

Physiologically aligned Global–Heartbeat ECG representation learning.

BeatAnchor is a self-supervised encoder for 12-lead ECG. It couples a record-level
Global JEPA with a heartbeat-level Beat JEPA and is trained from waveforms and R-peak
positions alone, without diagnostic labels. The exported encoder maps a record to a
384-dimensional representation formed by the Global patch-token mean and the Beat mean.

## Installation

Python 3.10 or later is required.

```bash
python -m pip install -r requirements.txt
```

## Data

The two corpora used in the paper are distributed through PhysioNet under access
agreements and are not redistributed here:

- **MIMIC-IV-ECG** (credentialed access) for pretraining.
- **PTB-XL** for frozen linear evaluation.

Download them from PhysioNet and use `scripts/prepare_data.py` to convert them into the
two row-aligned arrays described below; lead order and sampling rate must match the
pretraining format.

The PTB-XL task metadata follows the `labels` / `split` / `patient_id` layout used by the
[ecg-fix benchmark](https://github.com/zackeberger/ecg-fix) (Berger et al., 2026), so
published splits can be reused directly.

## Pretraining

Provide row-aligned waveform and R-peak arrays:

- Waveforms: float16 `[N,5000,12]`, 500 Hz, before normalization; lead order `I, II, III, aVR, aVF, aVL, V1–V6`.
- R peaks: integer `[N,K]`, sample positions `0–4999`, padded with `-1`.

The loader interpolates missing samples, normalizes, clips, and reorders leads.

```bash
python -m pretrain \
  --data /data/mimic_preprocessed.npy \
  --peaks /data/mimic_rpeaks.npy \
  --out outputs/seed0 \
  --config configs/pretrain/BeatAnchor.yaml
```

Training runs two stages in sequence:

1. **Stage 1:** coordinated Global-JEPA and Beat-JEPA training, with independent optimizers and EMA teachers.
2. **Stage 2:** freeze the final Global EMA and a copy of the final Beat EMA, fit the Global Predictor, then run the GCPR updates of the Beat branch.

Update counts, learning-rate and EMA schedules, and batch composition for both stages
are listed in the training configuration table of the accompanying paper; the values used
here are those in `configs/pretrain/BeatAnchor.yaml`, which drives the run.

Each stage consumes the final checkpoint of its configured schedule; no checkpoint
selection is performed. The base Beat objective masks ROI tokens after the continuous
stem; the auxiliary objective additionally removes the selected interval and its guard
region from the model input and excludes those positions from the key set.

Use `--stage 1` or `--stage 2` to run one stage. Repeat the same command with unchanged
data, configuration and output directory to resume from the committed training state;
resuming restores the saved optimizer and schedule state, and Stage 2 starts from a
fresh optimizer when run for the first time.

### Slurm

```bash
export BA_PYTHON=/path/to/environment/bin/python
export BA_DUMP=/data/mimic_preprocessed.npy
export BA_PEAKS=/data/mimic_rpeaks.npy
export BA_OUTPUT="$PWD/outputs/seed0"
export BA_SLURM_PARTITION=your_gpu_partition
bash scripts/submit.sh
```

`submit.sh` submits two jobs: a short CPU job that runs `prepare` (validation and
checksums, never on the login node) and a single-GPU job that runs both stages, chained
with `afterok`. `train.sbatch` defaults to `--time=7-00:00:00` and `--requeue`, so a
preempted job is resubmitted and resumes from its last checkpoint. Export
`BA_SLURM_TIME` only when your cluster caps wall time below that default; it overrides
the default. Most clusters additionally require an `--account` directive in
`train.sbatch` and a `--mem` value the partition allows.

## Inference

Pretraining exports `outputs/seed0/encoder.pt`; this file is the only artifact needed
downstream.

```python
import numpy as np
from models import from_pretrained

model = from_pretrained("outputs/seed0/encoder.pt", "cuda:0")
raw = np.load("waveforms.npy", mmap_mode="r")
peaks = np.load("rpeaks.npy", mmap_mode="r")
features = model.encode(raw[:16], peaks[:16])
```

The 384-dimensional representation concatenates the Global patch-token mean and the
Beat mean. The Beat readout averages the 40 clean tokens of each beat, then up to 16
complete valid beats. A record with no valid beat receives a zero Beat vector.

## Frozen evaluation

```bash
python -m finetune \
  --checkpoint outputs/seed0/encoder.pt \
  --dump /data/ptbxl.npy \
  --peaks /data/ptbxl_rpeaks.npy \
  --metadata /data/PTBXL_form.npz \
  --output outputs/form \
  --config configs/eval/linear.yaml \
  --device cuda:0
```

This entrypoint fits frozen one-vs-rest logistic regression probes and never updates
the encoders. Waveforms and peaks use the pretraining format. Task metadata contains
row-aligned `labels` `[N,C]`, `split` (`train`, `val`, `test`) and `patient_id` `[N]`,
with disjoint patient groups across splits.

Run one task per invocation. Probes are fitted on 1%, 10% and 100% of the labeled
training records; the seed list and the hyperparameter grid chosen by validation BCE are
given in the evaluation table of the paper and in `configs/eval/linear.yaml`. Scalers are
fitted on the labeled training subset only.

## Citation

If you use BeatAnchor, please cite the accompanying paper and this repository;
machine-readable metadata is provided in `CITATION.cff`.

The repository incorporates components of
[ECG-JEPA](https://github.com/kweimann/ECG-JEPA); the derived modules and their
provenance are listed in `THIRD_PARTY_NOTICES.md`.

## License

MIT. The repository as a whole is distributed under the MIT license; the copyright
notice for the ECG-JEPA components it incorporates is retained in `LICENSE` and
detailed in `THIRD_PARTY_NOTICES.md`.
