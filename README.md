# BeatAnchor

Physiologically aligned Global–Heartbeat ECG representation learning.

## Installation

Python 3.10 or later is required.

```bash
python -m pip install -r requirements.txt
```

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

The two stages run sequentially:

1. **Stage 1:** 100,000 coordinated Global-JEPA and Beat-JEPA updates, with independent optimizers and EMA teachers.
2. **Stage 2:** freeze the final Global EMA and a copy of the final Beat EMA; fit the Global Predictor for 5,000 updates, then perform 5,000 GCPR updates of the Beat branch.

Each stage uses its final configured endpoint. Training performs no checkpoint ranking or intermediate downstream evaluation.
The base Beat objective masks ROI tokens after the continuous stem. The auxiliary objective erases the selected input interval and guard and excludes hidden keys.

The configuration uses one GPU, effective batch 2048, Global microbatch 2048, and Beat microbatch 32 with 64 accumulation steps.
Use `--stage 1` or `--stage 2` to run one stage. Repeat the same command with unchanged data, configuration and output directory to recover committed training state.
Stage 2 initializes a fresh optimizer; subsequent recovery restores its saved state.

### Slurm

```bash
export BA_PYTHON=/path/to/environment/bin/python
export BA_DUMP=/data/mimic_preprocessed.npy
export BA_PEAKS=/data/mimic_rpeaks.npy
export BA_OUTPUT="$PWD/outputs/seed0"
export BA_SLURM_PARTITION=your_gpu_partition
export BA_SLURM_TIME=7-00:00:00
bash scripts/submit.sh
```

Set the requested time to an allowed site limit. The GPU allocation runs both stages in sequence.

## Inference

Pretraining exports `outputs/seed0/encoder.pt`.

```python
import numpy as np
from models import from_pretrained

model = from_pretrained("outputs/seed0/encoder.pt", "cuda:0")
raw = np.load("waveforms.npy", mmap_mode="r")
peaks = np.load("rpeaks.npy", mmap_mode="r")
features = model.encode(raw[:16], peaks[:16])
```

The 384-dimensional representation concatenates the Global patch-token mean and the Beat mean.
Beat readout averages all 40 clean tokens per beat, then up to 16 complete valid beats.
A record with no valid beat receives a zero Beat vector.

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

This entrypoint fits frozen OvR Logistic Regression probes. It does not update encoders.
Waveforms and peaks use the pretraining format. Task metadata contains row-aligned `labels` `[N,C]`,
`split` (`train`, `val`, `test`) and `patient_id` `[N]`, with disjoint patient groups.
Run each task separately. Evaluation uses 1%/10%/100% labeled Train records, seeds 42–51,
and a 16-candidate search selected by Validation BCE. Scalers are fitted only to the labeled Train subset.

## License

MIT. The repository as a whole is distributed under the MIT license; the copyright
notice for the ECG-JEPA components it incorporates is retained in `LICENSE` and
detailed in `THIRD_PARTY_NOTICES.md`.
