import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from utils.io import sha, write, read
from models import from_pretrained


def probabilities(heads: list, features: np.ndarray) -> np.ndarray:
    return np.column_stack([np.full(len(features), head) if isinstance(head, float)
                            else head.predict_proba(features)[:, 1] for head in heads])


def metrics(labels: np.ndarray, prediction: np.ndarray) -> dict:
    probability = np.clip(prediction.astype(np.float64), 1e-15, 1-1e-15)
    auc, ap = [], []
    for column in range(labels.shape[1]):
        y, p = labels[:, column], probability[:, column]
        auc.append(float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None)
        ap.append(float(average_precision_score(y, p)) if y.sum() else 0.)
    valid = [value for value in auc if value is not None]
    return dict(macro_auc=float(np.mean(valid)) if valid else None,
                macro_ap=float(np.mean(ap)), valid_auc_classes=len(valid),
                bce=float(-(labels*np.log(probability)+(1-labels)*np.log1p(-probability)).mean()),
                per_class_auc=auc, per_class_ap=ap)


def fit_probe(x: np.ndarray, y: np.ndarray, xv: np.ndarray, yv: np.ndarray, seed: int, settings: dict | None = None):
    settings = settings or dict(scale=[True,False], C=[.01,.1,1.,10.], class_weight=[None,'balanced'], max_iter=10000)
    chosen = None
    minimum = float('inf')
    with threadpool_limits(limits=1):
        for scale in settings['scale']:
            scaler = StandardScaler().fit(x) if scale else None
            xt = scaler.transform(x) if scaler else x
            validation = scaler.transform(xv) if scaler else xv
            for c in settings['C']:
                for weight in settings['class_weight']:
                    heads = []
                    for column in range(y.shape[1]):
                        classes = np.unique(y[:, column])
                        if len(classes) == 1:
                            heads.append(float(classes[0]))
                        else:
                            head = LogisticRegression(C=c, class_weight=weight, max_iter=settings['max_iter'],
                                                      solver='lbfgs', random_state=seed)
                            head.fit(xt, y[:, column])
                            heads.append(head)
                    loss = metrics(yv, probabilities(heads, validation))['bce']
                    if loss < minimum:
                        minimum = loss
                        chosen = (scaler, heads, dict(scale=scale, C=c, class_weight=weight, val_bce=loss))
    return chosen


def evaluate(checkpoint: Path, dump: Path, peaks: Path, metadata: Path, output: Path,
             device: str, batch: int = 16, fractions=(.01, .1, 1.), seeds=range(42, 52), settings: dict | None = None) -> None:
    raw = np.load(dump, mmap_mode='r', allow_pickle=False)
    positions = np.load(peaks, mmap_mode='r', allow_pickle=False)
    with np.load(metadata, allow_pickle=False) as info:
        labels, split, patients = info['labels'], info['split'].astype(str), info['patient_id'].astype(str)
        names = info['names'].astype(str).tolist() if 'names' in info else list(range(labels.shape[1]))
    if raw.ndim != 3 or raw.shape[1:] != (5000, 12) or raw.dtype != np.float16:
        raise ValueError('Evaluation waveforms must be source-order float16 [N,5000,12].')
    if positions.ndim != 2 or not np.issubdtype(positions.dtype, np.integer) or positions.min() < -1 or positions.max() >= 5000:
        raise ValueError('Invalid R-peak array.')
    if labels.ndim != 2 or not np.isin(labels, [0, 1]).all():
        raise ValueError('Labels must be a binary [N,C] matrix.')
    if not len(raw) == len(positions) == len(labels) == len(split) == len(patients):
        raise ValueError('Waveforms, R peaks and task metadata must have identical row order and count.')
    if split.ndim != 1 or patients.ndim != 1 or set(split) != {'train', 'val', 'test'}:
        raise ValueError('Provide nonempty train/val/test splits and one patient ID per row.')
    if np.isin(patients, ['', '-1', 'nan', 'None', 'unknown']).any():
        raise ValueError('Patient IDs must be known.')
    groups = {name: set(patients[split == name]) for name in ('train', 'val', 'test')}
    if any(groups[a] & groups[b] for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test'))):
        raise ValueError('Patient groups overlap splits.')
    if batch <= 0 or any(not 0 < fraction <= 1 for fraction in fractions):
        raise ValueError('Batch size and label fractions must be positive.')
    output.mkdir(parents=True, exist_ok=True)
    model = from_pretrained(checkpoint, device)
    features = np.concatenate([model.encode(raw[left:left+batch], positions[left:left+batch]).cpu().numpy()
                               for left in range(0, len(raw), batch)])
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite frozen features.')
    train, val, test = [np.flatnonzero(split == name) for name in ('train', 'val', 'test')]
    rows = []
    for fraction in fractions:
        count = int(np.floor(len(train)*fraction))
        if count < 1:
            raise ValueError('Label subset is empty at the requested fraction.')
        for seed in seeds:
            take = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed))[:count].numpy()
            ids = train[take]
            scaler, heads, parameters = fit_probe(features[ids], labels[ids], features[val], labels[val], seed, settings)
            prediction = probabilities(heads, scaler.transform(features[test]) if scaler else features[test])
            result = dict(fraction=float(fraction), seed=seed, train_records=count,
                          parameters=parameters, test=metrics(labels[test], prediction))
            rows.append(result)
            np.savez_compressed(output/f'predictions_{fraction:g}_{seed}.npz', labels=labels[test],
                                probabilities=prediction, patient_id=patients[test], row_index=test)
            print(f'labels={fraction:g} seed={seed} TestAUC={result["test"]["macro_auc"]}', flush=True)
    summary = []
    for fraction in fractions:
        entries = [row['test'] for row in rows if row['fraction'] == fraction]
        values = [entry['macro_auc'] for entry in entries if entry['macro_auc'] is not None]
        aps = [entry['macro_ap'] for entry in entries]
        summary.append(dict(fraction=float(fraction), macro_auc_mean=float(np.mean(values)) if values else None,
                            macro_auc_std=float(np.std(values, ddof=1)) if len(values) > 1 else 0.,
                            macro_ap_mean=float(np.mean(aps)), macro_ap_std=float(np.std(aps, ddof=1)) if len(aps) > 1 else 0.))
    write(output/'results.json', dict(checkpoint_sha256=sha(checkpoint), metadata_sha256=sha(metadata),
                                     class_names=names, results=rows, summary=summary))


def main() -> None:
    parser = argparse.ArgumentParser(description='BeatAnchor frozen evaluation', allow_abbrev=False)
    for name in ('checkpoint', 'dump', 'peaks', 'metadata', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--config', type=Path, default=Path(__file__).parent/'configs/eval/linear.yaml')
    parser.add_argument('--batch', type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    settings = read(args.config)
    evaluate(args.checkpoint, args.dump, args.peaks, args.metadata, args.output, args.device,
             args.batch or settings['batch'], settings['fractions'], settings['seeds'], settings)


if __name__ == '__main__':
    main()
