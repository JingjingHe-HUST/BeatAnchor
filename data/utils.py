from pathlib import Path

import numpy as np

from utils.io import read, sha, write


def prepare(dump: Path, peaks: Path, output: Path) -> dict:
    dump, peaks = dump.expanduser().resolve(), peaks.expanduser().resolve()
    raw = np.load(dump, mmap_mode='r', allow_pickle=False)
    positions = np.load(peaks, mmap_mode='r', allow_pickle=False)
    if raw.ndim != 3 or raw.shape[1:] != (5000, 12) or raw.dtype != np.float16 or not len(raw):
        raise ValueError('Waveforms must be float16 [N,5000,12].')
    if positions.ndim != 2 or len(positions) != len(raw) or not positions.shape[1]:
        raise ValueError('R peaks must be row-aligned [N,K].')
    if not np.issubdtype(positions.dtype, np.integer) or positions.min() < -1 or positions.max() >= 5000:
        raise ValueError('R peaks must be integer sample indices 0..4999, padded with -1.')
    stat = dump.stat()
    info = dict(dump=str(dump), peaks=str(peaks), raw_shape=list(raw.shape),
                raw_size=stat.st_size, raw_mtime_ns=stat.st_mtime_ns, peaks_sha256=sha(peaks))
    path = output / 'prepared.json'
    if path.exists() and read(path) != info:
        raise ValueError('Data identity changed; use a new output directory.')
    write(path, info)
    return info


def validate_prepared(output: Path) -> None:
    info = read(output / 'prepared.json')
    stat = Path(info['dump']).stat()
    if stat.st_size != info['raw_size'] or stat.st_mtime_ns != info['raw_mtime_ns']:
        raise ValueError('Waveforms changed after preparation.')
    if sha(Path(info['peaks'])) != info['peaks_sha256']:
        raise ValueError('R peaks changed after preparation.')


def select_peaks(peaks, maximum: int, exclude_other: bool = False):
    p = np.unique(np.asarray(peaks,dtype=np.int64))
    all_p = p[(p>=0)&(p<5000)]
    p = p[(p>=125)&(p<=4775)]
    if exclude_other:
        p = np.array([v for v in p if not np.any((all_p!=v)&(all_p>=v-125)&(all_p<=v+225))],np.int64)
    if len(p)>maximum:
        p = p[np.round(np.linspace(0,len(p)-1,maximum)).astype(int)]
    selected = np.zeros(maximum,np.float32)
    valid = np.zeros(maximum,bool)
    selected[:len(p)],valid[:len(p)] = p,True
    return selected,valid

