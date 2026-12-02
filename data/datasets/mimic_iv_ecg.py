from pathlib import Path

import numpy as np
from torch.utils.data import Dataset, Sampler

from data.transforms import global_preprocess, beat_preprocess
from data.utils import select_peaks
from data.masks import local_mask


class LogicalBatches(Sampler):
    def __init__(self, start: int, stop: int, effective: int, rank: int, world: int):
        self.start,self.stop,self.local,self.rank = start,stop,effective//world,rank
    def __iter__(self):
        for step in range(self.start,self.stop):
            yield [(step,self.rank*self.local+i) for i in range(self.local)]
    def __len__(self):
        return self.stop-self.start


class Records(Dataset):
    def __init__(self, dump: Path, peaks: Path, seed: int, max_beats: int = 20,
                 continuation: bool = False, exclude_other: bool = True):
        self.dump,self.peaks_path,self.seed = Path(dump),Path(peaks),seed
        self.maximum,self.continuation = max_beats,continuation
        self.exclude_other = exclude_other
        self._raw,self._peaks = None,None
    def arrays(self):
        if self._raw is None:
            self._raw = np.load(self.dump,mmap_mode='r',allow_pickle=False)
            self._peaks = np.load(self.peaks_path,mmap_mode='r',allow_pickle=False)
        return self._raw,self._peaks
    def __getstate__(self):
        value = self.__dict__.copy();value['_raw']=value['_peaks']=None;return value
    def __len__(self):
        return len(self.arrays()[0])
    def __getitem__(self,key):
        step,slot = key
        raw,peaks = self.arrays()
        rng = np.random.default_rng(np.random.SeedSequence([self.seed,step,slot,31]))
        initial = int(rng.integers(len(raw)))
        candidate = initial
        for attempt in range(256):
            p,valid = select_peaks(peaks[candidate],self.maximum,exclude_other=self.exclude_other)
            value = np.asarray(raw[candidate])
            for i in np.flatnonzero(valid):
                left,right = int(p[i])-125,int(p[i])+225
                if not np.isfinite(value[left:right]).all():
                    valid[i] = False
            if valid.any():
                break
            candidate = int(rng.integers(len(raw)))
        else:
            raise ValueError('Could not sample a record with a complete eligible heartbeat after256 attempts.')
        global_index = candidate if self.continuation else initial
        global_raw = raw[global_index]
        mseed = int(np.random.SeedSequence([self.seed,step,slot,73]).generate_state(1)[0])
        mask = local_mask(valid,np.random.RandomState(mseed))
        return dict(gx=global_preprocess(global_raw),bx=beat_preprocess(value),peaks=p,valid=valid,
                    mask=mask,record_id=np.int64(candidate),global_record_id=np.int64(global_index),
                    key=np.array([step,slot],np.int64))

