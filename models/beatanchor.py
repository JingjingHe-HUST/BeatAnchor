from pathlib import Path

import numpy as np
import torch
from torch import nn

from models.beat_encoder import BeatConfig, BeatEncoder
from data.transforms import beat_preprocess, global_preprocess
from data.utils import select_peaks
from utils.io import load
from configs.pretrain import Config
from models.vision_transformer import VisionTransformer


class BeatAnchor(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.global_encoder = VisionTransformer(Config(**config['global_model']))
        self.beat_encoder = BeatEncoder(BeatConfig.from_spec(config['beat']))

    def forward(self, global_x: torch.Tensor, beat_x: torch.Tensor,
                peaks: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        global_features = self.global_encoder(global_x).mean(1)
        beat_features = self.beat_encoder.representation(beat_x, peaks, valid)
        return torch.cat((global_features, beat_features), dim=1)

    @torch.inference_mode()
    def encode(self, raw: np.ndarray, peaks: np.ndarray) -> torch.Tensor:
        self.eval()
        if raw.ndim != 3 or raw.shape[1:] != (5000, 12) or len(raw) == 0:
            raise ValueError('Expected nonempty waveforms [N,5000,12].')
        if peaks.ndim != 2 or len(raw) != len(peaks):
            raise ValueError('Expected row-aligned R peaks [N,K].')
        device = next(self.parameters()).device
        gx, bx, ps, vs = [], [], [], []
        settings = self.config['beat']
        for waveform, positions in zip(raw, peaks):
            selected, valid = select_peaks(positions, settings['readout_max_beats'],
                                           settings['readout_exclude_other'])
            for i in np.flatnonzero(valid):
                if not np.isfinite(waveform[int(selected[i])-125:int(selected[i])+225]).all():
                    valid[i] = False
            gx.append(global_preprocess(waveform))
            bx.append(beat_preprocess(waveform))
            ps.append(selected)
            vs.append(valid)
        return self(*[torch.from_numpy(np.stack(values)).to(device) for values in (gx, bx, ps, vs)])


def from_pretrained(path: str | Path, device: str = 'cpu') -> BeatAnchor:
    payload = load(Path(path))
    if payload['format'] != 'beatanchor_encoder_v1':
        raise ValueError('Expected a BeatAnchor encoder checkpoint.')
    model = BeatAnchor(payload['config'])
    model.global_encoder.load_state_dict(payload['model']['global'], strict=True)
    model.beat_encoder.load_state_dict(payload['model']['beat'], strict=True)
    return model.requires_grad_(False).to(device).eval()

