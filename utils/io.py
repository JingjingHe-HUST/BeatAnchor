from __future__ import annotations

from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import random
import yaml

import numpy as np
import torch
import torch.distributed as dist

def read(path: Path) -> dict:
    path = Path(path)
    text = path.read_text(encoding='utf-8-sig')
    return yaml.safe_load(text) if path.suffix in ('.yaml', '.yml') else json.loads(text)


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def write(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)


def source_id() -> str:
    root = Path(__file__).resolve().parents[1]
    files = [root/'pretrain.py', root/'finetune.py']
    for folder in ('models', 'data', 'utils', 'scripts', 'configs'):
        files.extend((root/folder).rglob('*.py'))
    files.extend((root/'configs').rglob('*.yaml'))
    return digest({p.relative_to(root).as_posix(): sha(p) for p in sorted(files)})


def environment() -> dict:
    return dict(torch=str(torch.__version__), numpy=np.__version__,
                cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version())


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state() -> dict:
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)


def restore_rng(value: dict) -> None:
    random.setstate(value['python'])
    np.random.set_state(value['numpy'])
    torch.set_rng_state(value['torch'])
    if value['cuda'] is not None:
        torch.cuda.set_rng_state(value['cuda'])


def distributed(require_cuda: bool = True):
    rank, world, local = (int(os.environ.get(k, d)) for k, d in
                          [('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0')])
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError('Training requires CUDA inside a GPU allocation.')
    device = torch.device(f'cuda:{local}' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    if world > 1 and not dist.is_initialized():
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo', timeout=timedelta(minutes=60))
    return rank, world, device


def barrier() -> None:
    if dist.is_initialized():
        if dist.get_backend() == 'nccl':
            dist.barrier(device_ids=[torch.cuda.current_device()])
        else:
            dist.barrier()


def gather_rng(world: int) -> list:
    values = [None]*world
    if world > 1:
        dist.all_gather_object(values, rng_state())
    else:
        values[0] = rng_state()
    return values


def atomic_save(path: Path, payload, immutable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        raise FileExistsError(f'Immutable checkpoint already exists: {path}')
    tmp = path.with_name(path.name+'.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def load(path: Path) -> dict:
    return torch.load(path, map_location='cpu', weights_only=False)


def state_hash(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def validate(config: dict, profile: dict) -> None:
    batch, world = config['effective_batch'], profile['world_size']
    if batch <= 0 or world <= 0 or profile['beat_micro'] <= 0 or profile['workers'] < 0:
        raise ValueError('Batch sizes and world size must be positive; workers must be nonnegative.')
    if profile['global_micro'] * world != batch:
        raise ValueError('Global microbatch times world size must equal the effective batch.')
    if batch % (profile['beat_micro'] * world):
        raise ValueError('Effective batch must be divisible by Beat microbatch times world size.')
    gc, bc = config['global_model'], config['beat']
    if gc['steps'] != config['stage1']['steps'] or gc['batch_size'] != batch:
        raise ValueError('Global schedule must match Stage 1 steps and effective batch.')
    if gc['gradient_accumulation_steps'] != 1:
        raise ValueError('Global uses one optimizer microstep per process.')
    if gc['channel_size'] != 5000 or gc['patch_size'] != 25 or gc['num_registers'] != 1:
        raise ValueError('Global geometry requires 5000 samples, patch size 25 and one register.')
    if gc['min_block_size'] != 10 or gc['min_keep_ratio'] != .15 or gc['max_keep_ratio'] != .25:
        raise ValueError('Global block-mask configuration must match the native sampler.')
    if bc['roi_tokens'] != 40 or bc['stride'] != 5 or len(gc['channels']) != 12:
        raise ValueError('Beat geometry requires 12 leads, stride 5 and 40 ROI tokens.')
    if gc['dim'] != bc['dim'] or gc['num_heads'] <= 0:
        raise ValueError('The two encoders must have the same feature dimension.')
    if config['precision'] not in ('float32', 'bfloat16'):
        raise ValueError('Precision must be float32 or bfloat16.')
    for settings in (config['stage1'], config['stage2']):
        if settings['steps'] <= 0 or settings['resume_interval'] <= 0 or settings['log_interval'] <= 0:
            raise ValueError('Step and interval counts must be positive.')
    if config['stage1']['checkpoint_interval'] <= 0:
        raise ValueError('Checkpoint interval must be positive.')
    fit = config['stage2']['predictor_fit']
    if fit['steps'] <= 0 or fit['micro'] <= 0 or fit['checkpoint_interval'] <= 0:
        raise ValueError('Predictor fit counts must be positive.')
    if fit['effective_batch'] <= 0 or fit['effective_batch'] % (fit['micro'] * world):
        raise ValueError('Invalid predictor fit batch.')
    phases = config['stage2']['phases']
    if len(phases) != 3 or any(len(p) != 2 or not -125 <= p[0] < p[1] <= 225 for p in phases):
        raise ValueError('Provide three valid R-relative intervals within [-125,225].')
    centers = -125 + (np.arange(40)+.5)*350/40
    if any(not 1 <= ((centers >= lo) & (centers < hi)).sum() <= 20 for lo, hi in phases):
        raise ValueError('Each auxiliary interval must contain between 1 and 20 query tokens.')
    if config['stage2']['guard_samples'] < 0 or config['stage2']['auxiliary_weight'] <= 0:
        raise ValueError('Invalid phase guard or auxiliary loss weight.')
    if min(bc['train_max_beats'], bc['readout_max_beats']) <= 0:
        raise ValueError('Beat limits must be positive.')
    for settings, warmup in ((gc, 'learning_rate_warmup_steps'), (bc, 'warmup_steps')):
        if not 0 <= settings[warmup] < config['stage1']['steps']:
            raise ValueError('Stage 1 warmup must be shorter than its training horizon.')
    if not 0 <= config['stage2']['warmup_steps'] < config['stage2']['steps']:
        raise ValueError('Stage 2 warmup must be shorter than its training horizon.')


def runtime_contract(config: dict, profile: dict, prepared: Path) -> dict:
    return dict(config=config, profile=profile, prepared_sha256=sha(prepared), source=source_id(),
                environment=environment(), world_size=profile['world_size'],
                precision=config['precision'], effective_batch=config['effective_batch'])
