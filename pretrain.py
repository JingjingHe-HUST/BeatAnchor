import argparse
import logging.config
from pathlib import Path

import torch

from data.utils import prepare, validate_prepared
from scripts.export_model import export_model
from scripts.training import train_stage1, train_stage2
from utils.io import barrier, read, validate


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='BeatAnchor pretraining', allow_abbrev=False)
    parser.add_argument('--config', type=Path, default=Path(__file__).parent/'configs/pretrain/BeatAnchor.yaml')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--peaks', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', choices=('all', '1', '2'), default='all')
    return parser


def main() -> None:
    args = parser().parse_args()
    torch.set_num_threads(1)
    logging.config.fileConfig(Path(__file__).parent/'logging.ini', disable_existing_loggers=False)
    config = read(args.config)
    runtime = config['runtime']
    validate(config, runtime)
    output = args.out.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (args.data is None) != (args.peaks is None):
        raise ValueError('Provide --data and --peaks together.')
    if args.data is not None:
        prepare(args.data, args.peaks, output)
    elif not (output/'prepared.json').exists():
        raise ValueError('Provide --data and --peaks for a new run.')
    validate_prepared(output)
    try:
        if args.stage in ('all', '1'):
            train_stage1(config, runtime, output, config['stage1']['steps'])
        if args.stage in ('all', '2'):
            train_stage2(config, runtime, output)
            export_model(output, output/'encoder.pt')
            barrier()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
