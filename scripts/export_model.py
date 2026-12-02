import argparse
from pathlib import Path

from utils.io import atomic_save, load, sha


def export_model(output: Path, destination: Path) -> None:
    first = load(output / 'checkpoints/stage1/final.pt')
    second = load(output / 'checkpoints/stage2/final.pt')
    if second['contract']['stage1_sha256'] != sha(output / 'checkpoints/stage1/final.pt'):
        raise ValueError('The two training endpoints do not belong to the same run.')
    atomic_save(destination, dict(
        format='beatanchor_encoder_v1', config=first['contract']['config'], model={
        'global': {key.removeprefix('target_encoder.'): value for key, value in
                   first['model']['global'].items() if key.startswith('target_encoder.')},
        'beat': second['beat_target'],
    }))


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    export_model(args.out, args.destination)


if __name__ == '__main__':
    main()
