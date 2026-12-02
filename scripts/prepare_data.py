import argparse
import json
from pathlib import Path

from data.utils import prepare


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--peaks', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.data, args.peaks, args.out), indent=2))


if __name__ == '__main__':
    main()
