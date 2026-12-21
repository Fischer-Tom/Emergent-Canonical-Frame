"""Export a training checkpoint for standalone inference without changing precision."""

import argparse
from pathlib import Path

import torch

from emergent_canonical_frame.checkpoint import read_checkpoint


def export_checkpoint(source: Path, output: Path) -> None:
    data = read_checkpoint(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        try:
            torch.save(data, stream)
        except BaseException:
            output.unlink(missing_ok=True)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="training checkpoint (latest.pt)")
    parser.add_argument("output", type=Path, help="new inference checkpoint path")
    args = parser.parse_args()
    try:
        export_checkpoint(args.source, args.output)
    except FileExistsError:
        parser.error(f"Refusing to overwrite {args.output}")
    print(f"Saved {args.output} ({args.output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
