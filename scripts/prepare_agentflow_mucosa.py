"""Batch CLI for the canonical Stage 0 preprocessing pipeline."""
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from adenoma_agent.agentflow.stages.stage0_preprocessing.pipeline import (  # noqa: E402,F401
    EXPECTED_CONFIG, init, inspect_mucosa, read, run, sha, write,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--init', action='store_true')
    p.add_argument('--limit', type=int, default=811)
    args = p.parse_args()
    if not 1 <= args.limit <= 811:
        p.error('limit must be1..811')
    if args.init:
        init(args.output)
    else:
        run(args.output, args.limit)


if __name__ == '__main__':
    main()
