#!/usr/bin/env python3
"""Screen extracted morphology assets without a generative model.

The output is an auditable JSONL sidecar.  It never deletes source files.  Use it
after each book is extracted and review the uncertain rows against the rendered
PDF page before promoting accepted rows.
"""

import argparse
import json
from pathlib import Path

from adenoma_agent.morphology_library.extract import read_jsonl, write_jsonl
from adenoma_agent.morphology_library.visual_filter import screen_asset


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for asset in read_jsonl(args.assets):
        if not asset.get("image_path"):
            continue
        rows.append(screen_asset(asset, args.image_root))
    write_jsonl(args.output, rows)
    counts = {}
    for row in rows:
        counts[row["decision"]] = counts.get(row["decision"], 0) + 1
    print(json.dumps({"total": len(rows), "decisions": counts, "output": str(args.output)}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
