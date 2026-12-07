"""Fit the Chess.com -> Stockert (Lichess scale) rating map from real rating pairs.

The default map in hcb/rating.py is measured by matching move accuracy (see docs/rating.md).
This script is another way to set it: fit a line to pairs of ratings held by the same people on
both sites (for example a published comparison table, or accounts you know).

Input: a CSV file with two numbers per line: chesscom_rating,lichess_rating
(a header line is fine). Use one time control for both columns, e.g. blitz with blitz.

Usage (from human-chess-bot):
    python scripts/fit_rating_map.py pairs.csv --source "where the pairs came from"
The board app picks the result up from data/rating_maps.json.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hcb.rating import fit_rating_map, load_maps, save_maps  # noqa: E402


def read_pairs(path: Path):
    pairs = []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            try:
                pairs.append((float(row[0]), float(row[1])))
            except (ValueError, IndexError):
                continue  # header or blank line
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", type=Path)
    ap.add_argument("--site", default="chesscom")
    ap.add_argument("--source", default="")
    ap.add_argument("--out", type=Path, default=Path("data/rating_maps.json"))
    args = ap.parse_args()

    pairs = read_pairs(args.pairs)
    m = fit_rating_map(pairs, source=args.source or f"fit to {len(pairs)} pairs from {args.pairs.name}")
    resid = [y - m.to_sr(x) for x, y in pairs]
    rmse = math.sqrt(sum(r * r for r in resid) / len(resid))
    print(f"pairs: {len(pairs)}")
    print(f"stockert = {m.slope:.4f} * {args.site} + {m.intercept:.1f}   (typical miss: {rmse:.0f} points)")
    for x in (800, 1200, 1600, 2000, 2400):
        print(f"  {args.site} {x} -> stockert {m.to_sr(x):.0f}")

    maps = load_maps(args.out)
    maps[args.site] = m
    save_maps(args.out, maps)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
