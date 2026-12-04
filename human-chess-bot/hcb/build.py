"""Command-line entry: stream a Lichess month into shards.

Example (PowerShell, from the human-chess-bot folder):
    python -m hcb.build --url https://database.lichess.org/standard/lichess_db_standard_rated_2026-10.pgn.zst --out data/sample --target 5000 --max-games 200000
"""

import argparse
import time
from pathlib import Path

from hcb.pipeline import run

DEFAULT_URL = "https://database.lichess.org/standard/lichess_db_standard_rated_2026-10.pgn.zst"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target", type=int, default=500_000, help="total accepted games (split across 16 bands)")
    ap.add_argument("--max-games", type=int, default=None, help="stop after reading this many games")
    ap.add_argument("--max-accepted", type=int, default=None, help="stop after keeping this many games")
    args = ap.parse_args()
    # The download can drop mid-stream. Each retry resumes from the last checkpoint.
    for attempt in range(1, 21):
        try:
            state = run(args.url, args.out, args.target, args.max_games, max_accepted=args.max_accepted)
            break
        except (OSError, EOFError, ValueError) as e:
            print(f"stream error on attempt {attempt}: {e}; resuming from checkpoint", flush=True)
            time.sleep(5)
    else:
        raise SystemExit("gave up after 20 stream errors")
    print("DONE")
    print({k: v for k, v in state.items() if k != "counters"})


if __name__ == "__main__":
    main()
