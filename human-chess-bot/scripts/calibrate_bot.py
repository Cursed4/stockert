"""Measure how strong the bot really is at each rating setting (bot against itself).

The rating setting tells the model which humans to imitate. That is not proof that the "1800"
setting really beats the "1400" setting as often as the rating curve says. This script checks:
neighbouring settings play each other, the score gives the real gap between them (the rating
curve turned around, with the scale of 650 that real games follow), and the gaps add up to a
ladder of measured strengths.

Self-play only measures differences. The ladder is placed so its average equals the average of
the settings. The result is saved as JSON; the board app uses it (--calibration) as the bot's
rating when it rates your games.

Needs a trained model to mean anything. Usage (from human-chess-bot):
    python scripts/calibrate_bot.py --checkpoint runs/full/checkpoints/latest.pt --games 200
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import chess
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hcb.app.engine import HISTORY, Bot  # noqa: E402
from hcb.rating import STOCKERT_SCALE, gap_from_score, ladder_from_gaps  # noqa: E402

UNIFORM = (1 / 3, 1 / 3, 1 / 3)


def play_game(bot: Bot, white_rating: int, black_rating: int, max_plies: int, temperature: float) -> float:
    """One game. Returns White's score (1, 0.5, 0). Games that run too long count as draws."""
    board = chess.Board()
    past: list[chess.Board] = []  # most recent first
    while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
        rating = white_rating if board.turn == chess.WHITE else black_rating
        move = bot.choose(board, past[:HISTORY], rating, UNIFORM, temperature)
        past.insert(0, board.copy(stack=False))
        board.push(move)
    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return 0.5
    return 1.0 if outcome.winner == chess.WHITE else 0.0


def match(bot: Bot, low: int, high: int, games: int, max_plies: int, temperature: float) -> float:
    """Average score of the `high` setting against the `low` setting, colours alternating."""
    total = 0.0
    for i in range(games):
        if i % 2 == 0:
            total += play_game(bot, high, low, max_plies, temperature)
        else:
            total += 1.0 - play_game(bot, low, high, max_plies, temperature)
    return total / games


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--settings", default="800,1000,1200,1400,1600,1800,2000,2200,2400")
    ap.add_argument("--games", type=int, default=200, help="games per pair of neighbouring settings")
    ap.add_argument("--max-plies", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/bot_calibration.json"))
    args = ap.parse_args()

    settings = [int(x) for x in args.settings.split(",")]
    if len(settings) < 2 or settings != sorted(set(settings)):
        raise SystemExit("--settings must be at least two different ratings in rising order")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bot = Bot.from_checkpoint(args.checkpoint, device=device, seed=args.seed)

    gaps, rows = [], []
    print(f"{'pair':>11} {'score of higher':>16} {'expected':>9} {'nominal gap':>12} {'measured gap':>13} {'+/-':>6}")
    for low, high in zip(settings, settings[1:]):
        score = match(bot, low, high, args.games, args.max_plies, args.temperature)
        gap = gap_from_score(score, args.games, STOCKERT_SCALE)
        expected = 1.0 / (1.0 + 10 ** (-(high - low) / STOCKERT_SCALE))
        # Rough 95% error of the gap from the spread of the score (0.5 per game at most).
        s = min(max(score, 0.5 / args.games), 1 - 0.5 / args.games)
        err = 1.96 * 0.5 / math.sqrt(args.games) * STOCKERT_SCALE / (math.log(10) * s * (1 - s))
        gaps.append(gap)
        rows.append({"low": low, "high": high, "score": score, "gap": gap, "error": err})
        print(f"{low:>5}-{high:<5} {score:>16.3f} {expected:>9.3f} {high - low:>12} {gap:>13.0f} {err:>6.0f}", flush=True)

    measured = ladder_from_gaps(settings, gaps)
    print("\nsetting -> measured strength (Stockert scale)")
    for s, m in zip(settings, measured):
        print(f"{s:>7} -> {m:>7.0f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "settings": settings, "measured": [round(m, 1) for m in measured], "pairs": rows,
        "games_per_pair": args.games, "temperature": args.temperature, "checkpoint": str(args.checkpoint),
    }, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
