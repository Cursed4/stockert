"""Stage 4 (part 3): blunder rate of the bot vs real players, judged by Stockfish.

For each sampled test position:
  * best  = Stockfish's best move score (centipawns, side to move)
  * human = score after the move the human played
  * bot   = score after the move the bot picks (sampled at the band's rating)
  * loss  = best - score of that move (never negative)
  * blunder = loss >= 200 centipawns (a clear mistake; mate scores are capped at +/-1000)

Stockfish is run at a shallow depth so this is quick. Reported per 100-point band.
Caveat: the bot is judged from positions with no move history (rebuilt boards).

Usage (from human-chess-bot):
    python scripts/blunder_check.py --checkpoint runs/full/checkpoints/latest.pt --data data/full/shards --per-band 200
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hcb.app.engine import Bot  # noqa: E402
from hcb.dataset import list_shards  # noqa: E402
from hcb.moves import index_to_move  # noqa: E402
from hcb.pipeline import BAND_WIDTH, MIN_ELO, NUM_BANDS  # noqa: E402
from scripts.compare_maia import sample_test_positions  # noqa: E402
from scripts.check_shards import rebuild_board  # noqa: E402
from scripts.evaluate import load_model  # noqa: E402

BLUNDER_CP = 200
MATE_CP = 1000


def score_cp(info_score: chess.engine.PovScore, pov: chess.Color) -> int:
    return info_score.pov(pov).score(mate_score=MATE_CP)


def eval_move(engine, board: chess.Board, move: chess.Move, depth: int) -> int:
    """Centipawn score for the mover after playing `move`."""
    mover = board.turn
    board.push(move)
    try:
        info = engine.analyse(board, chess.engine.Limit(depth=depth))
        # After the move, the opponent is to move: their score is from their point of view.
        return -score_cp(info["score"], board.turn)
    finally:
        board.pop()


def best_cp(engine, board: chess.Board, depth: int) -> int:
    info = engine.analyse(board, chess.engine.Limit(depth=depth))
    return score_cp(info["score"], board.turn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--per-band", type=int, default=200)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--stockfish", default=shutil.which("stockfish") or "/usr/games/stockfish")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device)
    bot = Bot(model, device, seed=0)

    recs = sample_test_positions(list_shards(args.data / "test"), args.per_band)
    print(f"positions: {len(recs)}  stockfish depth: {args.depth}")

    engine = chess.engine.SimpleEngine.popen_uci(args.stockfish)
    stats = {k: np.zeros(NUM_BANDS) for k in ("n", "human_blunder", "bot_blunder", "human_loss", "bot_loss")}
    try:
        for rec in recs:
            b = rec["band"]
            board = rebuild_board(rec["boards"][0], rec["white"], rec["castle"], rec["ep"])
            human = index_to_move(rec["move"], board.turn == chess.BLACK)
            if human not in board.legal_moves:
                continue
            rating = MIN_ELO + b * BAND_WIDTH + BAND_WIDTH // 2
            bot_move = bot.choose(board.copy(stack=False), [], rating, (1 / 3, 1 / 3, 1 / 3), args.temperature)

            best = best_cp(engine, board, args.depth)
            loss_h = max(0, best - eval_move(engine, board, human, args.depth))
            loss_b = max(0, best - eval_move(engine, board, bot_move, args.depth))

            stats["n"][b] += 1
            stats["human_loss"][b] += loss_h
            stats["bot_loss"][b] += loss_b
            stats["human_blunder"][b] += loss_h >= BLUNDER_CP
            stats["bot_blunder"][b] += loss_b >= BLUNDER_CP
    finally:
        engine.quit()

    lines = []
    header = f"{'band':>11} {'n':>5} {'human blunder%':>15} {'bot blunder%':>13} {'human avg loss':>15} {'bot avg loss':>13}"
    print(header)
    lines.append("band_low,n,human_blunder_rate,bot_blunder_rate,human_avg_loss_cp,bot_avg_loss_cp")
    for b in range(NUM_BANDS):
        n = stats["n"][b]
        if n == 0:
            continue
        lo = MIN_ELO + b * BAND_WIDTH
        hb, bb = stats["human_blunder"][b] / n, stats["bot_blunder"][b] / n
        hl, bl = stats["human_loss"][b] / n, stats["bot_loss"][b] / n
        print(f"{lo:>5}-{lo + BAND_WIDTH:<5} {int(n):>5} {100 * hb:>14.1f}% {100 * bb:>12.1f}% {hl:>15.1f} {bl:>13.1f}")
        lines.append(f"{lo},{int(n)},{hb:.4f},{bb:.4f},{hl:.1f},{bl:.1f}")
    total = stats["n"].sum()
    if total:
        hb = stats["human_blunder"].sum() / total
        bb = stats["bot_blunder"].sum() / total
        print(f"{'all':>11} {int(total):>5} {100 * hb:>14.1f}% {100 * bb:>12.1f}%")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(lines) + "\n")
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
