"""Score every move of the sampled games with Stockfish.

For each player in each game this writes one line: the player's rating, average centipawn loss,
and accuracy. Accuracy uses the formula Lichess publishes: an engine score becomes a win chance,
and a move's accuracy falls with the win chance it gives away.

    win%      = 50 + 50 * (2 / (1 + exp(-0.00368208 * centipawns)) - 1)
    accuracy% = 103.1668 * exp(-0.04354 * (win% before - win% after)) - 3.1669     (kept in 0..100)

A player's game accuracy here is the plain average over their moves. Stockfish searches a fixed
number of nodes per position, so the result does not depend on how fast the machine is.

Usage (from human-chess-bot):
    python scripts/accuracy_analyze.py data/accuracy/lichess_games.jsonl
    python scripts/accuracy_analyze.py data/accuracy/chesscom_games.jsonl
The output goes next to the input as <name>_scored.jsonl. A stopped run can be started again.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import shutil
from pathlib import Path

import chess
import chess.engine

MATE_CP = 1000
MAX_PLIES = 160

_engine = None
_nodes = 0


def win_percent(cp: float) -> float:
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * cp)) - 1.0)


def move_accuracy(win_before: float, win_after: float) -> float:
    if win_after >= win_before:
        return 100.0
    return max(0.0, min(100.0, 103.1668 * math.exp(-0.04354 * (win_before - win_after)) - 3.1669))


def _init(stockfish: str, nodes: int):
    global _engine, _nodes
    _engine = chess.engine.SimpleEngine.popen_uci(stockfish)
    _engine.configure({"Threads": 1, "Hash": 32})
    _nodes = nodes


def white_cp(board: chess.Board) -> int:
    """Engine score in centipawns from White's side, kept within +/- MATE_CP."""
    if board.is_checkmate():
        return -MATE_CP if board.turn == chess.WHITE else MATE_CP
    if board.is_game_over():
        return 0
    info = _engine.analyse(board, chess.engine.Limit(nodes=_nodes))
    return max(-MATE_CP, min(MATE_CP, info["score"].white().score(mate_score=MATE_CP)))


def score_game(job):
    index, g = job
    board = chess.Board()
    evals = [white_cp(board)]
    for uci in g["moves"][:MAX_PLIES]:
        board.push_uci(uci)
        evals.append(white_cp(board))
    rows = []
    for color, sign, key in ((chess.WHITE, 1, "white"), (chess.BLACK, -1, "black")):
        losses, accs = [], []
        for ply in range(len(evals) - 1):
            if (ply % 2 == 0) != (color == chess.WHITE):
                continue
            before, after = sign * evals[ply], sign * evals[ply + 1]
            losses.append(max(0, before - after))
            accs.append(move_accuracy(win_percent(before), win_percent(after)))
        if not losses:
            continue
        other = "black" if key == "white" else "white"
        site_acc = g.get("site_accuracy")
        rows.append({
            "game": index, "site": g["site"], "time_class": g["time_class"],
            "time_control": g.get("time_control", ""), "color": key,
            "rating": g[key], "opponent": g[other], "moves": len(losses),
            "acpl": sum(losses) / len(losses), "accuracy": sum(accs) / len(accs),
            "site_accuracy": (site_acc[0 if key == "white" else 1] if site_acc else None),
        })
    return index, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("games", type=Path)
    ap.add_argument("--nodes", type=int, default=15000, help="Stockfish nodes per position")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count()))
    ap.add_argument("--time-class", default=None, help="only this time class (blitz or rapid)")
    ap.add_argument("--stockfish", default=shutil.which("stockfish") or "/usr/games/stockfish")
    args = ap.parse_args()

    out = args.games.with_name(args.games.stem + "_scored.jsonl")
    done = set()
    if out.exists():
        with open(out) as f:
            done = {json.loads(line)["game"] for line in f if line.strip()}
    jobs = []
    with open(args.games) as f:
        for i, line in enumerate(f):
            g = json.loads(line)
            if i in done or (args.time_class and g["time_class"] != args.time_class):
                continue
            jobs.append((i, g))
    print(f"{len(jobs)} games to score ({len(done)} already done), {args.nodes} nodes per position", flush=True)

    with mp.Pool(args.workers, initializer=_init, initargs=(args.stockfish, args.nodes)) as pool, open(out, "a") as f:
        for n, (_, rows) in enumerate(pool.imap_unordered(score_game, jobs, chunksize=2), 1):
            for row in rows:
                f.write(json.dumps(row) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"scored {n}/{len(jobs)}", flush=True)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
