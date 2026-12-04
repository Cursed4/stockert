"""Stage 4 (part 2): our model vs Maia-2 on the same held-out test positions.

Both models are restricted to legal moves, and the top move is compared with the move
the human actually played (top-1 move match), per 100-point rating band.

Caveat: our shards do not store the time control, so Maia-2's two models (blitz and
rapid) are both reported. Our data mixes blitz, rapid and classical.

Usage (from human-chess-bot):
    python scripts/compare_maia.py --checkpoint runs/full/checkpoints/latest.pt --data data/full/shards --per-band 300
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import chess
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hcb.dataset import list_shards, make_cond  # noqa: E402
from hcb.encoding import records_to_planes  # noqa: E402
from hcb.moves import index_to_move  # noqa: E402
from hcb.pipeline import BAND_WIDTH, MIN_ELO, NUM_BANDS  # noqa: E402
from scripts.check_shards import rebuild_board  # noqa: E402
from scripts.evaluate import load_model  # noqa: E402


def sample_test_positions(shards, per_band: int):
    """First `per_band` positions in each rating band, in shard order (deterministic)."""
    taken = np.zeros(NUM_BANDS, dtype=int)
    out = []
    for f in shards:
        with np.load(f) as z:
            bands = z["band"].astype(int)
            for i in range(len(bands)):
                b = bands[i]
                if taken[b] >= per_band:
                    continue
                taken[b] += 1
                rec = {
                    "boards": z["boards"][i], "castle": int(z["castle"][i]), "ep": int(z["ep"][i]),
                    "rep": int(z["rep"][i]), "white": int(z["white"][i]), "move": int(z["move"][i]),
                    "own": int(z["own_elo"][i]), "opp": int(z["opp_elo"][i]),
                    "profile": z["profile"][i].astype(np.float32), "clock": float(z["clock"][i]),
                    "band": int(b),
                }
                out.append(rec)
        if (taken >= per_band).all():
            break
    return out


@torch.no_grad()
def ours_top1(model, device, rec):
    planes = records_to_planes(
        rec["boards"][None], np.array([rec["castle"]]), np.array([rec["ep"]]),
        np.array([rec["rep"]]), np.array([rec["white"]]),
    )
    cond = make_cond([rec["own"]], [rec["opp"]], [rec["profile"]], [rec["clock"]])
    logits, _ = model(torch.from_numpy(planes).to(device), torch.from_numpy(cond).to(device))
    logits = logits[0].cpu().numpy()
    board = rebuild_board(rec["boards"][0], rec["white"], rec["castle"], rec["ep"])
    black = board.turn == chess.BLACK
    legal = list(board.legal_moves)
    from hcb.moves import label_index
    idx = np.array([label_index(m, black) for m in legal])
    best = legal[int(np.argmax(logits[idx]))]
    return best.uci(), board


def maia_top1(maia, prepared, board: chess.Board, rec):
    from maia2.inference import inference_each
    probs, _ = inference_each(maia, prepared, board.fen(), rec["own"], rec["opp"])
    return max(probs, key=probs.get)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--per-band", type=int, default=300)
    ap.add_argument("--maia-types", default="rapid,blitz")
    ap.add_argument("--models-dir", type=Path, default=Path("models"))
    ap.add_argument("--out", type=Path, default=None, help="optional CSV of results")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ours = load_model(args.checkpoint, device)

    from maia2 import model as maia_model
    from maia2.inference import prepare

    maias = {}
    for t in [s.strip() for s in args.maia_types.split(",") if s.strip()]:
        maias[t] = maia_model.from_pretrained(type=t, device=str(device), save_root=str(args.models_dir))
    prepared = prepare()

    shards = list_shards(args.data / "test")
    recs = sample_test_positions(shards, args.per_band)
    print(f"test positions compared: {len(recs)}")

    counts = np.zeros(NUM_BANDS)
    hit_ours = np.zeros(NUM_BANDS)
    hit_maia = {t: np.zeros(NUM_BANDS) for t in maias}
    for rec in recs:
        b = rec["band"]
        truth = index_to_move(rec["move"], rec["white"] == 0).uci()
        ours_move, board = ours_top1(ours, device, rec)
        counts[b] += 1
        hit_ours[b] += ours_move == truth
        for t, m in maias.items():
            hit_maia[t][b] += maia_top1(m, prepared, board, rec) == truth

    names = ["ours"] + [f"maia2-{t}" for t in maias]
    header = f"{'band':>11} {'n':>5} " + " ".join(f"{n:>12}" for n in names)
    print("\nTop-1 move match with the human's move (legal moves only)")
    print(header)
    rows = []
    for b in range(NUM_BANDS):
        lo = MIN_ELO + b * BAND_WIDTH
        if counts[b] == 0:
            continue
        vals = [hit_ours[b] / counts[b]] + [hit_maia[t][b] / counts[b] for t in maias]
        rows.append((lo, int(counts[b]), vals))
        print(f"{lo:>5}-{lo + BAND_WIDTH:<5} {int(counts[b]):>5} " + " ".join(f"{v:>12.3f}" for v in vals))
    total = counts.sum()
    overall = [hit_ours.sum() / total] + [hit_maia[t].sum() / total for t in maias]
    print(f"{'all':>11} {int(total):>5} " + " ".join(f"{v:>12.3f}" for v in overall))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            f.write("band_low,n," + ",".join(names) + "\n")
            for lo, n, vals in rows:
                f.write(f"{lo},{n}," + ",".join(f"{v:.4f}" for v in vals) + "\n")
            f.write(f"all,{int(total)}," + ",".join(f"{v:.4f}" for v in overall) + "\n")
        print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
