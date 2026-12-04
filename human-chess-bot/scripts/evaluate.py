"""Stage 4 evaluation (part 1): accuracy per rating band, and slider effect.

Accuracy: does the top policy move equal the move the human played? Reported per
100-point rating band on the held-out test shards. Maia / Maia-2 comparison and the
Stockfish blunder check are separate steps (they need their own weights and binaries).

Slider check: the share of Aggressive / Defensive / Passive moves the bot plays at
different slider settings, sampled on test positions. A slider works if its share rises.

Usage (PowerShell, from human-chess-bot):
    python scripts/evaluate.py --checkpoint E:\\human-chess-bot\\runs\\full\\checkpoints\\latest.pt --data E:\\human-chess-bot\\data\\shards
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import chess
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hcb.app.engine import Bot  # noqa: E402
from hcb.dataset import list_shards, make_cond  # noqa: E402
from hcb.encoding import records_to_planes  # noqa: E402
from hcb.model import HumanChessNet  # noqa: E402
from hcb.moves import NUM_MOVES  # noqa: E402
from hcb.pipeline import NUM_BANDS, MIN_ELO, BAND_WIDTH  # noqa: E402
from scripts.check_shards import rebuild_board  # noqa: E402
from hcb.tagger import tag_move  # noqa: E402


def load_model(path: Path, device):
    state = torch.load(path, map_location=device, weights_only=False)
    cfg = state["config"]
    model = HumanChessNet(channels=cfg["channels"], blocks=cfg["blocks"]).to(device)
    model.load_state_dict(state["model"])
    return model.eval()


@torch.no_grad()
def accuracy_by_band(model, shards, device, batch=512, max_per_band=2000):
    top1 = np.zeros(NUM_BANDS)
    top5 = np.zeros(NUM_BANDS)
    n = np.zeros(NUM_BANDS)
    for f in shards:
        with np.load(f) as z:
            bands = z["band"].astype(int)
            for start in range(0, len(bands), batch):
                sl = slice(start, start + batch)
                b = bands[sl]
                keep = np.array([n[x] < max_per_band for x in b]) if len(b) else np.array([], bool)
                if not keep.any():
                    continue
                idx = np.nonzero(keep)[0] + start
                planes = records_to_planes(
                    z["boards"][idx], z["castle"][idx], z["ep"][idx], z["rep"][idx], z["white"][idx]
                )
                cond = make_cond(z["own_elo"][idx], z["opp_elo"][idx], z["profile"][idx], z["clock"][idx])
                logits, _ = model(torch.from_numpy(planes).to(device), torch.from_numpy(cond).to(device))
                move = torch.from_numpy(z["move"][idx].astype(np.int64)).to(device)
                k5 = logits.topk(5, dim=1).indices
                hit1 = (k5[:, 0] == move).cpu().numpy()
                hit5 = (k5 == move[:, None]).any(dim=1).cpu().numpy()
                for j, i in enumerate(idx):
                    bb = bands[i]
                    if n[bb] < max_per_band:
                        n[bb] += 1
                        top1[bb] += hit1[j]
                        top5[bb] += hit5[j]
    return n, top1, top5


def slider_shares(bot: Bot, positions, profile, temperature=1.0, rating=1500):
    counts = np.zeros(3)
    total = 0
    for board, history in positions:
        move = bot.choose(board, history, rating, profile, temperature)
        bits = tag_move(board, move).as_bits()
        counts += np.array([bits & 1 > 0, bits & 2 > 0, bits & 4 > 0], dtype=float)
        total += 1
    return counts / max(total, 1)


def sample_positions(shards, n, seed=0):
    """Rebuilt test positions (no move history: a simplification for this check)."""
    rng = np.random.default_rng(seed)
    out = []
    for f in shards:
        with np.load(f) as z:
            boards, white, castle, ep = z["boards"], z["white"], z["castle"], z["ep"]
            pick = rng.choice(len(white), size=min(n, len(white)), replace=False)
            for i in pick:
                out.append(rebuild_board(boards[i, 0], int(white[i]), int(castle[i]), int(ep[i])))
        if len(out) >= n:
            break
    return [(b, []) for b in out[:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--max-per-band", type=int, default=2000)
    ap.add_argument("--slider-positions", type=int, default=300)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device)
    shards = list_shards(args.data / "test")
    if not shards:
        raise SystemExit("no test shards")

    n, t1, t5 = accuracy_by_band(model, shards, device, max_per_band=args.max_per_band)
    print("Move-match accuracy on held-out test games")
    print(f"{'band':>12} {'positions':>10} {'top1':>8} {'top5':>8}")
    for b in range(NUM_BANDS):
        lo = MIN_ELO + b * BAND_WIDTH
        if n[b] == 0:
            print(f"{lo:>5}-{lo + BAND_WIDTH:<5} {0:>10}      -        -")
            continue
        print(f"{lo:>5}-{lo + BAND_WIDTH:<5} {int(n[b]):>10} {t1[b] / n[b]:>8.3f} {t5[b] / n[b]:>8.3f}")
    total = n.sum()
    print(f"{'all':>12} {int(total):>10} {t1.sum() / total:>8.3f} {t5.sum() / total:>8.3f}")

    print("\nSlider check (share of bot moves tagged, rating 1500, temperature 1.0)")
    bot = Bot(model, device, seed=0)
    positions = sample_positions(shards, args.slider_positions)
    settings = {
        "Auto (uniform profile)": (1 / 3, 1 / 3, 1 / 3),
        "Aggressive 100": (1.0, 0.0, 0.0),
        "Defensive 100": (0.0, 1.0, 0.0),
        "Passive 100": (0.0, 0.0, 1.0),
    }
    print(f"{'setting':>24} {'Aggressive':>11} {'Defensive':>10} {'Passive':>8}")
    for name, prof in settings.items():
        s = slider_shares(bot, positions, prof)
        print(f"{name:>24} {s[0]:>11.3f} {s[1]:>10.3f} {s[2]:>8.3f}")


if __name__ == "__main__":
    main()
