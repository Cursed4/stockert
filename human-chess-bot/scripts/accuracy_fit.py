"""Test the rating system against real games and fit the Chess.com -> Lichess conversion.

Part 1, expected score. For games on each site, compare how often the higher-rated player
really scores with what the rating formula predicts (E = 1 / (1 + 10^(-gap/400))).

Part 2, conversion by move accuracy. Players of equal strength should play equally accurate
moves, whichever site they are on. For each site, Stockfish accuracy is fitted as a smooth curve
of rating. A Chess.com rating converts to the Lichess rating with the same accuracy. This is done
within one time class (blitz with blitz, rapid with rapid), because more time means better moves.

Part 3, how accurate the conversion is. The games are split in two halves. The line is fitted on
one half and compared with the accuracy-matched ratings of the other half.

Usage (from human-chess-bot), after accuracy_sample.py and accuracy_analyze.py:
    python scripts/accuracy_fit.py --save
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hcb.rating import DEFAULT_MAPS, RatingMap, load_maps, save_maps  # noqa: E402

GAP_EDGES = [1, 50, 100, 150, 200, 250, 300, 350, 400, 500, 700]
GRID_STEP = 100


# ----- Part 1: expected score ------------------------------------------------------

K_MAX = 45.0  # a rating change bigger than about K_MAX * (score - expected) means a new, unsettled rating


def settled(diff: str, score: float, expected: float) -> bool:
    """True if this player's rating change is small enough for an established rating.

    A rating change is roughly K * (score - expected), and K grows with the player's RD.
    Dividing the change by (score - expected) gives K whatever the result was.
    """
    if diff in ("", None):
        return True  # change not known: do not exclude
    return (abs(int(diff)) - 0.5) / max(abs(score - expected), 0.02) <= K_MAX


def load_results(path: Path):
    """Per time class: rows of (rating gap, score of the higher-rated player, both ratings settled)."""
    out = defaultdict(list)
    with open(path) as f:
        for row in csv.DictReader(f):
            w, b, s = int(row["white"]), int(row["black"]), float(row["white_score"])
            if w == b:
                continue
            e_white = 1.0 / (1.0 + 10 ** (-(w - b) / 400.0))
            ok = settled(row.get("white_diff"), s, e_white) and settled(row.get("black_diff"), 1 - s, 1 - e_white)
            gap, score = (w - b, s) if w > b else (b - w, 1.0 - s)
            out[row["time_class"]].append((gap, score, 1.0 if ok else 0.0))
    return {k: np.array(v) for k, v in out.items()}


def fit_scale(gaps, scores) -> float:
    """The number of points that best plays the role of 400 in the formula (least log-loss)."""
    best, best_loss = 400.0, float("inf")
    for scale in np.arange(250.0, 801.0, 5.0):
        e = 1.0 / (1.0 + 10 ** (-gaps / scale))
        loss = -np.mean(scores * np.log(e) + (1 - scores) * np.log(1 - e))
        if loss < best_loss:
            best, best_loss = scale, loss
    return best


def bucket_misses(gaps, scores, scale: float):
    """Per rating-gap bucket: (lo, hi, games, predicted score, actual score)."""
    rows = []
    for lo, hi in zip(GAP_EDGES, GAP_EDGES[1:]):
        m = (gaps >= lo) & (gaps < hi)
        n = int(m.sum())
        if n >= 200:
            pred = float(np.mean(1.0 / (1.0 + 10 ** (-gaps[m] / scale))))
            rows.append((lo, hi, n, pred, float(scores[m].mean())))
    return rows


def accuracy_of(rows) -> tuple[float, float]:
    """(average, worst bucket) closeness of predicted to actual score, in %."""
    total = sum(r[2] for r in rows)
    avg = sum(abs(r[4] - r[3]) * r[2] for r in rows) / max(total, 1)
    worst = max((abs(r[4] - r[3]) for r in rows), default=0.0)
    return 100 * (1 - avg), 100 * (1 - worst)


def expected_score_check(name: str, data) -> dict:
    gaps, scores = data[:, 0], data[:, 1]
    print(f"\n{name}: {len(gaps):,} games")
    print(f"{'rating gap':>11} {'games':>8} {'predicted':>10} {'actual':>8} {'miss':>7}")
    rows = bucket_misses(gaps, scores, 400.0)
    for lo, hi, n, pred, actual in rows:
        print(f"{lo:>5}-{hi:<5} {n:>8,} {100 * pred:>9.1f}% {100 * actual:>7.1f}% {100 * (actual - pred):>+6.1f}")
    avg, worst = accuracy_of(rows)
    print(f"formula with 400: {avg:.1f}% accurate on average, {worst:.1f}% in the worst bucket")
    # Fit the scale on every second game, test it on the others.
    scale = fit_scale(gaps[0::2], scores[0::2])
    t_avg, t_worst = accuracy_of(bucket_misses(gaps[1::2], scores[1::2], scale))
    print(f"scale fitted on half the games: {scale:.0f}.  On the other half: "
          f"{t_avg:.1f}% on average, {t_worst:.1f}% in the worst bucket")
    return {"games": len(gaps), "accuracy_400": [avg, worst], "fitted_scale": scale,
            "accuracy_fitted": [t_avg, t_worst],
            "buckets": [{"gap": [r[0], r[1]], "games": r[2], "predicted": r[3], "actual": r[4]} for r in rows]}


# ----- Part 2: conversion by accuracy ----------------------------------------------

def load_scored(path: Path, time_class: str):
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r["time_class"] == time_class and r["moves"] >= 10:
                rows.append((r["game"], r["rating"], r["accuracy"], r["acpl"],
                             r["site_accuracy"] if r["site_accuracy"] is not None else np.nan))
    return np.array(rows, dtype=float)


def metric_values(rows, metric: str):
    if metric == "accuracy":
        return rows[:, 2]
    return -np.log(rows[:, 3] + 5.0)  # centipawn loss, turned so that higher is better


DEGREE = 1  # 1 = straight line of accuracy against rating, 2 = curve


def fit_curve(rows, metric: str):
    """Metric as a function of rating (rating in thousands)."""
    return np.polyfit(rows[:, 1] / 1000.0, metric_values(rows, metric), DEGREE)


def invert(coef, target: float, lo: float, hi: float) -> float | None:
    """Rating between lo and hi where the curve equals target (the curve must rise there)."""
    f = lambda r: np.polyval(coef, r / 1000.0) - target  # noqa: E731
    a, b = lo, hi
    if f(a) > 0 or f(b) < 0:
        return None
    for _ in range(50):
        mid = (a + b) / 2
        if f(mid) < 0:
            a = mid
        else:
            b = mid
    return (a + b) / 2


def matched_points(cc_rows, li_rows, metric: str, margin: float = 100.0):
    """(Chess.com rating, Lichess rating with the same metric value) on a grid of Chess.com ratings."""
    cc_curve, li_curve = fit_curve(cc_rows, metric), fit_curve(li_rows, metric)
    cc_lo, cc_hi = np.percentile(cc_rows[:, 1], [2, 98])
    li_lo, li_hi = li_rows[:, 1].min() - margin, li_rows[:, 1].max() + margin
    pts = []
    for x in np.arange(math.ceil(cc_lo / GRID_STEP) * GRID_STEP, cc_hi + 1, GRID_STEP):
        y = invert(li_curve, float(np.polyval(cc_curve, x / 1000.0)), li_lo, li_hi)
        if y is not None:
            pts.append((float(x), y))
    return pts


def line_through(pts):
    xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    slope, intercept = np.polyfit(xs, ys, 1)
    return float(slope), float(intercept)


def resample_games(rows, rng):
    """Bootstrap whole games, so both players of a game stay together."""
    ids = np.unique(rows[:, 0])
    pick = rng.choice(ids, len(ids), replace=True)
    index = defaultdict(list)
    for i, g in enumerate(rows[:, 0]):
        index[g].append(i)
    return rows[np.concatenate([index[g] for g in pick])]


def half(rows, which: int):
    return rows[(rows[:, 0].astype(int) % 2) == which]


def percent_accuracy(line, pts) -> tuple[float, float]:
    """Average and worst closeness (in %) of a line to matched points."""
    errs = [abs(line[0] * x + line[1] - y) / y for x, y in pts]
    return 100 * (1 - float(np.mean(errs))), 100 * (1 - float(np.max(errs)))


def bin_table(name, rows):
    print(f"\n{name}: accuracy by rating ({len(rows)} player-games)")
    print(f"{'rating':>11} {'players':>8} {'accuracy':>9} {'+/-':>5} {'avg cp loss':>12}")
    for lo in range(400, 2800, 200):
        m = (rows[:, 1] >= lo) & (rows[:, 1] < lo + 200)
        n = int(m.sum())
        if n < 20:
            continue
        acc = rows[m, 2]
        print(f"{lo:>5}-{lo + 200:<5} {n:>8} {acc.mean():>8.1f}% {1.96 * acc.std() / math.sqrt(n):>5.1f} {rows[m, 3].mean():>12.0f}")


def conversion(time_class: str, cc_path: Path, li_path: Path, boots: int, seed: int) -> dict | None:
    cc, li = load_scored(cc_path, time_class), load_scored(li_path, time_class)
    if len(cc) < 200 or len(li) < 200:
        print(f"\n[{time_class}] not enough scored games (chess.com {len(cc)}, lichess {len(li)})")
        return None
    print(f"\n================ {time_class.upper()} ================")
    bin_table(f"Lichess {time_class}", li)
    bin_table(f"Chess.com {time_class}", cc)

    has = ~np.isnan(cc[:, 4])
    if has.sum() >= 30:
        r = float(np.corrcoef(cc[has, 2], cc[has, 4])[0, 1])
        print(f"\nChess.com's own accuracy vs this Stockfish accuracy on the same {int(has.sum())} player-games:"
              f" correlation {r:.2f} (theirs averages {cc[has, 4].mean():.1f}, ours {cc[has, 2].mean():.1f})")

    result = {"time_class": time_class, "chesscom_player_games": len(cc), "lichess_player_games": len(li)}
    for metric in ("accuracy", "cp_loss"):
        pts = matched_points(cc, li, metric)
        if len(pts) < 4:
            print(f"\n[{metric}] too few matched points")
            continue
        slope, intercept = line_through(pts)
        print(f"\nMatched by {metric}:  lichess = {slope:.3f} * chesscom + {intercept:.0f}")
        result[metric] = {"slope": slope, "intercept": intercept, "points": pts}

    if "accuracy" not in result:
        return result
    pts = result["accuracy"]["points"]
    line = (result["accuracy"]["slope"], result["accuracy"]["intercept"])

    rng = np.random.default_rng(seed)
    boot_lines, boot_preds = [], []
    for _ in range(boots):
        bp = matched_points(resample_games(cc, rng), resample_games(li, rng), "accuracy")
        if len(bp) >= 4:
            s, i = line_through(bp)
            boot_lines.append((s, i))
            boot_preds.append([s * x + i for x, _ in pts])
    lo, hi = np.percentile(np.array(boot_preds), [2.5, 97.5], axis=0)
    s_lo, s_hi = np.percentile([b[0] for b in boot_lines], [2.5, 97.5])
    result["accuracy"]["slope_95"] = [float(s_lo), float(s_hi)]

    old = DEFAULT_MAPS["chesscom"]
    print(f"\n{'chess.com':>10} {'matched lichess':>16} {'new line':>9} {'95% range':>13} {'old formula':>12}")
    table = []
    for (x, y), a, b in zip(pts, lo, hi):
        new = line[0] * x + line[1]
        print(f"{x:>10.0f} {y:>16.0f} {new:>9.0f} {a:>6.0f}-{b:<6.0f} {old.to_sr(x):>12.0f}")
        table.append({"chesscom": x, "matched": y, "line": new, "low": float(a), "high": float(b)})
    result["accuracy"]["table"] = table
    print(f"slope 95% range: {s_lo:.3f} to {s_hi:.3f}")

    # Part 3: fit on one half of the games, test on the other half, both ways round.
    scores = []
    for fit_half in (0, 1):
        fit_pts = matched_points(half(cc, fit_half), half(li, fit_half), "accuracy")
        test_pts = matched_points(half(cc, 1 - fit_half), half(li, 1 - fit_half), "accuracy")
        if len(fit_pts) >= 4 and len(test_pts) >= 4:
            scores.append(percent_accuracy(line_through(fit_pts), test_pts))
    if scores:
        avg = float(np.mean([s[0] for s in scores]))
        worst = float(np.min([s[1] for s in scores]))
        print(f"\nHold-out test of the new line: {avg:.1f}% accurate on average, {worst:.1f}% at the worst rating")
        result["holdout"] = {"average": avg, "worst": worst}
    old_avg, old_worst = percent_accuracy((old.slope, old.intercept), pts)
    print(f"Old formula against all matched points: {old_avg:.1f}% on average, {old_worst:.1f}% at the worst rating")
    result["old_formula"] = {"average": old_avg, "worst": old_worst}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("data/accuracy"))
    ap.add_argument("--boots", type=int, default=300)
    ap.add_argument("--degree", type=int, default=1, choices=(1, 2),
                    help="1: accuracy rises in a straight line with rating; 2: allow a curve")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", action="store_true", help="write the fitted maps to data/rating_maps.json")
    ap.add_argument("--maps", type=Path, default=Path("data/rating_maps.json"))
    args = ap.parse_args()

    global DEGREE
    DEGREE = args.degree
    report = {"expected_score": {}, "conversion": {}}
    print("PART 1: does the expected-score formula match real results?")
    settled_sets = []
    for site in ("lichess", "chesscom"):
        path = args.dir / f"{site}_results.csv"
        if not path.exists():
            continue
        for tc, data in sorted(load_results(path).items()):
            if len(data) >= 2000:
                report["expected_score"][f"{site}_{tc}_all"] = expected_score_check(f"{site} {tc}, all games", data)
            est = data[data[:, 2] == 1.0]
            settled_sets.append(data)
            if len(est) >= 2000 and len(est) < len(data):
                report["expected_score"][f"{site}_{tc}_settled"] = expected_score_check(
                    f"{site} {tc}, settled ratings only", est)

    pooled = [d[d[:, 2] == 1.0] for d in settled_sets]
    if pooled:
        allrows = np.concatenate(pooled)
        scale = fit_scale(allrows[:, 0], allrows[:, 1])
        avg, worst = accuracy_of(bucket_misses(allrows[:, 0], allrows[:, 1], scale))
        print(f"\nAll sites and time classes together (settled ratings, {len(allrows):,} games): "
              f"best scale {scale:.0f}, {avg:.1f}% on average, {worst:.1f}% in the worst bucket")
        report["expected_score"]["pooled_scale"] = scale

    print("\nPART 2 and 3: conversion by move accuracy")
    maps = load_maps(args.maps)
    for tc in ("blitz", "rapid"):
        cc, li = args.dir / "chesscom_games_scored.jsonl", args.dir / "lichess_games_scored.jsonl"
        if not (cc.exists() and li.exists()):
            print("scored games not found; run accuracy_analyze.py first")
            break
        res = conversion(tc, cc, li, args.boots, args.seed)
        if res:
            report["conversion"][tc] = res
            if "accuracy" in res:
                key = "chesscom" if tc == "blitz" else f"chesscom_{tc}"
                n = res["chesscom_player_games"] + res["lichess_player_games"]
                maps[key] = RatingMap(round(res["accuracy"]["slope"], 4), round(res["accuracy"]["intercept"], 1),
                                      provisional=False,
                                      source=f"Stockfish accuracy matching, {tc}, {n} player-games")
    (args.dir / "report.json").write_text(json.dumps(report, indent=2))
    print(f"\nsaved {args.dir / 'report.json'}")
    if args.save:
        save_maps(args.maps, maps)
        print(f"saved {args.maps}")


if __name__ == "__main__":
    main()
