"""The two README charts.

    python scripts/readme/charts.py
    python scripts/readme/charts.py --results data/accuracy/lichess_results.csv   (rebuild chart_data.json)

chart-ratings: the conversion table in docs/rating.md, section 3.
chart-upsets:  real Lichess blitz results against the 400-point formula (docs/rating.md, section 4.1).
               Make the results file with: python scripts/accuracy_sample.py lichess --results-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import ACCENT, ASSETS, BG, HERE, LIGHT, LINE, MUTED, shoot  # noqa: E402

DATA = HERE / "chart_data.json"
W, H = 900, 560
X0, X1, Y0, Y1 = 118, 860, 446, 128  # plot area in pixels

# Chess.com blitz, Lichess blitz, 95% low, 95% high (docs/rating.md)
CONVERSION = [(600, 1108, 976, 1221), (1000, 1352, 1250, 1439), (1500, 1658, 1592, 1714),
              (2000, 1963, 1893, 2021), (2400, 2207, 2128, 2277)]
SLOPE, INTERCEPT = .611, 742


def rebuild(path: Path):
    """Average result per rating-gap bucket, settled ratings only."""
    from accuracy_fit import GAP_EDGES, load_results
    d = load_results(path)["blitz"]
    d = d[d[:, 2] == 1.0]
    rows = []
    for lo, hi in zip(GAP_EDGES, GAP_EDGES[1:]):
        m = (d[:, 0] >= lo) & (d[:, 0] < hi)
        rows.append({"gap": [lo, hi], "mean_gap": round(float(d[m, 0].mean()), 1), "games": int(m.sum()),
                     "score": round(float(d[m, 1].mean()), 4)})
    near = (d[:, 0] >= 290) & (d[:, 0] < 310)
    DATA.write_text(json.dumps({"source": "Lichess blitz, October 2026, settled ratings", "games": len(d),
                                "score_at_300": round(float(d[near, 1].mean()), 3), "buckets": rows}, indent=1))
    print(f"saved {DATA}")


def text(x, y, s, size=25, colour=MUTED, anchor="middle", weight=500):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="archivo" font-size="{size}" font-weight="{weight}" '
            f'fill="{colour}" text-anchor="{anchor}">{s}</text>')


def frame(title, xs, ys, sx, sy, xname, yfmt=str):
    out = [f'<text x="40" y="70" font-family="gloock" font-size="46" letter-spacing="-.6" fill="{LIGHT}">{title}</text>']
    for v in ys:
        out.append(f'<path d="M{X0} {sy(v):.1f}H{X1}" stroke="{LINE}" stroke-width="1"/>')
        out.append(text(X0 - 16, sy(v) + 9, yfmt(v), anchor="end"))
    out += [text(sx(v), Y0 + 38, f"{v}") for v in xs]
    out.append(text((X0 + X1) / 2, Y0 + 84, xname, 26, LIGHT))
    return out


def save(parts, name):
    shoot(f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}">{"".join(parts)}</svg>', ASSETS / name, W, H,
          colours=128)


def ratings():
    sx = lambda v: X0 + (v - 500) / 2000 * (X1 - X0)  # noqa: E731
    sy = lambda v: Y0 + (v - 800) / 1700 * (Y1 - Y0)  # noqa: E731
    p = frame("Your Chess.com rating, on Lichess", (600, 1000, 1500, 2000, 2400), (1000, 1500, 2000, 2500), sx, sy,
              "Chess.com blitz")
    p.append(text(X0, Y1 - 18, "Lichess blitz", 26, LIGHT, "start"))
    p.append(f'<path d="M{sx(800)} {sy(800)}L{sx(2500)} {sy(2500)}" stroke="{MUTED}" stroke-width="2" '
             f'stroke-dasharray="7 6"/>')
    p.append(text(sx(2235), sy(2420), "same number", 25, MUTED, "end"))
    for x, y, lo, hi in CONVERSION:
        p.append(f'<path d="M{sx(x)} {sy(lo)}V{sy(hi)}" stroke="{ACCENT}" stroke-width="10" stroke-opacity=".34" '
                 f'stroke-linecap="round"/>')
    p.append(f'<path d="M{sx(600)} {sy(SLOPE * 600 + INTERCEPT)}L{sx(2400)} {sy(SLOPE * 2400 + INTERCEPT)}" '
             f'stroke="{ACCENT}" stroke-width="4" stroke-linecap="round"/>')
    for x, y, lo, hi in CONVERSION:
        p.append(f'<circle cx="{sx(x)}" cy="{sy(y)}" r="8" fill="{ACCENT}" stroke="{BG}" stroke-width="3"/>')
        if x != 2000:  # the two lines cross here, so the label would sit on them
            above = x < 2000
            p.append(text(sx(x), sy(hi) - 18 if above else sy(lo) + 40, f"{y}", 31, LIGHT, weight=700))
    save(p, "chart-ratings.png")


def upsets():
    data = json.loads(DATA.read_text())
    sx = lambda v: X0 + v / 640 * (X1 - X0)  # noqa: E731
    sy = lambda v: Y0 + (v - .5) / .5 * (Y1 - Y0)  # noqa: E731
    p = frame("Upsets beat the formula", (0, 100, 200, 300, 400, 500, 600),
              (.5, .6, .7, .8, .9, 1.0), sx, sy, "Rating gap", lambda v: f"{v * 100:.0f}%")
    p.append(text(X0, Y1 - 18, "Favourite's score", 26, LIGHT, "start"))
    curve = " ".join(f"{sx(g):.1f},{sy(1 / (1 + 10 ** (-g / 400))):.1f}" for g in range(0, 641, 10))
    p.append(f'<polyline points="{curve}" fill="none" stroke="{LIGHT}" stroke-width="3" stroke-dasharray="9 7"/>')
    pts = [(sx(b["mean_gap"]), sy(b["score"])) for b in data["buckets"]]
    p.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{ACCENT}" '
             f'stroke-width="4" stroke-linejoin="round"/>')
    p += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8" fill="{ACCENT}" stroke="{BG}" stroke-width="3"/>' for x, y in pts]
    p.append(text(sx(255), sy(.915), "The formula", 28, LIGHT, "end", 700))
    p.append(text(sx(395), sy(.735), "Real games", 28, ACCENT, "start", 700))
    save(p, "chart-upsets.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=None)
    a = ap.parse_args()
    if a.results:
        rebuild(a.results)
    ratings()
    upsets()
