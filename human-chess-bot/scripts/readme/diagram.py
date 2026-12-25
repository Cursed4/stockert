"""How it works, in four pictures (a wide version and a phone version).

    python scripts/readme/diagram.py
"""

from __future__ import annotations

from common import ACCENT, ASSETS, DARK, LIGHT, LINE, MUTED, PANEL, arrow, board_svg, shoot
from personalities import STYLES, position


def games() -> str:
    lines = ["1. e4 e5 2. Nf3", "Nc6 3. Bc4 Bc5", "4. c3 Nf6 5. d3", "d6 6. O-O a6"]
    rows = "".join(f'<text x="28" y="{66 + i * 37}" fill="{LIGHT if i < 2 else MUTED}">{t}</text>'
                   for i, t in enumerate(lines))
    sheets = "".join(f'<rect x="{8 + d}" y="{26 - d}" width="224" height="178" rx="10" fill="{PANEL}" '
                     f'stroke="{LINE}" stroke-width="2"/>' for d in (18, 9, 0))
    return f'<g font-family="archivo" font-weight="500" font-size="25">{sheets}{rows}</g>'


def tags() -> str:
    out = []
    for i, (name, san, _) in enumerate(STYLES):
        y = 14 + i * 66
        out.append(f'<rect x="6" y="{y}" width="248" height="54" rx="10" fill="{PANEL}" stroke="{LINE}" '
                   f'stroke-width="2"/><text x="22" y="{y + 36}" fill="{LIGHT}" font-weight="700">{san}</text>'
                   f'<text x="240" y="{y + 35}" fill="{ACCENT}" text-anchor="end" font-weight="600" '
                   f'font-size="22">{name}</text>')
    return f'<g font-family="archivo" font-size="25">{"".join(out)}</g>'


def net() -> str:
    cols = [(24, 3), (94, 5), (164, 5), (234, 3)]
    pos = [[(x, 110 + (i - (n - 1) / 2) * 42) for i in range(n)] for x, n in cols]
    path = [pos[0][0], pos[1][1], pos[2][3], pos[3][1]]
    lines = "".join(f'<path d="M{a[0]} {a[1]}L{b[0]} {b[1]}" stroke="{LINE}" stroke-width="1.6"/>'
                    for u, v in zip(pos, pos[1:]) for a in u for b in v)
    hot = "".join(f'<path d="M{a[0]} {a[1]}L{b[0]} {b[1]}" stroke="{ACCENT}" stroke-width="4"/>'
                  for a, b in zip(path, path[1:]))
    dots = "".join(f'<circle cx="{x}" cy="{y}" r="11" fill="{ACCENT if (x, y) in path else DARK}"/>'
                   for c in pos for x, y in c)
    return lines + hot + dots


def board() -> str:
    b = position()
    m = b.parse_san("O-O")
    svg = board_svg(b, "c5h1", arrow(m.from_square, m.to_square, width=10, start=.3))
    return svg.replace("<svg ", '<svg x="6" y="10" width="248" height="206.67" ', 1)


STEPS = [
    (games, "Lichess games", "Real rated games, from 800 to 2400."),
    (tags, "Style tags", "Every move is labelled by how it plays."),
    (net, "Neural net", "Learns which move a player of that rating and style picks."),
    (board, "Your board", "You play it in your browser. It never calculates ahead."),
]


def main():
    cells = []
    for i, (draw, title, text) in enumerate(STEPS):
        if i:
            cells.append(f'<svg class=go viewBox="0 0 40 40"><path d="M6 20H32M22 9L33 20L22 31" fill="none" '
                         f'stroke="{ACCENT}" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/></svg>')
        cells.append(f'<div class=step><svg class=art viewBox="0 0 260 220">{draw()}</svg>'
                     f'<div><h2>{title}</h2><p>{text}</p></div></div>')
    css = f"""<style>h2{{font:400 1em/1.05 gloock;letter-spacing:-.015em}}
      p{{color:{MUTED};font-weight:500;letter-spacing:-.01em}} .art{{display:block}}</style>"""
    shoot(css + f"""<style>
      .wrap{{display:flex;justify-content:space-between;padding:46px 44px}} .step{{width:250px}}
      .art{{width:250px;height:212px}} .go{{width:38px;height:38px;margin-top:88px}}
      h2{{font-size:36px;margin:26px 0 10px}} p{{font-size:24px;line-height:1.3}}
    </style><div class=wrap>{"".join(cells)}</div>""", ASSETS / "how-it-works.png", 1280, 470, colours=200)
    shoot(css + f"""<style>
      .wrap{{padding:40px 36px}} .step{{display:grid;grid-template-columns:272px 1fr;gap:32px;align-items:center}}
      .art{{width:272px;height:230px}} .go{{width:46px;height:46px;margin:14px 0 14px 113px;transform:rotate(90deg);display:block}}
      h2{{font-size:46px;margin-bottom:12px}} p{{font-size:31px;line-height:1.28}}
    </style><div class=wrap>{"".join(cells)}</div>""", ASSETS / "how-it-works-phone.png", 720, 1222, colours=200)


if __name__ == "__main__":
    main()
