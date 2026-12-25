"""One position, three styles. Every label is checked against hcb/tagger.py before drawing.

    python scripts/readme/personalities.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import chess

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common import ACCENT, ASSETS, LIGHT, MUTED, PAPER, arrow, board_svg, shoot  # noqa: E402
from hcb.tagger import tag_move  # noqa: E402

LINE = "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d3 d6"  # Giuoco Piano, White to move
STYLES = [
    ("Aggressive", "Bxf7+", "Throws a bishop at your king."),
    ("Defensive", "O-O", "Tucks the king away, guards f2."),
    ("Passive", "Bb3", "Steps back. Waits for you."),
]


def position() -> chess.Board:
    board = chess.Board()
    for san in LINE.split():
        board.push_san(san)
    return board


def card(name: str, san: str, text: str) -> str:
    board = position()
    move = board.parse_san(san)
    tags = tag_move(board, move)
    got = [n for n, on in (("Aggressive", tags.aggressive), ("Defensive", tags.defensive),
                           ("Passive", tags.passive)) if on]
    print(f"{san:>6}: tagger says {got}")
    if got != [name]:
        raise SystemExit(f"{san} is tagged {got}, not only {name}")
    svg = board_svg(board, overlay=arrow(move.from_square, move.to_square, start=.30, end=.05, opacity=.93))
    return (f'<div class=card><h2>{name}</h2><div class=board>{svg}</div>'
            f'<p><b>{san}</b>{text}</p></div>')


CSS = f"""<style>
  .wrap{{display:grid;height:100%}}
  h2{{font:400 1em/1 gloock;letter-spacing:-.015em}}
  .board{{border-radius:8px;overflow:hidden}} .board svg{{display:block;width:100%;height:100%}}
  p{{color:{MUTED};font-weight:500;letter-spacing:-.01em}}
  p b{{display:block;color:{ACCENT};font-weight:700}}
</style>"""


def main():
    cards = "".join(card(*s) for s in STYLES)
    shoot(CSS + f"""<style>
      .wrap{{grid-template-columns:repeat(3,372px);gap:0 34px;padding:44px 48px}}
      h2{{font-size:52px;margin-bottom:24px}} .board{{width:372px;height:372px}}
      p{{font-size:24px;line-height:1.3;margin-top:20px}} p b{{font-size:36px;line-height:1.25}}
    </style><div class=wrap>{cards}</div>""", ASSETS / "personalities.png", 1280, 610, colours=200)
    # Phone version: board on the left, words on the right.
    shoot(CSS + f"""<style>
      .wrap{{padding:36px;gap:32px;align-content:start}}
      .card{{display:grid;grid-template-columns:340px 1fr;grid-template-rows:auto 1fr;column-gap:30px}}
      .board{{width:340px;height:340px;grid-row:1/3}} h2{{font-size:54px;grid-column:2;grid-row:1;margin:26px 0 22px}}
      p{{font-size:31px;line-height:1.28;grid-column:2;grid-row:2}} p b{{font-size:44px;line-height:1.3}}
    </style><div class=wrap>{cards}</div>""", ASSETS / "personalities-phone.png", 720, 1156, colours=200)


if __name__ == "__main__":
    main()
