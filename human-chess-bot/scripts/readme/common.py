"""Shared look for every README image: palette, fonts, restyled boards, and HTML -> PNG."""

from __future__ import annotations

import base64
import os
import re
from pathlib import Path

import chess
import chess.svg

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ASSETS = REPO / ".github" / "assets"
BUILD = REPO / "human-chess-bot" / "data" / "readme_build"  # git-ignored scratch space

BG = "#14100d"        # near-black, warm
PANEL = "#1c1815"
LINE = "#3a3029"
LIGHT = "#f0d9b5"     # light squares, headings
DARK = "#b58863"      # dark squares
MUTED = "#b5a492"     # secondary text (7.7:1 on BG)
PAPER = "#fff8ec"
INK = "#1a1411"
ACCENT = "#e8502e"    # the one accent colour

SQ = chess.svg.SQUARE_SIZE


def font_css() -> str:
    faces = []
    for f in sorted((HERE / "fonts").glob("*.woff2")):
        family, weight = re.match(r"(.+)-latin-(\d+)-normal", f.stem).groups()
        data = base64.b64encode(f.read_bytes()).decode()
        faces.append(f"@font-face{{font-family:'{family}';font-weight:{weight};"
                     f"src:url(data:font/woff2;base64,{data}) format('woff2')}}")
    return "".join(faces)


def square_xy(square: int) -> tuple[float, float]:
    """Centre of a square in board units (White at the bottom, no margin)."""
    return (chess.square_file(square) + .5) * SQ, (7 - chess.square_rank(square) + .5) * SQ


def board_svg(board: chess.Board, crop: str = "a8h1", overlay: str = "", fill=None, light=LIGHT,
              dark=DARK) -> str:
    """python-chess's board, recoloured, cropped to the squares from `crop[:2]` to `crop[2:]`.

    `overlay` is extra SVG in board units (45 per square, a8 at the top left).
    """
    svg = chess.svg.board(board, coordinates=False, fill=fill or {}, colors={
        "square light": light, "square dark": dark})
    # Warm the pure black and white of the piece set a little.
    svg = svg.replace('fill="#fff"', f'fill="{PAPER}"').replace('stroke="#fff"', f'stroke="{LIGHT}"')
    svg = svg.replace('fill="#000"', f'fill="{INK}"').replace('stroke="#000"', f'stroke="{INK}"')
    svg = svg.replace('fill="#ececec"', f'fill="{LIGHT}"').replace('stroke="#ececec"', f'stroke="{LIGHT}"')
    svg = re.sub(r"(fill|stroke):\s*#000(000)?\b", rf"\1:{INK}", svg)
    svg = re.sub(r"(fill|stroke):\s*#(fff(fff)?|ececec)\b", rf"\1:{LIGHT}", svg)
    svg = re.sub(r"<desc>.*?</desc>", "", svg, flags=re.S)
    a, b = chess.parse_square(crop[:2]), chess.parse_square(crop[2:])
    x0, y0 = chess.square_file(a) * SQ, (7 - chess.square_rank(a)) * SQ
    x1, y1 = (chess.square_file(b) + 1) * SQ, (8 - chess.square_rank(b)) * SQ
    svg = re.sub(r'viewBox="[^"]+"', f'viewBox="{x0} {y0} {x1 - x0} {y1 - y0}"', svg, count=1)
    return svg.replace("</svg>", overlay + "</svg>")


def arrow(src: int, dst: int, colour=ACCENT, width=8.5, start=.0, end=.0, opacity=1.0) -> str:
    """Solid arrow between two square centres. `start`/`end` trim it, in squares."""
    (x0, y0), (x1, y1) = square_xy(src), square_xy(dst)
    length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** .5
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    x0, y0, x1, y1 = x0 + ux * start * SQ, y0 + uy * start * SQ, x1 - ux * end * SQ, y1 - uy * end * SQ
    head, half = width * 2.3, width * 1.35
    bx, by = x1 - ux * head, y1 - uy * head
    pts = [(x0 - uy * width / 2, y0 + ux * width / 2), (bx - uy * width / 2, by + ux * width / 2),
           (bx - uy * half, by + ux * half), (x1, y1), (bx + uy * half, by - ux * half),
           (bx + uy * width / 2, by - ux * width / 2), (x0 + uy * width / 2, y0 - ux * width / 2)]
    d = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
    return (f'<polygon points="{d}" fill="{colour}" fill-opacity="{opacity}" stroke="{colour}" '
            f'stroke-width="1.6" stroke-linejoin="round" stroke-opacity="{opacity}"/>')


def shoot(html: str, out: Path, width: int, height: int, scale: float = 2, radius: int = 18,
          colours: int = 0) -> Path:
    """Render an HTML body to PNG with Playwright's Chromium.

    `radius` rounds the corners (transparent outside), so the dark cards sit well on GitHub's light
    and dark pages. `colours` > 0 stores a palette PNG, which is much smaller for flat artwork.
    """
    from playwright.sync_api import sync_playwright

    page_html = (f"<!doctype html><meta charset=utf-8><style>{font_css()}*{{box-sizing:border-box;margin:0}}"
                 f"#card{{width:{width}px;height:{height}px;background:{BG};color:{LIGHT};overflow:hidden;position:relative;"
                 f"border-radius:{radius}px;"
                 f"font-family:archivo;-webkit-font-smoothing:antialiased}}</style><div id=card>{html}</div>")
    out.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM") or None)
        page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=scale)
        page.set_content(page_html)
        page.evaluate("document.fonts.ready")
        page.screenshot(path=str(out), omit_background=True)
        browser.close()
    if colours:
        from PIL import Image
        Image.open(out).quantize(colours, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).save(
            out, optimize=True)
    print(f"saved {out} ({out.stat().st_size / 1024:.0f} KB)")
    return out


def data_uri(path: Path) -> str:
    return f"data:image/{path.suffix[1:]};base64," + base64.b64encode(path.read_bytes()).decode()
