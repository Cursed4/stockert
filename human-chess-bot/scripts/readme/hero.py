"""The hero banner and the social preview image, from the 3D render.

    python scripts/readme/render_pieces.py      (about 3 minutes on 4 CPU cores)
    python scripts/readme/hero.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from common import ACCENT, ASSETS, BUILD, LIGHT, data_uri, shoot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", type=Path, default=BUILD / "lineup.png")
    src = data_uri(ap.parse_args().render)
    body = f"""<style>
      img{{position:absolute;left:0;bottom:0;width:1280px;height:600px;mix-blend-mode:lighten}}
      h1{{position:absolute;left:68px;top:38px;font:400 158px/1 gloock;letter-spacing:-.022em}}
      p{{position:absolute;left:76px;top:206px;font:500 40px/1.24 archivo;letter-spacing:-.012em;color:{LIGHT}}}
      b{{font-weight:600;color:{ACCENT}}}
    </style><img src="{src}"><h1>Stockert</h1>
    <p>The chess bot built to play like a person.<br><b>Mistakes included.</b></p>"""
    shoot(body, ASSETS / "hero.png", 1280, 600)
    # GitHub's social preview: exactly 1280x640, square corners, under 1 MB.
    lower = "<style>h1{top:58px!important}p{top:226px!important}</style>"
    shoot(body + lower, ASSETS / "social-preview.png", 1280, 640, scale=1, radius=0)


if __name__ == "__main__":
    main()
