"""Screenshots of the real app, driven with Playwright. Nothing in the app is changed.

    python scripts/readme/app_shots.py                      controls image (start position, no bot moves)
    python scripts/readme/app_shots.py --gif --checkpoint runs/full/checkpoints/latest.pt
                                                            opens a browser; play a game; it becomes the GIF

The controls image needs no trained model, because it shows the board before any move. The GIF
refuses to run without a checkpoint: untrained play must never be shown as the real bot.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from playwright.sync_api import sync_playwright  # noqa: E402

from common import ASSETS, LINE, data_uri, shoot  # noqa: E402

RATING, STYLE = 1500, {"agg": 85, "def": 30, "pas": 10}
MAX_GIF_BYTES = 5_000_000


def start_server(checkpoint: Path | None, data: Path | None):
    from hcb.app.server import build_server
    server = build_server(checkpoint, data, port=0)  # ratings stay in memory: your own file is not touched
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def set_controls(page):
    page.fill("#rating", str(RATING))
    page.uncheck("#auto")
    for key, value in STYLE.items():
        page.evaluate("([id, v]) => { const e = document.getElementById(id); e.value = v;"
                      " e.dispatchEvent(new Event('input')) }", [key, value])


def controls():
    server, url = start_server(None, None)
    with sync_playwright() as p, tempfile.TemporaryDirectory() as tmp:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM") or None)
        page = browser.new_page(viewport={"width": 960, "height": 1100}, device_scale_factor=2)
        page.goto(url)
        set_controls(page)
        page.click("#new")
        page.wait_for_function("document.querySelectorAll('.sq').length === 64")
        if page.locator(".ply").count():
            raise SystemExit("the board should be at the start position")
        board, panel = Path(tmp) / "board.png", Path(tmp) / "panel.png"
        page.locator("#board").screenshot(path=str(board))
        # From the settings heading to the last slider.
        top = page.locator("#panel h2").first.bounding_box()
        end = page.locator("#sliders").bounding_box()
        box = page.locator("#panel").bounding_box()
        page.screenshot(path=str(panel), clip={"x": box["x"], "y": top["y"] - 8, "width": box["width"],
                                               "height": end["y"] + end["height"] - top["y"] + 18})
        browser.close()
        board_uri, panel_uri = data_uri(board), data_uri(panel)
    server.shutdown()

    base = f"""<style>
      img{{display:block;border-radius:10px;border:1px solid {LINE}}}
    </style>"""
    shoot(base + f"""<style>
      .b{{position:absolute;left:48px;top:44px;width:600px}} .p{{position:absolute;right:48px;top:44px;width:540px}}
    </style><img class=b src="{board_uri}"><img class=p src="{panel_uri}">""",
          ASSETS / "controls.png", 1280, 688, colours=256)
    shoot(base + f"""<style>.p{{margin:32px;width:656px}}</style><img class=p src="{panel_uri}">""",
          ASSETS / "controls-phone.png", 720, 800, colours=256)


def frames_to_gif(frames: list[bytes], out: Path, seconds: float = 13.0):
    """PNG screenshots -> one looping GIF of 10-15 s, under 5 MB."""
    from PIL import Image
    images = [Image.open(io.BytesIO(f)).convert("RGB") for f in frames]
    step = max(350, min(1100, int(1000 * (seconds - 2) / max(1, len(images) - 1))))
    for width in (960, 860, 760, 660):
        small = [im.resize((width, round(im.height * width / im.width)), Image.LANCZOS) for im in images]
        palette = small[-1].quantize(128)
        pal = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in small]
        out.parent.mkdir(parents=True, exist_ok=True)
        pal[0].save(out, save_all=True, append_images=pal[1:], loop=0, optimize=True,
                    duration=[step] * (len(pal) - 1) + [2000])
        if out.stat().st_size < MAX_GIF_BYTES:
            break
    total = (step * (len(pal) - 1) + 2000) / 1000
    print(f"saved {out}: {len(pal)} frames, {total:.1f} s, {out.stat().st_size / 1e6:.2f} MB")


def capture_positions(page, clip: str, max_frames: int) -> list[bytes]:
    """Screenshot `clip` every time the board changes, until the page is closed."""
    frames, seen = [], None
    try:
        while True:
            now = page.evaluate("[document.querySelector('#moves').textContent, document.querySelector('#status')"
                                ".textContent].join('|')")
            if now != seen and page.locator(".sq").count() == 64:
                seen = now
                frames.append(page.locator(clip).screenshot())
            page.wait_for_timeout(120)
    except Exception as e:  # the window was closed
        print(f"recording stopped ({type(e).__name__}), {len(frames)} positions")
    return frames[-max_frames:]


def gif(checkpoint: Path, data: Path | None, max_frames: int):
    server, url = start_server(checkpoint, data)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False, executable_path=os.environ.get("CHROMIUM") or None)
        page = browser.new_page(viewport={"width": 960, "height": 960}, device_scale_factor=1)
        page.goto(url)
        set_controls(page)
        print("Press New game and play. Close the window when you are done; the last moves become the GIF.")
        frames = capture_positions(page, "main", max_frames)
    server.shutdown()
    if len(frames) < 8:
        raise SystemExit("too few moves for a GIF")
    frames_to_gif(frames, ASSETS / "game.gif")
    print(f"checkpoint used: {checkpoint}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--frames", type=int, default=24)
    a = ap.parse_args()
    if not a.gif:
        controls()
    elif a.checkpoint is None or not a.checkpoint.exists():
        raise SystemExit("--gif needs a trained --checkpoint")
    else:
        gif(a.checkpoint, a.data, a.frames)


if __name__ == "__main__":
    main()
