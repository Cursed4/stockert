# README images

These scripts make every image on the front page. Run them from `human-chess-bot`. They write to `.github/assets/`.

```powershell
pip install playwright pillow
python -m playwright install chromium
```

| Command | Makes |
|---|---|
| `python scripts/readme/personalities.py` | `personalities.png`, `personalities-phone.png` |
| `python scripts/readme/app_shots.py` | `controls.png`, `controls-phone.png` |
| `python scripts/readme/diagram.py` | `how-it-works.png`, `how-it-works-phone.png` |
| `python scripts/readme/charts.py` | `chart-ratings.png`, `chart-upsets.png` |
| `python scripts/readme/hero.py` | `hero.png`, `social-preview.png` (needs the 3D render below) |

**The 3D render.** Blender's pip package needs Python 3.13, so use a separate environment:

```powershell
pip install bpy numpy scipy scikit-image
python scripts/readme/render_pieces.py --out data/readme_build/lineup.png
```

**The game GIF.** This needs a trained model. It opens a browser window: play a game, close the window, and
your last moves become `.github/assets/game.gif`. Then uncomment the GIF line near the top of the main README.

```powershell
python scripts/readme/app_shots.py --gif --checkpoint runs/full/checkpoints/latest.pt --data data/full/shards
```

Colours, fonts and board drawing are shared in `common.py`. To use a browser you already have, set the
`CHROMIUM` environment variable to its path.
