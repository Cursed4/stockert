<p><img src=".github/assets/hero.png" width="100%" alt="Stockert. The chess bot built to play like a person. Mistakes included. Six wooden chess pieces in a row from pawn to king, with one red knight picked out."></p>

Chess engines look for the best move. **Stockert learns the human one**, from real Lichess games. Choose a rating from 800 to 2400, choose a temperament, and play on your own PC.

<!-- GIF of a real game goes here once there is a trained model:
     python scripts/readme/app_shots.py --gif --checkpoint <your latest.pt>
<p><img src=".github/assets/game.gif" width="100%" alt="A real game against Stockert in the browser app"></p>
-->

[**Try it on Windows**](#try-it-on-windows) · [How it works](#how-it-works) · [Where it stands](#where-it-stands)

## Three personalities

Same position, three characters. Turn up the slider you want to face, or leave it on Auto.

<p><picture>
  <source media="(max-width: 600px)" srcset=".github/assets/personalities-phone.png">
  <img src=".github/assets/personalities.png" width="100%" alt="Three boards with the same Italian Game position. Aggressive: bishop takes f7 with check. Defensive: White castles. Passive: the bishop steps back to b3.">
</picture></p>

<sub>Example moves, each labelled by Stockert's own style tagger. They are not from a recorded bot game.</sub>

## Pick your opponent

Set the rating. Set the mood. Press New game.

<p><picture>
  <source media="(max-width: 600px)" srcset=".github/assets/controls-phone.png">
  <img src=".github/assets/controls.png" width="100%" alt="The Stockert app: a chessboard at the start position, next to a bot rating of 1500 and sliders set to Aggressive 85, Defensive 30 and Passive 10.">
</picture></p>

## How it works

<p><picture>
  <source media="(max-width: 600px)" srcset=".github/assets/how-it-works-phone.png">
  <img src=".github/assets/how-it-works.png" width="100%" alt="Four steps. Lichess games, then style tags for every move, then a neural net that learns which move a player of that rating and style picks, then your board.">
</picture></p>

<details>
<summary><b>Inside the neural net</b></summary>

<br>

- **Network:** 12 residual blocks with 128 channels, 7.6 million parameters. Code: [`model.py`](human-chess-bot/hcb/model.py).
- **Input:** the current position, the six before it, both ratings, the style profile and the clock.
- **Output:** a score for each of 1,880 possible moves, and a guess at the result.
- **Choosing a move:** illegal moves are removed, then one is drawn at random, weighted by score. There is no search and no chess engine.
- **Variety slider:** low sticks to the favourite moves, high allows more surprises.

</details>

<details>
<summary><b>What counts as Aggressive, Defensive or Passive</b></summary>

<br>

- **Aggressive:** checks, captures, moves next to your king, pawns pushed towards it, or a piece left hanging.
- **Defensive:** escapes, blocks, recaptures, guarding an attacked piece, or staying close to its own king.
- **Passive:** quiet moves that do none of this.

A move can be both Aggressive and Defensive. The exact rules are in [`tagger.py`](human-chess-bot/hcb/tagger.py).

</details>

## Know your level

<p><img src=".github/assets/chart-ratings.png" width="100%" alt="Line chart from Chess.com blitz to Lichess blitz ratings: 600 becomes 1108, 1000 becomes 1352, 1500 becomes 1658, 2000 becomes 1963 and 2400 becomes 2207."></p>

**Rated 1000 in Chess.com blitz? Start Stockert near 1350.** This matches how accurately people play on each site, so your own Lichess rating may differ, most of all above 2000.

<p><img src=".github/assets/chart-upsets.png" width="100%" alt="Line chart of the higher-rated player's score by rating gap. Real Lichess blitz games fall below the classic formula: near a 300-point gap the formula expects 85 percent and real players score about 76 percent."></p>

**Being 300 points better earns about 76% in real games, not the 85% the classic formula expects.** Stockert rates your games on the real curve.

<sub>First chart: 10,500 player-games scored by Stockfish; the bars show the 95% range. Second chart: 277,327 Lichess blitz games. Method and limits: <a href="human-chess-bot/docs/rating.md">rating.md</a>.</sub>

## Try it on Windows

> [!IMPORTANT]
> **There is no trained model to download yet.** Without one, the bot plays near-random moves. You can explore the app now, but for a real opponent you have to train it yourself.

**1. Install** [Python 3.11](https://www.python.org/downloads/windows/) (tick "Add to PATH") and [Git](https://git-scm.com/download/win).

**2. Set up.** Open PowerShell and paste:

```powershell
git clone https://github.com/Cursed4/stockert.git
cd stockert\human-chess-bot
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install python-chess zstandard numpy
```

**3. Open the board.**

```powershell
python -m hcb.app.server
```

Go to **http://127.0.0.1:8000**. Press Ctrl+C in PowerShell to stop it.

**4. Train your own.** You want an NVIDIA graphics card for this. Start with a small test run:

```powershell
python -m hcb.build --out data/games --max-accepted 5000
python -m hcb.train --data data/games/shards --out runs/first --steps 2000
python -m hcb.app.server --checkpoint runs/first/checkpoints/latest.pt --data data/games/shards
```

This proves that everything works. It is far too little training for good chess.

<details>
<summary><b>The full training run</b></summary>

<br>

```powershell
python -m hcb.build --out data/full
python -m hcb.train --data data/full/shards --out runs/full --steps 65000
python -m hcb.app.server --checkpoint runs/full/checkpoints/latest.pt --data data/full/shards
```

- **Data:** the default target is 500,000 Lichess games, spread evenly over the ratings. Strong players are rare, so expect to stream around 9 million games, a few GB, to fill the top level.
- **Steps:** 65,000 is about one pass over that many games. Both figures are estimates from a 5,000-game test.
- **Stopping:** both commands can be stopped. Run the `build` line again to continue it. Add `--resume` to the `train` line.

</details>

<details>
<summary><b>If something goes wrong</b></summary>

<br>

- **PowerShell blocks the activate script:** run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then try again.
- **Check that your graphics card is found:** `python -c "import torch; print(torch.cuda.is_available())"` should print `True`.
- **Install `python-chess`, not `chess`.** The newer `chess` 2.0 breaks the data step.

</details>

## Where it stands

- **Works today:** the board app, your own rating, the data pipeline, training, and the test scripts.
- **Not proven yet:** how human it feels, how strong each rating setting really is, and how much the sliders change its play.
- **Not included:** trained weights.

**Next:**

- [ ] Publish a trained model
- [ ] Record a real game for this page
- [ ] Check its blunder rate against real players
- [ ] Measure the true strength of each rating setting
- [ ] Goal: predict human moves better than [Maia-2](https://github.com/CSSLab/maia2). No results yet.

Stockert is a sparring partner, not a cheating tool. It never connects to live games on Chess.com or Lichess.

## Credits

- **Games:** the [Lichess open database](https://database.lichess.org/), and Chess.com's public data for the rating study.
- **Chess logic and boards:** [python-chess](https://python-chess.readthedocs.io/). The flat pieces are by [Colin M.L. Burnett](https://en.wikipedia.org/wiki/User:Cburnett), recoloured here.
- **Move list:** follows [Maia-2](https://github.com/CSSLab/maia2). **Rating maths:** Mark Glickman's [Glicko](http://www.glicko.net/glicko.html).
- **This page:** the 3D pieces were modelled for Stockert in [Blender](https://www.blender.org/). Fonts: Gloock and Archivo, both under the SIL Open Font License. [Rebuild the images](human-chess-bot/scripts/readme/README.md).
