# Ratings: the common scale and the Stockert rating

Code: `hcb/rating.py`. Tests: `tests/test_rating.py` (the numbers come from Glickman's own worked examples).

## 1. The two sites

| Site | System | Source |
|---|---|---|
| Chess.com | Glicko-1 | Mark Glickman, "The Glicko system" (glicko.net/glicko/glicko.pdf) |
| Lichess | Glicko-2 | Mark Glickman, "Example of the Glicko-2 system" (glicko.net/glicko/glicko2.pdf) |

Both give a player a rating `r` and a rating deviation `RD` (how unsure the rating is).
Glicko-2 adds a volatility value for players with erratic results.

## 2. Glicko-1 formulas (as implemented)

```
q      = ln(10) / 400 = 0.0057565
g(RD)  = 1 / sqrt(1 + 3 q^2 RD^2 / pi^2)
E      = 1 / (1 + 10^(-g(RD_j) (r - r_j) / 400))          expected score against opponent j
d^2    = 1 / (q^2 * sum_j g(RD_j)^2 E_j (1 - E_j))
r'     = r + q / (1/RD^2 + 1/d^2) * sum_j g(RD_j) (s_j - E_j)   s_j = 1, 0.5 or 0
RD'    = sqrt(1 / (1/RD^2 + 1/d^2))
```

Before a rating period, time away raises RD: `RD = min(sqrt(RD_old^2 + c^2 t), 350)`.
An unrated player starts at 1500 with RD 350. The paper suggests RD should not go below 30.
The 95% range of a player's real strength is `r - 1.96 RD` to `r + 1.96 RD`.

Checked against the paper's example: a 1500 player (RD 200) who beats 1400 (RD 30) and loses to
1550 (RD 100) and 1700 (RD 300) ends at 1464 with RD 151.4. The code gives the same.

## 3. Common ground

**What the formulas give.** Glicko-2 works on an inner scale: `mu = (r - 1500) / 173.7178`.
The number 173.7178 is exactly `1 / q`. Put back on the normal scale, Glicko-2's expected score
is the Glicko-1 formula above. So a rating point is worth the same on both sites: a 400-point
gap means 10:1 odds on either. A test checks this identity.

**What the formulas cannot give.** Where the numbers sit. Each site's pool of players floats on
its own (different starting ratings, different players), so the same person has two different
numbers. That shift has to be measured from people who play on both sites.

**The common scale.** The Stockert scale (SR) is the Lichess scale, because the bot is trained on
Lichess games labelled with Lichess ratings. A Chess.com rating is moved onto it with a line:

```
SR = slope * chesscom + intercept        default: SR = 0.8 * chesscom + 570
```

| Chess.com | Stockert / Lichess |
|---|---|
| 800 | 1210 |
| 1200 | 1530 |
| 1600 | 1850 |
| 2000 | 2170 |
| 2400 | 2490 |

**This default is a rough estimate.** It is a line through two blitz estimates quoted on the
Lichess forum (1600 -> 1850 and 1800 -> 2010). The better sources (the ChessGoals comparison
table, a Lichess blog study) could not be read from the build machine. To replace it, put real
pairs in a CSV file (`chesscom,lichess` per line) and run:

```
python scripts/fit_rating_map.py pairs.csv --source "where the pairs came from"
```

The board app then uses `data/rating_maps.json`.

## 4. The Stockert rating (your rating against the bot)

- **Scale:** SR (Lichess scale). The bot's rating is its rating setting.
- **Method:** Glicko-1, updated after every game (one game = one rating period, as FICS does).
- **Start:** 1500 with RD 350, or bring a Lichess or Chess.com rating (RD 150 or 200).
- **Bot's RD:** 80. The setting is not an exact measure of the bot's strength, so the bot is
  treated like a normal active player. This is an assumption, not a measurement.
- **Idle time:** one period = one day, `c = 8.1`, so an RD of 50 grows back to 350 after five
  idle years (the paper's example assumption).
- **RD floor:** 30.
- **Which games count:** Variety at 1.0 and no takeback. Resigning counts as a loss. Leaving a
  rated game after your second move also counts as a loss. Before that, the game is dropped.
- **Storage:** `data/player_rating.json` (change with `--ratings`). It keeps the last 200 results.

The board shows your rating, its 95% range, the Chess.com equivalent, and your expected score
before each rated game.

## 5. Measuring the bot's real strength

The rating setting tells the model which players to imitate. It does not prove that the 1800
setting beats the 1400 setting as often as the rating curve says. After training, run:

```
python scripts/calibrate_bot.py --checkpoint runs/full/checkpoints/latest.pt --games 200
```

Neighbouring settings play each other. The score gives the real gap (`-400 log10(1/s - 1)`),
and the gaps add up to a ladder of measured strengths, saved to `data/bot_calibration.json`.
The board app then rates your games against the measured strength instead of the setting.

Limit: self-play only measures differences between settings. The ladder is placed so its
average equals the average of the settings. It is not tied to real Lichess players.

## 6. Not done

- The Chess.com map is not fitted to real data yet (section 3).
- The calibration has not been run on a trained model. With the small CPU test model the
  numbers mean nothing.
- One map is used for all time controls. Blitz, rapid and bullet differ on both sites.
