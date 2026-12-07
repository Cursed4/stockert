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
is the Glicko-1 formula above. So a rating point is worth the same on both sites. A test checks
this identity.

**What the formulas cannot give.** Where the numbers sit. Each site's pool of players floats on
its own, so the same strength has two different numbers. That shift has to be measured.

**The common scale.** The Stockert scale (SR) is the Lichess scale, because the bot is trained on
Lichess games labelled with Lichess ratings. A Chess.com blitz rating is moved onto it with a
measured line:

```
SR = 0.611 * chesscom_blitz + 742        valid for Chess.com blitz 400-2600
```

| Chess.com blitz | Stockert / Lichess blitz | 95% range |
|---|---|---|
| 600 | 1108 | 976-1221 |
| 1000 | 1352 | 1250-1439 |
| 1500 | 1658 | 1592-1714 |
| 2000 | 1963 | 1893-2021 |
| 2400 | 2207 | 2128-2277 |

## 4. How the system was tested against real games

Scripts: `scripts/accuracy_sample.py` (collect games), `scripts/accuracy_analyze.py` (Stockfish),
`scripts/accuracy_fit.py` (the tests below). Lichess games come from the October 2026 monthly
file. Chess.com games come from its public data API, November 2026.

### 4.1 Does the expected-score formula match real results?

For each game, the formula predicts the higher-rated player's score from the rating gap. That is
compared with what really happened. Chess.com's API gives ratings from after the game, so the
rating before it is rebuilt from the player's previous game.

| Games | Formula with 400: average / worst gap bucket | Best scale | With the best scale, on games not used to fit it |
|---|---|---|---|
| Lichess blitz, 277,327 | 97.7% / 88.9% | 645 | 99.8% / 95.7% |
| Lichess rapid, 88,347 | 97.6% / 87.7% | 740 | 99.1% / 90.6% |
| Chess.com blitz, 281,320 | 98.9% / 80.5% | 650 | 99.8% / 95.6% |
| All together, about 450,000 | | 640-655 | 99.8% / 96% |

"Accurate" here means 100% minus the gap between predicted and real score. Only players with
settled ratings are counted (a rating change that is large for the result means a new account).

What this shows:

- The shape of the formula is right, but 400 is too confident. With a 300-point gap the formula
  expects 85% and real players score about 76%.
- A scale of about 650 fits. Both sites give nearly the same number, which supports the claim
  that a rating point is worth the same on both.
- **Change made:** the Stockert rating uses 650 instead of 400 (`STOCKERT_SCALE`). The Glicko-1
  functions still default to the paper's 400.

Limit: games with big rating gaps are rare in normal pairing, so those buckets hold few games
and may over-represent tournaments and unusual pairings.

### 4.2 Conversion by move accuracy

Idea: players of equal strength play equally accurate moves on either site. Stockfish scores
every move (5,000 nodes per position). A move's accuracy uses the formula Lichess publishes
(engine score to win chance, then the win chance given away). For each site, accuracy is fitted
as a straight line against rating. A Chess.com rating converts to the Lichess rating with the
same accuracy.

Sample: 3+0 blitz only, games between players within 150 points, 250 games per 200-point rating
bin. That is 2,500 Lichess games (5,000 player-games) and 2,750 Chess.com games (5,500).

| Rating | Lichess accuracy | Chess.com accuracy |
|---|---|---|
| 400-600 | | 84.2% |
| 600-800 | 83.4% | 85.4% |
| 1000-1200 | 85.0% | 86.0% |
| 1400-1600 | 86.3% | 87.1% |
| 1800-2000 | 87.8% | 88.1% |
| 2200-2400 | 89.9% | 89.1% |
| 2400-2600 | 90.4% | 89.4% |

Result: `lichess = 0.611 * chesscom + 742` (slope 95% range 0.53 to 0.69).

Checks:

- **Hold-out test.** The line fitted on one half of the games was compared with the matched
  ratings from the other half. It is 97.5% accurate on average. By rating: 95% or better from
  Chess.com 700 to 2500, and 93.8% to 94.8% at 500 and 600.
- **Other measure.** Matching by centipawn loss instead of accuracy gives `0.621 * x + 720`.
- **Curve instead of straight line.** Gives `0.605 * x + 764`.
- **Engine effort.** 962 player-games scored at both 15,000 and 5,000 nodes differ by 0.06
  accuracy points on average.
- **Chess.com's own accuracy number.** On 586 player-games that Chess.com had reviewed, its
  accuracy and this one move together (correlation 0.88). Its numbers are lower (73 against 87
  on average) because it uses a different formula.
- **The first formula** (`0.8 * x + 570`, a guess from two forum posts) is 92.9% accurate on
  average against this data and 86.7% at its worst rating. It was replaced.

Why time control had to be fixed: a first run mixed time controls. The Chess.com sample was over
90% 3+0 games and the Lichess sample mixed 3+0, 5+0, 3+2 and 5+3. Accuracy is higher with more
time, so the result was biased. The final run uses 3+0 only on both sites.

### 4.3 What is still uncertain

- **High ratings disagree with what players usually report.** This data says Chess.com 2400
  plays as accurately as Lichess 2200. Published comparisons of the same people's ratings on
  both sites say the Lichess number is higher than the Chess.com number at all levels. I could
  not read those sources from the build machine, so the two were not compared directly. The
  measured line matches playing accuracy, which is what matters for picking a bot level. It may
  not match the rating a person would actually hold on Lichess.
- **Accuracy is an indirect measure of strength.** It also depends on the opponent and the kind
  of position. The method assumes these are the same on both sites at equal strength.
- **Blitz 3+0 only.** Rapid was not fitted: the Chess.com rapid sample was too small.
- **"95% accurate" is about averages.** One person's ratings on the two sites can easily differ
  from the line by 100 points or more.

## 5. The Stockert rating (your rating against the bot)

- **Scale:** SR (Lichess scale). The bot's rating is its rating setting.
- **Method:** Glicko-1, updated after every game (one game = one rating period, as FICS does),
  with a scale of 650 instead of 400 (section 4.1).
- **Start:** 1500 with RD 350, or bring a Lichess rating or a Chess.com blitz rating (RD 150 or 200).
- **Bot's RD:** 80. The setting is not an exact measure of the bot's strength, so the bot is
  treated like a normal active player. This is an assumption, not a measurement.
- **Idle time:** one period = one day, `c = 8.1`, so an RD of 50 grows back to 350 after five
  idle years (the paper's example assumption).
- **RD floor:** 30.
- **Which games count:** Variety at 1.0 and no takeback. Resigning counts as a loss. Leaving a
  rated game after your second move also counts as a loss. Before that, the game is dropped.
- **Storage:** `data/player_rating.json` (change with `--ratings`). It keeps the last 200 results.

The board shows your rating, its 95% range, the Chess.com blitz equivalent, and your expected
score before each rated game.

## 6. Measuring the bot's real strength

The rating setting tells the model which players to imitate. It does not prove that the 1800
setting beats the 1400 setting as often as real 1800 players beat real 1400 players. After
training, run:

```
python scripts/calibrate_bot.py --checkpoint runs/full/checkpoints/latest.pt --games 200
```

Neighbouring settings play each other. The score gives the gap between them, and the gaps add up
to a ladder of measured strengths, saved to `data/bot_calibration.json`. The board app then
rates your games against the measured strength instead of the setting.

Limit: self-play only measures differences between settings, so the ladder is placed so its
average equals the average of the settings. Scores are turned into gaps with the scale of 650
from section 4.1.

## 7. Not done

- The bot calibration has not been run on a trained model.
- No conversion for Chess.com rapid or bullet.
- The high-rating disagreement in section 4.3 is open.
