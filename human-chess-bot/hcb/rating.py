"""Rating maths for the sparring bot: Glicko-1, Glicko-2, a common scale, and the Stockert rating.

Sources
  * Glicko-1: Mark Glickman, "The Glicko system" (glicko.net/glicko/glicko.pdf). Chess.com's system.
  * Glicko-2: Mark Glickman, "Example of the Glicko-2 system" (glicko.net/glicko/glicko2.pdf). Lichess's system.

Common ground
  Both systems predict a result with the same curve. Glicko-2 works on an internal scale
  (mu = (r - 1500) / 173.7178, phi = RD / 173.7178), and 1 / 173.7178 is exactly q = ln(10) / 400.
  Put back on the display scale, its expected score is the Glicko-1 one. So one rating point means
  the same thing on both sites (400 points = 10:1 odds). What differs between the sites is where
  the numbers sit, because each pool of players floats on its own. That part cannot come from the
  formulas. It is a measured mapping (see RatingMap).

Stockert rating (SR)
  * Scale: the Lichess scale, because the bot is trained on Lichess games labelled with Lichess ratings.
  * A Chess.com rating is moved onto SR with a RatingMap.
  * The human player is rated with Glicko-1, one game per rating period (as FICS does), against the
    bot treated as a fixed-rating opponent. The scale is 650 instead of 400 (STOCKERT_SCALE),
    because that is what real results on both sites follow.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

# ----- Glicko-1 (paper notation) ------------------------------------------------

Q = math.log(10) / 400  # 0.0057565
RD_MAX = 350.0  # RD of an unrated player (Step 1a)
RD_MIN = 30.0  # the paper's suggested floor, so ratings can still move
START_RATING = 1500.0


SCALE = 400.0  # the paper's scale: a gap of SCALE points means 10:1 odds


def g(rd: float, scale: float = SCALE) -> float:
    """Weight of an opponent: lower when their rating is less certain."""
    q = math.log(10) / scale
    return 1.0 / math.sqrt(1.0 + 3.0 * q * q * rd * rd / (math.pi**2))


def expected(r: float, r_j: float, rd_j: float, scale: float = SCALE) -> float:
    """E(s | r, r_j, RD_j): expected score used inside the rating update."""
    return 1.0 / (1.0 + 10 ** (-g(rd_j, scale) * (r - r_j) / scale))


def expected_outcome(r_i: float, rd_i: float, r_j: float, rd_j: float, scale: float = SCALE) -> float:
    """Expected score of player i against player j, allowing for both RDs."""
    return 1.0 / (1.0 + 10 ** (-g(math.sqrt(rd_i**2 + rd_j**2), scale) * (r_i - r_j) / scale))


def inflate_rd(rd_old: float, c: float, t: float = 1.0) -> float:
    """Step 1b: RD grows with time away from play. t is in rating periods."""
    return min(math.sqrt(rd_old**2 + c * c * max(t, 0.0)), RD_MAX)


def solve_c(rd_typical: float, periods: float) -> float:
    """c such that a typical RD grows back to RD_MAX after `periods` idle rating periods."""
    return math.sqrt((RD_MAX**2 - rd_typical**2) / periods)


def glicko1_update(r: float, rd: float, results, scale: float = SCALE) -> tuple[float, float]:
    """Step 2. `results` is a list of (opponent rating, opponent RD, score), score in {1, 0.5, 0}.

    Returns (r', RD'). With no games the rating and RD are returned unchanged.
    `scale` replaces the paper's 400 everywhere (q = ln(10) / scale).
    """
    results = list(results)
    if not results:
        return r, rd
    q = math.log(10) / scale
    inv_d2 = 0.0
    total = 0.0
    for r_j, rd_j, s in results:
        gj = g(rd_j, scale)
        e = expected(r, r_j, rd_j, scale)
        inv_d2 += gj * gj * e * (1.0 - e)
        total += gj * (s - e)
    inv_d2 *= q * q
    denom = 1.0 / (rd * rd) + inv_d2
    return r + (q / denom) * total, math.sqrt(1.0 / denom)


def confidence_interval(r: float, rd: float) -> tuple[float, float]:
    """95% interval for the player's real strength."""
    return r - 1.96 * rd, r + 1.96 * rd


# ----- Glicko-2 ----------------------------------------------------------------

GLICKO2_SCALE = 173.7178  # = 1 / Q
START_VOLATILITY = 0.06


def glicko2_update(r: float, rd: float, sigma: float, results, tau: float = 0.5, eps: float = 1e-6):
    """One Glicko-2 rating period. Returns (r', RD', sigma')."""
    results = list(results)
    mu = (r - 1500.0) / GLICKO2_SCALE
    phi = rd / GLICKO2_SCALE
    if not results:
        return r, math.sqrt(phi * phi + sigma * sigma) * GLICKO2_SCALE, sigma

    def g2(p):
        return 1.0 / math.sqrt(1.0 + 3.0 * p * p / (math.pi**2))

    inv_v = 0.0
    total = 0.0
    for r_j, rd_j, s in results:
        mu_j = (r_j - 1500.0) / GLICKO2_SCALE
        gj = g2(rd_j / GLICKO2_SCALE)
        e = 1.0 / (1.0 + math.exp(-gj * (mu - mu_j)))
        inv_v += gj * gj * e * (1.0 - e)
        total += gj * (s - e)
    v = 1.0 / inv_v
    delta = v * total

    a = math.log(sigma * sigma)

    def f(x):
        ex = math.exp(x)
        return ex * (delta * delta - phi * phi - v - ex) / (2.0 * (phi * phi + v + ex) ** 2) - (x - a) / (tau * tau)

    big_a = a
    if delta * delta > phi * phi + v:
        big_b = math.log(delta * delta - phi * phi - v)
    else:
        k = 1
        while f(a - k * tau) < 0:
            k += 1
        big_b = a - k * tau
    f_a, f_b = f(big_a), f(big_b)
    while abs(big_b - big_a) > eps:
        big_c = big_a + (big_a - big_b) * f_a / (f_b - f_a)
        f_c = f(big_c)
        if f_c * f_b <= 0:
            big_a, f_a = big_b, f_b
        else:
            f_a /= 2.0
        big_b, f_b = big_c, f_c
    sigma_new = math.exp(big_a / 2.0)

    phi_star = math.sqrt(phi * phi + sigma_new * sigma_new)
    phi_new = 1.0 / math.sqrt(1.0 / (phi_star * phi_star) + 1.0 / v)
    mu_new = mu + phi_new * phi_new * total
    return mu_new * GLICKO2_SCALE + 1500.0, phi_new * GLICKO2_SCALE, sigma_new


# ----- Common scale ------------------------------------------------------------


@dataclass(frozen=True)
class RatingMap:
    """Straight-line map from a site's rating to SR: sr = slope * rating + intercept."""

    slope: float
    intercept: float
    provisional: bool = True
    source: str = ""

    def to_sr(self, rating: float) -> float:
        return self.slope * rating + self.intercept

    def from_sr(self, sr: float) -> float:
        return (sr - self.intercept) / self.slope


# SR is the Lichess scale, so Lichess maps to itself.
# The Chess.com line is measured: players on the two sites are matched by how accurately they
# play (Stockfish), on 3+0 blitz games, 5,000 Lichess and 5,500 Chess.com player-games
# (scripts/accuracy_*.py, docs/rating.md). Valid for Chess.com blitz ratings 400-2600.
# The first version was a guess (0.8 * rating + 570) and was replaced by this measurement.
DEFAULT_MAPS = {
    "lichess": RatingMap(1.0, 0.0, provisional=False, source="SR is defined as the Lichess scale"),
    "chesscom": RatingMap(0.611, 742.0, provisional=False,
                          source="Stockfish accuracy matching, 3+0 blitz, 10,500 player-games"),
}


def fit_rating_map(pairs, source: str = "") -> RatingMap:
    """Least-squares line through (site rating, Lichess rating) pairs."""
    pairs = [(float(x), float(y)) for x, y in pairs]
    n = len(pairs)
    if n < 2:
        raise ValueError("need at least two rating pairs")
    mx = sum(x for x, _ in pairs) / n
    my = sum(y for _, y in pairs) / n
    sxx = sum((x - mx) ** 2 for x, _ in pairs)
    if sxx == 0:
        raise ValueError("the site ratings are all the same")
    slope = sum((x - mx) * (y - my) for x, y in pairs) / sxx
    if slope <= 0:
        raise ValueError("fitted slope is not positive; check the pairs")
    return RatingMap(slope, my - slope * mx, provisional=False, source=source or f"fit to {n} pairs")


def load_maps(path: Path | None) -> dict[str, RatingMap]:
    """DEFAULT_MAPS, with any maps from a JSON file (written by fit_rating_map.py) on top."""
    maps = dict(DEFAULT_MAPS)
    if path and Path(path).exists():
        for site, d in json.loads(Path(path).read_text()).items():
            if site == "lichess":
                continue  # SR is the Lichess scale by definition
            maps[site] = RatingMap(float(d["slope"]), float(d["intercept"]),
                                   bool(d.get("provisional", False)), str(d.get("source", "")))
    return maps


def save_maps(path: Path, maps: dict[str, RatingMap]) -> None:
    _atomic_write(Path(path), json.dumps({k: asdict(v) for k, v in maps.items()}, indent=2))


# ----- Bot strength calibration ------------------------------------------------


def gap_from_score(score: float, games: int, scale: float = SCALE) -> float:
    """Rating gap implied by an average score (the Elo curve turned around).

    A perfect or zero score would give an infinite gap, so the score is pulled in by half a game.
    """
    lo = 0.5 / games
    s = min(max(score, lo), 1.0 - lo)
    return -scale * math.log10(1.0 / s - 1.0)


def ladder_from_gaps(settings, gaps):
    """Measured strength of each rating setting from the measured gaps between neighbours.

    Self-play only gives differences, so the ladder is placed so that its average equals the
    average of the settings.
    """
    measured = [0.0]
    for gap in gaps:
        measured.append(measured[-1] + gap)
    shift = sum(settings) / len(settings) - sum(measured) / len(measured)
    return [m + shift for m in measured]


@dataclass(frozen=True)
class Calibration:
    """Measured strength (SR) of the bot at each rating setting, with straight lines in between."""

    settings: tuple
    measured: tuple

    def strength(self, setting: float) -> float:
        xs, ys = self.settings, self.measured
        if setting <= xs[0]:
            return ys[0] + (setting - xs[0])
        if setting >= xs[-1]:
            return ys[-1] + (setting - xs[-1])
        for i in range(1, len(xs)):
            if setting <= xs[i]:
                w = (setting - xs[i - 1]) / (xs[i] - xs[i - 1])
                return ys[i - 1] + w * (ys[i] - ys[i - 1])
        return ys[-1]

    @classmethod
    def load(cls, path: Path | None):
        if not path or not Path(path).exists():
            return None
        d = json.loads(Path(path).read_text())
        return cls(tuple(d["settings"]), tuple(d["measured"]))


# ----- Stockert rating for the human player --------------------------------------

# Measured on about 450,000 real games from both sites: the higher-rated player scores less
# often than the paper's scale of 400 predicts. A scale of 650 fits the real results
# (docs/rating.md). The Stockert rating uses it, so that a rating gap to the bot predicts
# the same score as the same gap between two real players.
STOCKERT_SCALE = 650.0

# The bot's rating is its setting, but how well the setting matches real strength is not exact.
# Until a calibration run says otherwise, the bot is treated like a normal active player.
BOT_RD = 80.0
# Idle time: a typical RD of 50 grows back to 350 after 5 years (the paper's example), with one
# rating period = one day.
C_PER_DAY = solve_c(50.0, 5 * 365.25)
SEED_RD = {"lichess": 150.0, "chesscom": 200.0}  # a rating brought from a site is a rough start
HISTORY_KEEP = 200


@dataclass
class PlayerRating:
    rating: float = START_RATING
    rd: float = RD_MAX
    games: int = 0
    last_played: float | None = None  # unix seconds
    history: list = field(default_factory=list)

    def current_rd(self, now: float | None = None) -> float:
        """RD today, allowing for time since the last rated game."""
        if self.last_played is None:
            return self.rd
        now = time.time() if now is None else now
        return inflate_rd(self.rd, C_PER_DAY, (now - self.last_played) / 86400.0)

    def rate_game(self, bot_rating: float, score: float, now: float | None = None, bot_rd: float = BOT_RD):
        """Apply one finished game. Returns the change as a dict."""
        if score not in (0.0, 0.5, 1.0):
            raise ValueError("score must be 1, 0.5 or 0")
        now = time.time() if now is None else now
        rd_before = self.current_rd(now)
        exp = expected_outcome(self.rating, rd_before, bot_rating, bot_rd, STOCKERT_SCALE)
        new_r, new_rd = glicko1_update(self.rating, rd_before, [(bot_rating, bot_rd, score)], STOCKERT_SCALE)
        change = {
            "time": now, "bot_rating": bot_rating, "score": score, "expected": exp,
            "before": self.rating, "after": new_r, "rd_before": rd_before, "rd_after": max(new_rd, RD_MIN),
        }
        self.rating, self.rd = new_r, max(new_rd, RD_MIN)
        self.games += 1
        self.last_played = now
        self.history = (self.history + [change])[-HISTORY_KEEP:]
        return change

    def seed(self, site: str, rating: float, maps: dict[str, RatingMap]):
        """Start from a rating the player already has on a site."""
        if site not in maps:
            raise ValueError(f"unknown site: {site}")
        self.rating = maps[site].to_sr(rating)
        self.rd = SEED_RD.get(site, 200.0)
        self.last_played = None

    def summary(self, maps: dict[str, RatingMap], now: float | None = None) -> dict:
        rd = self.current_rd(now)
        lo, hi = confidence_interval(self.rating, rd)
        return {
            "rating": round(self.rating), "rd": round(rd), "low": round(lo), "high": round(hi),
            "games": self.games, "provisional": rd > 110,
            "chesscom": math.floor(maps["chesscom"].from_sr(self.rating) + 0.5),
        }

    # ----- storage -----
    @classmethod
    def load(cls, path: Path | None):
        if path and Path(path).exists():
            d = json.loads(Path(path).read_text())
            return cls(float(d["rating"]), float(d["rd"]), int(d["games"]), d.get("last_played"),
                       list(d.get("history", [])))
        return cls()

    def save(self, path: Path | None) -> None:
        if path:
            _atomic_write(Path(path), json.dumps(asdict(self), indent=2))


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
