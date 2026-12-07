"""Collect real games from Lichess and Chess.com to test the rating conversion.

For each site this writes, under --out (default data/accuracy):
  <site>_games.jsonl   games picked for Stockfish analysis, spread evenly over rating bins
  <site>_results.csv   time_class,white,black,white_score,white_diff,black_diff for many more
                       games, used to test the expected-score formula. Ratings are from before
                       the game. A diff is that player's rating change (blank if not known).

Chess.com's API gives each player's rating after the game. The rating before it is taken from the
player's previous game of the same kind that month, and the opponent's change is assumed to be the
opposite of the player's.

No usernames are written. Chess.com is read through its public data API (one request at a time).

Usage (from human-chess-bot):
    python scripts/accuracy_sample.py lichess
    python scripts/accuracy_sample.py chesscom
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import chess
import chess.pgn
import zstandard

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hcb.build import DEFAULT_URL  # noqa: E402
from hcb.pipeline import iter_game_texts, headers_of  # noqa: E402

BIN = 200
MAX_DIFF = 150  # analysed games are between players of similar rating
MIN_PLIES = 20
TIME_CLASSES = ("blitz", "rapid")
USER_AGENT = "chess-rating-research/0.1"


def bin_of(avg: float, lo: int, hi: int) -> int | None:
    if avg < lo or avg >= hi:
        return None
    return int((avg - lo) // BIN)


def moves_of(pgn_text: str) -> list[str] | None:
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None or game.errors:
        return None
    if game.headers.get("SetUp") == "1" or game.headers.get("FEN"):
        return None
    return [m.uci() for m in game.mainline_moves()]


def normal_time_control(text: str) -> str:
    """'300' and '300+0' both become '300+0' (base seconds + increment)."""
    text = str(text or "")
    if not text or "/" in text:
        return text
    return text if "+" in text else text + "+0"


class Collector:
    def __init__(self, out: Path, site: str, lo: int, hi: int, per_bin: int, only_tc: str | None = None):
        out.mkdir(parents=True, exist_ok=True)
        self.site, self.lo, self.hi, self.per_bin = site, lo, hi, per_bin
        self.only_tc = only_tc  # analysed games must have exactly this time control, e.g. "180+0"
        self.nbins = (hi - lo) // BIN
        self.counts = {tc: [0] * self.nbins for tc in TIME_CLASSES}
        self.games = open(out / f"{site}_games.jsonl", "w")
        self.results = open(out / f"{site}_results.csv", "w")
        self.results.write("time_class,white,black,white_score,white_diff,black_diff\n")
        self.n_results = 0

    def wants(self, tc: str, white: int, black: int) -> int | None:
        if abs(white - black) > MAX_DIFF:
            return None
        b = bin_of((white + black) / 2, self.lo, self.hi)
        if b is None or self.counts[tc][b] >= self.per_bin:
            return None
        return b

    def add_result(self, tc, white, black, score, white_diff="", black_diff=""):
        self.results.write(f"{tc},{white},{black},{score},{white_diff},{black_diff}\n")
        self.n_results += 1

    def add_game(self, tc, white, black, score, moves, site_accuracy=None, time_control=""):
        b = self.wants(tc, white, black)
        if b is None or len(moves) < MIN_PLIES:
            return False
        if self.only_tc and normal_time_control(time_control) != self.only_tc:
            return False
        self.counts[tc][b] += 1
        self.games.write(json.dumps({
            "site": self.site, "time_class": tc, "white": white, "black": black,
            "white_score": score, "moves": moves, "site_accuracy": site_accuracy,
            "time_control": normal_time_control(time_control),
        }) + "\n")
        return True

    def full(self, tc="blitz") -> bool:
        return all(c >= self.per_bin for c in self.counts[tc])

    def report(self, log=print):
        for tc in TIME_CLASSES:
            log(f"  {tc:>6}: " + " ".join(f"{self.lo + i * BIN}:{c}" for i, c in enumerate(self.counts[tc])))

    def close(self):
        self.games.close()
        self.results.close()


# ----- Lichess -------------------------------------------------------------------

LICHESS_SCORES = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def lichess_time_class(event: str) -> str | None:
    e = event.lower()
    if not e.startswith("rated"):
        return None
    for tc in TIME_CLASSES:
        if f"rated {tc} " in e:
            return tc
    return None


def _int(text):
    try:
        return int(text)
    except (TypeError, ValueError):
        return ""


def run_lichess(args):
    col = Collector(args.out, "lichess", args.lo, args.hi, args.per_bin, args.time_control)
    raw = urllib.request.urlopen(args.url, timeout=60)
    stream = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8", errors="replace")
    read = 0
    for text in iter_game_texts(stream):
        read += 1
        if read % 100_000 == 0:
            print(f"read {read:,} games, results {col.n_results:,}", flush=True)
            col.report()
        if read > args.max_games:
            break
        if args.results_only and col.n_results >= args.max_results:
            break
        if not args.results_only and col.full("blitz") and (args.time_control or col.full("rapid")):
            break
        h = headers_of(text)
        tc = lichess_time_class(h.get("Event", ""))
        score = LICHESS_SCORES.get(h.get("Result", ""))
        if tc is None or score is None or h.get("Termination") not in ("Normal", "Time forfeit"):
            continue
        if "BOT" in (h.get("WhiteTitle"), h.get("BlackTitle")):
            continue
        try:
            white, black = int(h["WhiteElo"]), int(h["BlackElo"])
        except (KeyError, ValueError):
            continue
        if col.n_results < args.max_results:
            col.add_result(tc, white, black, score, _int(h.get("WhiteRatingDiff")), _int(h.get("BlackRatingDiff")))
        if args.time_control and normal_time_control(h.get("TimeControl", "")) != args.time_control:
            continue
        if not args.results_only and col.wants(tc, white, black) is not None:
            moves = moves_of(text)
            if moves:
                col.add_game(tc, white, black, score, moves, time_control=h.get("TimeControl", ""))
    print(f"done: read {read:,} games, results {col.n_results:,}")
    col.report()
    col.close()


# ----- Chess.com -------------------------------------------------------------------

CC_API = "https://api.chess.com/pub"
CC_WIN, CC_DRAW = {"win"}, {"agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient"}


def cc_get(path: str, pause: float):
    """One API request. Returns the JSON, or None if the page does not exist."""
    for attempt in range(5):
        time.sleep(pause)
        req = urllib.request.Request(f"{CC_API}/{path}", headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):
                return None
            if e.code == 429 or e.code >= 500:
                time.sleep(10 * (attempt + 1))
                continue
            return None
        except (OSError, ValueError):
            time.sleep(5 * (attempt + 1))
    return None


def cc_score(white_result: str, black_result: str) -> float | None:
    if white_result in CC_WIN:
        return 1.0
    if black_result in CC_WIN:
        return 0.0
    if white_result in CC_DRAW and black_result in CC_DRAW:
        return 0.5
    return None


def run_chesscom(args):
    rng = random.Random(args.seed)
    col = Collector(args.out, "chesscom", args.lo, args.hi, args.per_bin, args.time_control)
    seen_players: set[str] = set()
    seen_games: set[str] = set()
    pool: list[tuple[int, str]] = []  # opponents found in blitz games: (blitz rating, name)
    seeds: list[str] = []
    for path, take in [(f"titled/{t}", 25) for t in ("CM", "NM", "FM", "WFM")] + \
                      [(f"country/{c}/players", 30) for c in ("US", "IN", "BR", "DE")]:
        data = cc_get(path, args.pause) or {}
        players = data.get("players", [])
        seeds += rng.sample(players, min(take, len(players)))
    rng.shuffle(seeds)
    print(f"seed players: {len(seeds)}", flush=True)

    requests = 0
    while requests < args.max_requests and not col.full("blitz"):
        # Visit a known player whose rating is closest to the emptiest rating bin.
        need = min(range(col.nbins), key=lambda b: col.counts["blitz"][b])
        centre = col.lo + need * BIN + BIN / 2
        if pool and (not seeds or rng.random() > 0.1):
            pool.sort(key=lambda p: abs(p[0] - centre))
            user = pool.pop(rng.randrange(min(5, len(pool))))[1]
        elif seeds:
            user = seeds.pop()
        else:
            break
        if user in seen_players:
            continue
        seen_players.add(user)
        requests += 1
        data = cc_get(f"player/{user}/games/{args.month}", args.pause)
        games = (data or {}).get("games", [])
        # In time order, the player's rating before a game is their rating after the previous one.
        games.sort(key=lambda g: g.get("end_time", 0))
        last_rating: dict[str, int] = {}
        for g in games:
            tc = g.get("time_class")
            if tc not in TIME_CLASSES or not g.get("rated") or g.get("rules") != "chess":
                continue
            w, b = g.get("white", {}), g.get("black", {})
            me_white = str(w.get("username", "")).lower() == user.lower()
            try:
                mine = int((w if me_white else b)["rating"])
            except (KeyError, ValueError, TypeError):
                continue
            g["_delta"] = mine - last_rating[tc] if tc in last_rating else None
            g["_me_white"] = me_white
            last_rating[tc] = mine
        rng.shuffle(games)
        picked = {tc: 0 for tc in TIME_CLASSES}
        for g in games:
            if "_delta" not in g:
                continue
            tc, me_white, delta = g["time_class"], g["_me_white"], g["_delta"]
            url = g.get("url", "")
            w, b = g.get("white", {}), g.get("black", {})
            try:
                white, black = int(w["rating"]), int(b["rating"])
            except (KeyError, ValueError, TypeError):
                continue
            score = cc_score(w.get("result", ""), b.get("result", ""))
            if score is None or url in seen_games:
                continue
            seen_games.add(url)
            if delta is not None:  # ratings from before the game
                sign = 1 if me_white else -1
                white, black = white - sign * delta, black + sign * delta
                col.add_result(tc, white, black, score, delta if me_white else "", "" if me_white else delta)
            if tc == "blitz":  # remember the opponent as a player to visit later
                opp, opp_rating = (b, black) if me_white else (w, white)
                name = str(opp.get("username", "")).lower()
                if col.lo <= opp_rating < col.hi and name and name not in seen_players and len(pool) < 20000:
                    pool.append((opp_rating, name))
            if picked[tc] < args.per_player and col.wants(tc, white, black) is not None and g.get("pgn"):
                moves = moves_of(g["pgn"])
                acc = g.get("accuracies")
                site_acc = [acc.get("white"), acc.get("black")] if isinstance(acc, dict) else None
                if moves and col.add_game(tc, white, black, score, moves, site_acc, g.get("time_control", "")):
                    picked[tc] += 1
        if requests % 25 == 0:
            print(f"requests {requests}, results {col.n_results:,}", flush=True)
            col.report()
    print(f"done: requests {requests}, results {col.n_results:,}")
    col.report()
    col.close()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="site", required=True)
    for name in ("lichess", "chesscom"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, default=Path("data/accuracy"))
        p.add_argument("--per-bin", type=int, default=100, help="analysed games per rating bin and time class")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--time-control", default=None,
                       help="only analyse games with exactly this time control, e.g. 180+0")
    p = sub.choices["lichess"]
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--lo", type=int, default=600)
    p.add_argument("--hi", type=int, default=2600)
    p.add_argument("--max-games", type=int, default=1_500_000)
    p.add_argument("--max-results", type=int, default=400_000)
    p.add_argument("--results-only", action="store_true", help="only write the results file")
    p = sub.choices["chesscom"]
    p.add_argument("--lo", type=int, default=400)
    p.add_argument("--hi", type=int, default=2600)
    p.add_argument("--month", default="2026/11")
    p.add_argument("--per-player", type=int, default=4, help="analysed games taken from one player's month")
    p.add_argument("--max-requests", type=int, default=1200)
    p.add_argument("--pause", type=float, default=0.4, help="seconds between API requests")
    args = ap.parse_args()
    (run_lichess if args.site == "lichess" else run_chesscom)(args)


if __name__ == "__main__":
    main()
