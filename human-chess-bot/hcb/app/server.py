"""Local board app server. Listens on 127.0.0.1 only (design §5.5).

Run on your PC (PowerShell, from the human-chess-bot folder):
    python -m hcb.app.server --checkpoint E:\\human-chess-bot\\runs\\full\\checkpoints\\latest.pt --data E:\\human-chess-bot\\data\\shards
Then open http://127.0.0.1:8000 in your browser.

Your Stockert rating is kept in a small JSON file (--ratings, default data/player_rating.json).
A game counts for it when Variety is 1.0 and no takeback was used. See docs/rating.md.

Without --checkpoint the bot is untrained (random-looking moves). That is only for testing the UI.
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from hcb.app.engine import MIN_MOVES_TO_COUNT, Bot, Game, load_profile_pool
from hcb.rating import BOT_RD, STOCKERT_SCALE, Calibration, PlayerRating, expected_outcome, load_maps

STATIC = Path(__file__).parent / "static" / "index.html"
MAX_BODY = 64 * 1024


class AppState:
    def __init__(self, bot: Bot, ratings_path: Path | None = None, maps_path: Path | None = None,
                 calibration_path: Path | None = None):
        self.bot = bot
        self.game: Game | None = None
        self.lock = threading.Lock()
        self.ratings_path = ratings_path
        self.player = PlayerRating.load(ratings_path)
        self.maps = load_maps(maps_path)
        self.calibration = Calibration.load(calibration_path)

    def bot_strength(self, setting: int) -> float:
        """The bot's rating on the Stockert scale at a rating setting."""
        return self.calibration.strength(setting) if self.calibration else float(setting)

    def settle(self):
        """Apply a finished rated game to the player's rating, once."""
        g = self.game
        if g is None or g.settled or not g.is_over():
            return
        g.settled = True
        if g.unrated_reason() is None:
            g.rating_change = self.player.rate_game(self.bot_strength(g.rating), g.user_score())
            self.player.save(self.ratings_path)

    def abandon(self):
        """Called before a new game replaces a running one: leaving a rated game is a loss."""
        g = self.game
        if g and not g.is_over() and g.unrated_reason() is None and g.user_moves() >= MIN_MOVES_TO_COUNT:
            g.resign()
            self.settle()

    def rating_info(self):
        cc = self.maps["chesscom"]
        return {
            "player": self.player.summary(self.maps),
            "chesscom_map": {"slope": cc.slope, "intercept": cc.intercept, "provisional": cc.provisional},
            "calibrated": self.calibration is not None,
        }

    def view(self):
        """Game state plus rating details, for the UI."""
        out = self.rating_info()
        if self.game is None:
            out["game"] = None
            return out
        g = self.game
        out.update(g.state())
        strength = self.bot_strength(g.rating)
        out["bot_strength"] = round(strength)
        out["bot_chesscom"] = int(self.maps["chesscom"].from_sr(strength) + 0.5)
        out["expected"] = round(expected_outcome(self.player.rating, self.player.current_rd(), strength, BOT_RD, STOCKERT_SCALE), 3)
        out["counts_if_left"] = (not g.is_over() and g.unrated_reason() is None
                                 and g.user_moves() >= MIN_MOVES_TO_COUNT)
        return out


def make_handler(app: AppState):
    class Handler(BaseHTTPRequestHandler):
        server_version = "HumanChessBot/0.1"

        def log_message(self, fmt, *args):  # keep the console quiet
            pass

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _body(self):
            n = int(self.headers.get("Content-Length", 0) or 0)
            if n > MAX_BODY:
                raise ValueError("request too large")
            raw = self.rfile.read(n) if n else b"{}"
            return json.loads(raw or b"{}")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self._send(200, STATIC.read_bytes(), "text/html; charset=utf-8")
            if self.path == "/api/state":
                with app.lock:
                    return self._json(200, app.view())
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            try:
                data = self._body()
            except (ValueError, json.JSONDecodeError):
                return self._json(400, {"error": "bad request"})

            if self.path == "/api/new":
                try:
                    rating = int(data.get("rating", 1500))
                    if not (800 <= rating <= 2400):
                        raise ValueError("rating must be 800-2400")
                    color = data.get("color", "white")
                    if color not in ("white", "black"):
                        raise ValueError("color must be white or black")
                    auto = bool(data.get("auto", False))

                    def slider(name):
                        return max(0, min(100, int(data.get(name, 0)))) / 100.0

                    style = (slider("aggressive"), slider("defensive"), slider("passive"))
                    temperature = float(data.get("temperature", 1.0))
                    if not (0.3 <= temperature <= 2.0):
                        raise ValueError("temperature must be 0.3-2.0")
                except (ValueError, TypeError) as e:
                    return self._json(400, {"error": str(e)})
                with app.lock:
                    app.abandon()
                    app.game = Game(app.bot, color, rating, style, auto, temperature)
                    return self._json(200, app.view())

            if self.path == "/api/move":
                with app.lock:
                    if app.game is None:
                        return self._json(400, {"error": "start a new game first"})
                    err = app.game.user_move(str(data.get("uci", "")))
                    if err:
                        return self._json(400, {"error": err, **app.view()})
                    app.settle()
                    return self._json(200, app.view())

            if self.path == "/api/takeback":
                with app.lock:
                    if app.game is None:
                        return self._json(400, {"error": "start a new game first"})
                    err = app.game.takeback()
                    if err:
                        return self._json(400, {"error": err, **app.view()})
                    return self._json(200, app.view())

            if self.path == "/api/resign":
                with app.lock:
                    if app.game is None:
                        return self._json(400, {"error": "start a new game first"})
                    err = app.game.resign()
                    if err:
                        return self._json(400, {"error": err, **app.view()})
                    app.settle()
                    return self._json(200, app.view())

            if self.path == "/api/rating/seed":
                try:
                    site = str(data.get("site", ""))
                    value = float(data.get("rating"))
                    if site not in app.maps:
                        raise ValueError("site must be lichess or chesscom")
                    if not (100 <= value <= 3500):
                        raise ValueError("rating must be 100-3500")
                except (ValueError, TypeError) as e:
                    return self._json(400, {"error": str(e)})
                with app.lock:
                    app.player.seed(site, value, app.maps)
                    app.player.save(app.ratings_path)
                    return self._json(200, app.view())

            self._send(404, b"not found", "text/plain")

    return Handler


def build_server(checkpoint: Path | None, data: Path | None, host="127.0.0.1", port=8000, seed=None,
                 ratings: Path | None = None, maps: Path | None = None, calibration: Path | None = None):
    """`ratings` is the file the player's rating is saved to. None keeps it in memory only."""
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("the board app only binds to localhost")
    pool = load_profile_pool(data) if data else None
    bot = Bot.from_checkpoint(checkpoint, profile_pool=pool, seed=seed)
    app = AppState(bot, ratings, maps, calibration)
    return ThreadingHTTPServer((host, port), make_handler(app))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--data", type=Path, default=None, help="shards folder, used for Auto-mode profiles")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--ratings", type=Path, default=Path("data/player_rating.json"),
                    help="file that keeps your Stockert rating")
    ap.add_argument("--maps", type=Path, default=Path("data/rating_maps.json"),
                    help="site-to-Stockert rating maps from scripts/fit_rating_map.py (optional)")
    ap.add_argument("--calibration", type=Path, default=Path("data/bot_calibration.json"),
                    help="measured bot strength from scripts/calibrate_bot.py (optional)")
    args = ap.parse_args()
    server = build_server(args.checkpoint, args.data, port=args.port, ratings=args.ratings,
                          maps=args.maps, calibration=args.calibration)
    print(f"Board app running at http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    if args.checkpoint is None:
        print("WARNING: no checkpoint given, the bot is untrained.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
