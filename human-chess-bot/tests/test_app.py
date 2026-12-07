import json
import random
import threading
import urllib.request

import chess
import numpy as np
import pytest
import torch

from hcb.app.engine import Bot, Game
from hcb.app.server import build_server
from hcb.model import HumanChessNet


def tiny_bot(seed=0, pool=None):
    torch.manual_seed(seed)
    return Bot(HumanChessNet(channels=16, blocks=2), torch.device("cpu"), profile_pool=pool, seed=seed)


def test_user_move_then_bot_replies_legally():
    g = Game(tiny_bot(), "white", 1500, (0.5, 0.5, 0.5), auto=False, temperature=1.0)
    assert g.user_move("e2e4") is None
    assert len(g.log) == 2
    assert g.log[0]["by"] == "user" and g.log[1]["by"] == "bot"
    assert g.board.turn == chess.WHITE  # back to the user
    assert len(g.board.move_stack) == 2


def test_illegal_move_is_refused_and_state_unchanged():
    g = Game(tiny_bot(), "white", 1500, (0.5, 0.5, 0.5), auto=False, temperature=1.0)
    before = g.board.fen()
    assert g.user_move("e2e5") == "illegal move"
    assert g.board.fen() == before and g.log == []


def test_bad_format_refused():
    g = Game(tiny_bot(), "white", 1500, (0.5, 0.5, 0.5), auto=False, temperature=1.0)
    assert g.user_move("zz") == "bad move format"


def test_black_user_bot_moves_first():
    g = Game(tiny_bot(), "black", 1500, (0.5, 0.5, 0.5), auto=False, temperature=1.0)
    assert len(g.log) == 1 and g.log[0]["by"] == "bot"
    assert g.board.turn == chess.BLACK


def test_takeback_restores_position_before_user_move():
    g = Game(tiny_bot(), "white", 1500, (0.5, 0.5, 0.5), auto=False, temperature=1.0)
    start = g.board.fen()
    g.user_move("d2d4")
    assert g.takeback() is None
    assert g.board.fen() == start
    assert g.log == []
    assert g.takeback() == "nothing to take back"


def test_takeback_after_several_moves():
    g = Game(tiny_bot(), "white", 1500, (0.5, 0.5, 0.5), auto=False, temperature=1.0)
    g.user_move("e2e4")
    after_one = g.board.fen()
    g.user_move("g1f3")
    assert g.takeback() is None
    assert g.board.fen() == after_one
    assert len(g.log) == 2


def test_promotion_defaults_to_queen():
    g = Game(tiny_bot(), "white", 1500, (0.5, 0.5, 0.5), auto=False, temperature=1.0)
    g.board = chess.Board("7k/P7/8/8/8/8/8/K7 w - - 0 1")
    g.log = []
    assert g.user_move("a7a8") is None
    assert g.log[0]["san"].startswith("a8=Q")  # a8=Q+ : the queen gives check on the h8 king


def test_auto_profile_comes_from_the_rating_band_pool():
    pool = {3: np.array([[0.11, 0.22, 0.33]], dtype=np.float32)}  # band 3 = 1100-1199
    bot = tiny_bot(pool=pool)
    g = Game(bot, "white", 1150, (0.9, 0.9, 0.9), auto=True, temperature=1.0)
    assert g.state()["bot_profile"] == pytest.approx([0.11, 0.22, 0.33], abs=1e-6)


def test_sliders_are_used_when_auto_off():
    g = Game(tiny_bot(), "white", 1500, (0.8, 0.1, 0.4), auto=False, temperature=1.0)
    assert g.state()["bot_profile"] == pytest.approx([0.8, 0.1, 0.4])


def test_random_full_game_is_all_legal_and_consistent():
    rng = random.Random(3)
    g = Game(tiny_bot(seed=3), "white", 1500, (0.5, 0.5, 0.5), auto=False, temperature=1.5)
    for _ in range(200):
        if g.board.is_game_over(claim_draw=True):
            break
        if g.board.turn != g.user_color:
            break
        g.user_move(rng.choice(list(g.board.legal_moves)).uci())
    assert len(g.log) == len(g.board.move_stack)
    replay = chess.Board()
    for entry in g.log:
        move = chess.Move.from_uci(entry["uci"])
        assert move in replay.legal_moves
        replay.push(move)
    assert replay.fen() == g.board.fen()


def test_state_has_expected_fields():
    g = Game(tiny_bot(), "white", 1500, (0.5, 0.5, 0.5), auto=True, temperature=1.0)
    s = g.state()
    for key in ("fen", "user_color", "turn", "legal", "moves", "result", "rating", "auto", "temperature", "bot_profile"):
        assert key in s
    assert "e2e4" in s["legal"]


def test_server_refuses_non_local_host():
    with pytest.raises(ValueError):
        build_server(None, None, host="0.0.0.0", port=0)


def test_http_round_trip():
    server = build_server(None, None, port=0, seed=1)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(base + "/") as r:
            html = r.read().decode()
            assert "Human-like Chess Sparring Bot" in html

        def post(path, body):
            req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(req) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())

        code, s = post("/api/new", {"rating": 1500, "color": "white", "auto": False,
                                    "aggressive": 50, "defensive": 50, "passive": 50, "temperature": 1.0})
        assert code == 200 and s["turn"] == "white"
        code, s = post("/api/move", {"uci": "e2e4"})
        assert code == 200 and len(s["moves"]) == 2
        code, s = post("/api/move", {"uci": "e2e5"})
        assert code == 400 and s["error"] == "illegal move"
        code, s = post("/api/new", {"rating": 9999})
        assert code == 400
        code, s = post("/api/takeback", {})
        assert code == 200 and s["moves"] == []
    finally:
        server.shutdown()
        server.server_close()


# ----- Stockert rating in the app -----

from hcb.app.server import AppState  # noqa: E402
from hcb.rating import PlayerRating  # noqa: E402

FOOLS_MATE_FOR_BLACK = "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2"


def new_game(app, color="white", rating=1500, temperature=1.0):
    app.abandon()
    app.game = Game(app.bot, color, rating, (0.5, 0.5, 0.5), auto=False, temperature=temperature)
    return app.game


def test_resign_is_a_rated_loss_and_is_saved(tmp_path):
    path = tmp_path / "player.json"
    app = AppState(tiny_bot(), ratings_path=path)
    g = new_game(app)
    g.user_move("e2e4")
    g.user_move(list(g.board.legal_moves)[0].uci())
    assert g.resign() is None
    app.settle()
    assert g.result_text() == "You resigned" and g.user_score() == 0.0
    assert app.player.games == 1 and app.player.rating < 1500
    assert g.rating_change["after"] == pytest.approx(app.player.rating)
    assert PlayerRating.load(path).rating == pytest.approx(app.player.rating)
    app.settle()  # settling twice must not count the game twice
    assert app.player.games == 1
    assert g.user_move("d2d4") == "game is over" and g.resign() == "game is over"


def test_win_raises_rating():
    app = AppState(tiny_bot())
    g = new_game(app, color="black")
    g.board = chess.Board(FOOLS_MATE_FOR_BLACK)
    g.log = []
    assert g.user_move("d8h4") is None
    app.settle()
    assert g.result_text() == "You win"
    assert app.player.rating > 1500 and app.player.games == 1
    assert app.view()["rating_change"]["score"] == 1.0


def test_takeback_makes_the_game_unrated():
    app = AppState(tiny_bot())
    g = new_game(app)
    g.user_move("e2e4")
    g.takeback()
    assert g.unrated_reason() == "takeback used"
    g.resign()
    app.settle()
    assert app.player.games == 0 and app.player.rating == 1500 and g.rating_change is None


def test_other_variety_setting_is_unrated():
    app = AppState(tiny_bot())
    g = new_game(app, temperature=1.5)
    assert g.state()["rated"] is False
    g.resign()
    app.settle()
    assert app.player.games == 0


def test_leaving_a_rated_game_counts_as_a_loss_only_after_two_moves():
    app = AppState(tiny_bot())
    g = new_game(app)
    g.user_move("e2e4")
    new_game(app)  # one move played: aborted, no rating change
    assert app.player.games == 0
    g = app.game
    g.user_move("e2e4")
    legal = list(g.board.legal_moves)
    g.user_move(legal[0].uci())
    assert app.view()["counts_if_left"] is True
    new_game(app)
    assert app.player.games == 1 and app.player.rating < 1500


def test_view_has_rating_fields_and_chesscom_equivalents():
    app = AppState(tiny_bot())
    v = app.view()
    assert v["game"] is None and v["player"]["rating"] == 1500 and v["calibrated"] is False
    new_game(app, rating=1850)
    v = app.view()
    assert v["bot_strength"] == 1850 and v["bot_chesscom"] == 1813
    assert 0 < v["expected"] < 0.5  # a 1500 player is the underdog against 1850


def test_http_resign_and_seed():
    server = build_server(None, None, port=0, seed=1)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    def post(path, body):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        with urllib.request.urlopen(base + "/api/state") as r:
            s = json.loads(r.read())
            assert s["game"] is None and s["player"]["rating"] == 1500
        code, s = post("/api/rating/seed", {"site": "chesscom", "rating": 1600})
        assert code == 200 and s["player"]["rating"] == 1720 and s["player"]["chesscom"] == 1600
        code, s = post("/api/rating/seed", {"site": "fide", "rating": 1600})
        assert code == 400
        code, s = post("/api/resign", {})
        assert code == 400
        post("/api/new", {"rating": 1500, "color": "white", "temperature": 1.0})
        code, s = post("/api/resign", {})  # no moves played: ends unrated
        assert code == 200 and s["result"] == "You resigned"
        assert s["rating_change"] is None and s["player"]["games"] == 0
        assert s["unrated_reason"] == "ended before your second move"
        post("/api/new", {"rating": 1500, "color": "white", "temperature": 1.0})
        post("/api/move", {"uci": "e2e4"})
        code, s = post("/api/move", {"uci": "a2a3"})
        assert code == 200
        code, s = post("/api/resign", {})
        assert code == 200 and s["rating_change"]["after"] < 1720 and s["player"]["games"] == 1
        code, s = post("/api/takeback", {})
        assert code == 400
    finally:
        server.shutdown()
        server.server_close()
