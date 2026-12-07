"""Bot engine and game state for the local board app (design §5.4, §5.5).

The bot never searches. It samples from the policy with a temperature, keeping only
legal moves. Sliders set the style profile the model is conditioned on; Auto draws a
profile from real players in the same rating band (from the validation shards).
"""

from __future__ import annotations

import random
from collections import deque
from pathlib import Path

import chess
import numpy as np
import torch

from hcb.dataset import list_shards, make_cond
from hcb.encoding import encode_record, records_to_planes
from hcb.model import HumanChessNet
from hcb.moves import index_to_move, label_index
from hcb.pipeline import rating_band
from hcb.tagger import tag_move

HISTORY = 6
MIN_MOVES_TO_COUNT = 2  # a game you leave or resign before this many of your moves is not rated


def load_profile_pool(data_dir: Path | None, max_per_band: int = 20000, seed: int = 0):
    """Per rating band, the style profiles of real players (from the val shards)."""
    if data_dir is None:
        return None
    rng = np.random.default_rng(seed)
    pools: dict[int, list] = {}
    for f in list_shards(Path(data_dir) / "val"):
        with np.load(f) as z:
            band, profile = z["band"], z["profile"]
        for b in np.unique(band):
            rows = profile[band == b]
            pools.setdefault(int(b), []).append(rows)
    out = {}
    for b, chunks in pools.items():
        rows = np.concatenate(chunks)
        if len(rows) > max_per_band:
            rows = rows[rng.choice(len(rows), max_per_band, replace=False)]
        out[b] = rows
    return out


class Bot:
    def __init__(self, model: HumanChessNet, device: torch.device, profile_pool=None, seed=None):
        self.model = model.eval().to(device)
        self.device = device
        self.pool = profile_pool
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

    @classmethod
    def from_checkpoint(cls, path: Path | None, profile_pool=None, device=None, seed=None):
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if path is None:
            model = HumanChessNet(channels=128, blocks=12)  # untrained: for testing the UI only
        else:
            state = torch.load(path, map_location=device, weights_only=False)
            cfg = state["config"]
            model = HumanChessNet(channels=cfg["channels"], blocks=cfg["blocks"])
            model.load_state_dict(state["model"])
        return cls(model, device, profile_pool, seed)

    def auto_profile(self, rating: int):
        band = rating_band(rating, rating)
        if self.pool and band is not None and band in self.pool and len(self.pool[band]):
            row = self.pool[band][self.np_rng.integers(len(self.pool[band]))]
            return tuple(float(x) for x in row)
        return (1 / 3, 1 / 3, 1 / 3)

    @torch.no_grad()
    def choose(self, board: chess.Board, history: list, rating: int, profile, temperature: float):
        """Returns (move, tags) for the side to move on `board`."""
        boards, castle, ep, rep, white = encode_record(board, history)
        planes = records_to_planes(
            boards[None], np.array([castle]), np.array([ep]), np.array([rep]), np.array([white])
        )
        cond = make_cond([rating], [rating], [list(profile)], [-1.0])
        logits, _ = self.model(
            torch.from_numpy(planes).to(self.device), torch.from_numpy(cond).to(self.device)
        )
        logits = logits[0].float().cpu().numpy()

        legal = list(board.legal_moves)
        black = board.turn == chess.BLACK
        idx = np.array([label_index(m, black) for m in legal])
        scores = logits[idx] / max(temperature, 1e-3)
        scores -= scores.max()
        probs = np.exp(scores)
        probs /= probs.sum()
        choice = legal[self.np_rng.choice(len(legal), p=probs)]
        return choice


TAG_NAMES = ("Aggressive", "Defensive", "Passive")


def tag_names(bits: int):
    return [name for i, name in enumerate(TAG_NAMES) if bits & (1 << i)]


class Game:
    def __init__(self, bot: Bot, user_color: str, rating: int, style, auto: bool, temperature: float):
        self.bot = bot
        self.user_color = chess.WHITE if user_color == "white" else chess.BLACK
        self.rating = int(rating)
        self.style = style  # (A, D, P) in 0..1 from sliders
        self.auto = auto
        self.temperature = float(temperature)
        self.board = chess.Board()
        self.log: list[dict] = []  # one entry per ply, aligned with board.move_stack
        # Auto: one profile drawn from real players at this rating, fixed for the game.
        self.auto_profile = bot.auto_profile(self.rating) if auto else None
        self.takebacks = 0
        self.resigned = False
        self.settled = False  # set once the result has been applied to the player's rating
        self.rating_change: dict | None = None
        self._maybe_bot_move()

    # ----- helpers -------------------------------------------------------
    def _profile(self):
        return self.auto_profile if self.auto else self.style

    def _history(self):
        """Up to HISTORY earlier positions, most recent first, rebuilt from the move stack."""
        b = chess.Board()
        boards = [b.copy(stack=False)]
        for m in self.board.move_stack:
            b.push(m)
            boards.append(b.copy(stack=False))
        boards = boards[:-1]  # drop the current position
        boards.reverse()
        return boards[:HISTORY]

    def _play(self, move: chess.Move, by: str, tags_bits: int):
        san = self.board.san(move)
        self.board.push(move)
        self.log.append({"uci": move.uci(), "san": san, "by": by, "tags": tag_names(tags_bits)})

    def _maybe_bot_move(self):
        if self.is_over() or self.board.turn == self.user_color:
            return
        history = self._history()
        move = self.bot.choose(self.board, history, self.rating, self._profile(), self.temperature)
        tags = tag_move(self.board, move).as_bits()
        self._play(move, "bot", tags)

    # ----- public actions -----------------------------------------------
    def user_move(self, uci: str) -> str | None:
        """Returns None if accepted, or an error message."""
        if self.is_over():
            return "game is over"
        if self.board.turn != self.user_color:
            return "not your turn"
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            return "bad move format"
        if move not in self.board.legal_moves:
            # Promotions can come without a piece letter from the UI: default to queen.
            promo = chess.Move(move.from_square, move.to_square, promotion=chess.QUEEN)
            if promo in self.board.legal_moves:
                move = promo
            else:
                return "illegal move"
        tags = tag_move(self.board, move).as_bits()
        self._play(move, "user", tags)
        self._maybe_bot_move()
        return None

    def takeback(self) -> str | None:
        """Undo back to the user's previous move. Returns an error message if impossible."""
        # Undo everything from the user's last move onwards (this also removes the
        # bot's reply to it). Works whether or not the bot moved last.
        last_user = None
        for i, entry in enumerate(self.log):
            if entry["by"] == "user":
                last_user = i
        if last_user is None:
            return "nothing to take back"
        if self.settled or self.resigned:
            return "game is over"
        self.takebacks += 1
        while len(self.board.move_stack) > last_user:
            self.board.pop()
            self.log.pop()
        return None

    def resign(self) -> str | None:
        if self.is_over():
            return "game is over"
        self.resigned = True
        return None

    def is_over(self) -> bool:
        return self.resigned or self.board.is_game_over(claim_draw=True)

    def user_moves(self) -> int:
        return sum(1 for entry in self.log if entry["by"] == "user")

    def user_score(self) -> float | None:
        """1 win, 0.5 draw, 0 loss for the user; None while the game is running."""
        if self.resigned:
            return 0.0
        if not self.board.is_game_over(claim_draw=True):
            return None
        outcome = self.board.outcome(claim_draw=True)
        if outcome is None or outcome.winner is None:
            return 0.5
        return 1.0 if outcome.winner == self.user_color else 0.0

    def unrated_reason(self) -> str | None:
        """Why this game does not count for the player's rating, or None if it counts."""
        if self.takebacks:
            return "takeback used"
        if abs(self.temperature - 1.0) > 1e-9:
            return "variety is not 1.0"
        if self.resigned and self.user_moves() < MIN_MOVES_TO_COUNT:
            return "ended before your second move"
        return None

    def result_text(self):
        score = self.user_score()
        if score is None:
            return None
        if self.resigned:
            return "You resigned"
        return {1.0: "You win", 0.5: "Draw", 0.0: "Bot wins"}[score]

    def state(self):
        mine = self.board.turn == self.user_color and not self.is_over()
        legal = [m.uci() for m in self.board.legal_moves] if mine else []
        return {
            "fen": self.board.fen(),
            "user_color": "white" if self.user_color == chess.WHITE else "black",
            "turn": "white" if self.board.turn == chess.WHITE else "black",
            "legal": legal,
            "moves": self.log,
            "result": self.result_text(),
            "rating": self.rating,
            "auto": self.auto,
            "temperature": self.temperature,
            "bot_profile": list(self._profile()),
            "rated": self.unrated_reason() is None,
            "unrated_reason": self.unrated_reason(),
            "rating_change": self.rating_change,
        }
