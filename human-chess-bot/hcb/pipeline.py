"""Stream a Lichess .pgn.zst month, filter, balance rating bands, write shards.

Nothing is unpacked to disk. The run stops once every rating band is full (or the
source ends, or --max-games is reached). Progress is saved every CHECKPOINT_EVERY games
together with the shards, so a rerun resumes instead of starting again.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import zstandard

from hcb.encoding import encode_record
from hcb.moves import label_index
from hcb.tagger import tag_move

MIN_ELO, MAX_ELO = 800, 2400
BAND_WIDTH = 100
NUM_BANDS = (MAX_ELO - MIN_ELO) // BAND_WIDTH  # 16 bands of 100 points (800..2400)
MIN_PLIES = 10            # "no games ending within 5 moves"
HISTORY = 6
SHARD_POSITIONS = 50_000
CHECKPOINT_EVERY = 5_000  # games

ALLOWED_TERMINATIONS = {"Normal", "Time forfeit"}
CLK_RE = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")


HEADER_RE = re.compile(r'^\[(\w+) "(.*)"\]\s*$')


def skip_source(stream, skip: int):
    """Yields the lines of a PGN stream, starting at game number skip+1.

    Games before that are only counted, not parsed, so resuming a long run is quick.
    """
    if skip <= 0:
        yield from stream
        return
    seen = 0
    while True:
        batch = stream.readlines(1 << 22)
        if not batch:
            return
        for i, line in enumerate(batch):
            if line.startswith("[Event "):
                if seen == skip:
                    yield from batch[i:]
                    yield from stream
                    return
                seen += 1


def iter_game_texts(lines):
    """Split a PGN text stream into raw game texts without parsing the moves."""
    buf = []
    for line in lines:
        if line.startswith("[Event ") and buf:
            yield "".join(buf)
            buf = []
        buf.append(line)
    if buf and any(x.strip() for x in buf):
        yield "".join(buf)


def headers_of(text: str) -> dict:
    """Read only the header lines of a raw game text."""
    headers = {}
    for line in text.split("\n"):
        if not line.startswith("["):
            if headers:
                break
            continue
        m = HEADER_RE.match(line)
        if m:
            headers[m.group(1)] = m.group(2)
    return headers


class CountingReader(io.RawIOBase):
    """Wraps a binary stream and counts the bytes actually read."""

    def __init__(self, raw):
        self.raw = raw
        self.count = 0

    def readable(self):
        return True

    def readinto(self, b):
        data = self.raw.read(len(b))
        if not data:
            return 0
        n = len(data)
        b[:n] = data
        self.count += n
        return n


def split_for(game_key: str) -> str:
    h = int(hashlib.md5(game_key.encode()).hexdigest(), 16) % 100
    if h < 96:
        return "train"
    if h < 98:
        return "val"
    return "test"


def rating_band(elo_a: int, elo_b: int) -> int | None:
    avg = (elo_a + elo_b) / 2
    if avg < MIN_ELO or avg >= MAX_ELO:
        return None
    return int((avg - MIN_ELO) // BAND_WIDTH)


def parse_base_seconds(time_control: str) -> float:
    try:
        return float(time_control.split("+")[0])
    except (ValueError, AttributeError):
        return -1.0


def accept_headers(headers) -> tuple[bool, str]:
    """Returns (ok, reason). Reason is used for the rejection counts."""
    if headers.get("Variant", "Standard") != "Standard":
        return False, "variant"
    event = headers.get("Event", "").lower()
    if "rated" not in event:
        return False, "unrated"
    if not any(s in event for s in ("blitz", "rapid", "classical")):
        return False, "speed"
    if headers.get("WhiteTitle") == "BOT" or headers.get("BlackTitle") == "BOT":
        return False, "bot"
    if headers.get("Termination", "") not in ALLOWED_TERMINATIONS:
        return False, "termination"
    try:
        w, b = int(headers["WhiteElo"]), int(headers["BlackElo"])
    except (KeyError, ValueError):
        return False, "no_rating"
    if not (MIN_ELO <= w <= MAX_ELO and MIN_ELO <= b <= MAX_ELO):
        return False, "rating_range"
    return True, "ok"


@dataclass
class Buffers:
    cols: dict = field(default_factory=lambda: {k: [] for k in (
        "boards", "castle", "ep", "rep", "white", "move", "result", "own_elo",
        "opp_elo", "clock", "profile", "tags", "band", "game_key")})

    def __len__(self):
        return len(self.cols["move"])

    def add(self, **kw):
        for k, v in kw.items():
            self.cols[k].append(v)

    def to_arrays(self):
        out = {}
        for k, v in self.cols.items():
            if k == "boards":
                out[k] = np.stack(v).astype(np.uint64)
            elif k == "profile":
                out[k] = np.asarray(v, dtype=np.float32)
            elif k == "clock":
                out[k] = np.asarray(v, dtype=np.float32)
            elif k in ("ep",):
                out[k] = np.asarray(v, dtype=np.int8)
            elif k in ("castle", "rep", "white", "tags", "band"):
                out[k] = np.asarray(v, dtype=np.uint8)
            elif k in ("move", "own_elo", "opp_elo"):
                out[k] = np.asarray(v, dtype=np.int16)
            elif k == "result":
                out[k] = np.asarray(v, dtype=np.int8)
            elif k == "game_key":
                out[k] = np.asarray(v, dtype=np.int64)
        return out


def process_game(game: chess.pgn.Game, buffers: dict, band: int, game_key: str):
    """Turn one game into position records. Returns number of positions added."""
    headers = game.headers
    result_str = headers.get("Result", "*")
    white_elo, black_elo = int(headers["WhiteElo"]), int(headers["BlackElo"])
    base = parse_base_seconds(headers.get("TimeControl", ""))
    key_hash = int(hashlib.md5(game_key.encode()).hexdigest()[:15], 16)  # fits in int64

    # Pass 1: walk the moves, collect per-move data and tags.
    board = game.board()
    history: deque = deque(maxlen=HISTORY)
    moves = []
    last_clk = {chess.WHITE: base, chess.BLACK: base}
    for node in game.mainline():
        move = node.move
        mover = board.turn
        clk_before = last_clk[mover]
        tags = tag_move(board, move)
        bits = tags.as_bits()
        rec = dict(
            board=board.copy(stack=True),
            hist=list(history),
            move=move,
            mover=mover,
            clock=clk_before,
            tags=bits,
        )
        moves.append(rec)

        history.appendleft(board.copy(stack=False))
        board.push(move)

        m = CLK_RE.search(node.comment or "")
        if m:
            h, mi, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
            last_clk[mover] = h * 3600 + mi * 60 + s

    n_moves = len(moves)
    if n_moves < MIN_PLIES:
        return 0

    # Per-player tag counts for the whole game (leave-one-out below).
    counts = {chess.WHITE: np.zeros(3, dtype=np.int64), chess.BLACK: np.zeros(3, dtype=np.int64)}
    n_by = {chess.WHITE: 0, chess.BLACK: 0}
    for r in moves:
        b = r["tags"]
        counts[r["mover"]] += np.array([b & 1 > 0, b & 2 > 0, b & 4 > 0], dtype=np.int64)
        n_by[r["mover"]] += 1

    if result_str == "1-0":
        white_score = 1
    elif result_str == "0-1":
        white_score = -1
    elif result_str == "1/2-1/2":
        white_score = 0
    else:
        return 0

    added = 0
    for r in moves:
        mover = r["mover"]
        own_tags = np.array([r["tags"] & 1 > 0, r["tags"] & 2 > 0, r["tags"] & 4 > 0], dtype=np.int64)
        others_n = n_by[mover] - 1
        if others_n <= 0:
            profile = np.full(3, 1 / 3, dtype=np.float32)
        else:
            profile = ((counts[mover] - own_tags) / others_n).astype(np.float32)

        board = r["board"]
        boards, castle, ep, rep, white = encode_record(board, r["hist"])
        # Mover-view result: +1 win, 0 draw, -1 loss.
        result = white_score if mover == chess.WHITE else -white_score
        own_elo = white_elo if mover == chess.WHITE else black_elo
        opp_elo = black_elo if mover == chess.WHITE else white_elo

        buffers["boards"].append(boards)
        buffers["castle"].append(int(castle))
        buffers["ep"].append(int(ep))
        buffers["rep"].append(int(rep))
        buffers["white"].append(int(white))
        buffers["move"].append(label_index(r["move"], black_to_move=(mover == chess.BLACK)))
        buffers["result"].append(result)
        buffers["own_elo"].append(own_elo)
        buffers["opp_elo"].append(opp_elo)
        buffers["clock"].append(r["clock"] if r["clock"] >= 0 else -1.0)
        buffers["profile"].append(profile)
        buffers["tags"].append(r["tags"])
        buffers["band"].append(band)
        buffers["game_key"].append(key_hash)
        added += 1
    return added


class ShardWriter:
    def __init__(self, out_dir: Path, counters: dict):
        self.out_dir = out_dir
        self.counters = counters  # split -> next shard index
        self.buffers = {s: Buffers() for s in ("train", "val", "test")}
        for s in self.buffers:
            (out_dir / s).mkdir(parents=True, exist_ok=True)

    def maybe_flush(self, split: str, force: bool = False):
        buf = self.buffers[split]
        if len(buf) == 0:
            return
        if len(buf) < SHARD_POSITIONS and not force:
            return
        arrays = buf.to_arrays()
        idx = self.counters.get(split, 0)
        final = self.out_dir / split / f"shard_{idx:05d}.npz"
        tmp = final.with_suffix(".npz.tmp")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp, final)
        self.counters[split] = idx + 1
        self.buffers[split] = Buffers()

    def flush_all(self):
        for s in self.buffers:
            self.maybe_flush(s, force=True)


def run(source_url: str, out_dir: Path, target_games: int, max_games: int | None = None,
        log=print, max_accepted: int | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "progress.json"
    if progress_path.exists():
        state = json.loads(progress_path.read_text())
    else:
        state = dict(games_read=0, accepted=0, band_counts=[0] * NUM_BANDS,
                     counters={}, rejects={}, positions=0, bytes_read=0)

    per_band = target_games // NUM_BANDS
    writer = ShardWriter(out_dir / "shards", state["counters"])
    rejects = state["rejects"]
    band_counts = state["band_counts"]

    import urllib.request
    raw = urllib.request.urlopen(source_url, timeout=60)
    expected_bytes = int(raw.headers.get("Content-Length") or 0)  # 0 if the server does not say
    counted = CountingReader(raw)
    stream = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(counted), encoding="utf-8", errors="replace")

    def save():
        writer.flush_all()
        state["counters"] = writer.counters
        state["band_counts"] = band_counts
        state["rejects"] = rejects
        progress_path.write_text(json.dumps(state, indent=2))

    skip = state["games_read"]
    games_seen = skip
    t0 = time.time()
    texts = iter_game_texts(skip_source(stream, skip))
    pending = next(texts, None)  # one game of look-ahead: see below

    def cut_short():
        return expected_bytes and counted.count < expected_bytes

    def stop_early():
        # The connection closed before the whole file arrived. Save, then let the caller retry.
        save()
        stream.close()
        raise ConnectionError(f"download ended early: {counted.count:,} of {expected_bytes:,} bytes")

    while True:
        if max_games is not None and state["games_read"] >= max_games:
            break
        if max_accepted is not None and state["accepted"] >= max_accepted:
            log("reached max accepted games")
            break
        if all(c >= per_band for c in band_counts):
            log("all rating bands are full")
            break
        text = pending
        if text is None:
            if cut_short():
                stop_early()
            log("end of stream")
            break
        pending = next(texts, None)
        if pending is None and cut_short():
            # `text` is the last piece before the cut, so it may be only part of a game.
            # It is not counted: the retry reads it again in full.
            stop_early()
        games_seen += 1
        state["games_read"] += 1

        headers = headers_of(text)
        ok, reason = accept_headers(headers)
        if not ok:
            rejects[reason] = rejects.get(reason, 0) + 1
        else:
            link = headers.get("Site", "")
            game_key = link.rstrip("/").split("/")[-1] or str(games_seen)
            w, b = int(headers["WhiteElo"]), int(headers["BlackElo"])
            band = rating_band(w, b)
            if band is None or band_counts[band] >= per_band:
                rejects["band_full_or_out"] = rejects.get("band_full_or_out", 0) + 1
            else:
                game = chess.pgn.read_game(io.StringIO(text))  # full parse only for kept games
                split = split_for(game_key)
                n = process_game(game, writer.buffers[split].cols, band, game_key)
                if n:
                    band_counts[band] += 1
                    state["accepted"] += 1
                    state["positions"] += n
                    writer.maybe_flush(split)  # keep RAM bounded
                else:
                    rejects["too_short_or_bad_result"] = rejects.get("too_short_or_bad_result", 0) + 1

        if state["games_read"] % CHECKPOINT_EVERY == 0:
            state["bytes_read"] = counted.count
            save()
            log(f"games_read={state['games_read']} accepted={state['accepted']} "
                f"positions={state['positions']} bytes={counted.count/1e6:.0f}MB "
                f"elapsed={time.time()-t0:.0f}s")

    save()
    state["bytes_read"] = counted.count
    progress_path.write_text(json.dumps(state, indent=2))
    stream.close()
    return state
