"""The data build must notice a download that stops early, and resume it."""

import json
import urllib.request

import pytest
import zstandard

from hcb import pipeline

N = 1500  # enough games that the compressed file has several blocks, so half of it still decodes

MOVES = ("1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. c3 Nf6 5. d4 exd4 6. cxd4 Bb4+ "
         "7. Nc3 Nxe4 8. O-O Nxc3 9. bxc3 Bxc3 10. Qb3 d5 1-0")


def pgn(n_games: int) -> bytes:
    games = []
    for i in range(n_games):
        games.append(
            f'[Event "Rated Blitz game"]\n[Site "https://lichess.org/g{i:07d}"]\n'
            f'[White "w{i}"]\n[Black "b{i}"]\n[Result "1-0"]\n'
            f'[WhiteElo "{1200 + i % 7 * 100}"]\n[BlackElo "{1210 + i % 7 * 100}"]\n'
            f'[TimeControl "180+0"]\n[Termination "Normal"]\n\n{MOVES}\n\n'
        )
    return zstandard.ZstdCompressor().compress("".join(games).encode())


class FakeResponse:
    """Serves `data` but stops after `cut` bytes, while claiming the full length."""

    def __init__(self, data: bytes, cut: int | None = None):
        self.data = data[:cut] if cut is not None else data
        self.headers = {"Content-Length": str(len(data))}
        self.pos = 0

    def read(self, n=-1):
        if n is None or n < 0:
            n = len(self.data) - self.pos
        chunk = self.data[self.pos:self.pos + n]
        self.pos += len(chunk)
        return chunk


def serve(monkeypatch, data, cut=None):
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=60: FakeResponse(data, cut))


def test_full_download_ends_normally(tmp_path, monkeypatch):
    data = pgn(N)
    serve(monkeypatch, data)
    state = pipeline.run("http://test/file.pgn.zst", tmp_path, target_games=10_000, log=lambda *_: None)
    assert state["games_read"] == N and state["accepted"] == N


def test_early_end_raises_then_resume_finishes(tmp_path, monkeypatch):
    data = pgn(N)
    serve(monkeypatch, data, cut=len(data) // 2)
    with pytest.raises(ConnectionError, match="download ended early"):
        pipeline.run("http://test/file.pgn.zst", tmp_path, target_games=10_000, log=lambda *_: None)
    saved = json.loads((tmp_path / "progress.json").read_text())
    assert 0 < saved["games_read"] < N

    serve(monkeypatch, data)  # the retry gets the whole file
    state = pipeline.run("http://test/file.pgn.zst", tmp_path, target_games=10_000, log=lambda *_: None)
    assert state["games_read"] == N
    assert state["accepted"] == N  # no game counted twice, none lost


def test_server_without_length_is_trusted(tmp_path, monkeypatch):
    data = pgn(N)
    fake = FakeResponse(data, cut=len(data) // 2)
    fake.headers = {}
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=60: fake)
    state = pipeline.run("http://test/file.pgn.zst", tmp_path, target_games=10_000, log=lambda *_: None)
    assert 0 < state["games_read"] < N
