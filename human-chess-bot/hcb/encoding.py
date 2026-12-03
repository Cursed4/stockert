"""Board -> network input planes.

Each training position is stored compactly as 7 bitboard snapshots (current position
plus the 6 previous positions), each with 12 piece bitboards. Everything is expressed
from the side-to-move's point of view: when Black is to move, the board is mirrored
vertically and colours are swapped, so "ours" is always the side to move.

Planes (91 total, each 8x8):
  0..83   7 snapshots x 12 piece planes  (snapshot 0 = now, 1..6 = earlier)
          within a snapshot: 0..5 = ours (P N B R Q K), 6..11 = theirs
  84..87  castling rights: ours K, ours Q, theirs K, theirs Q
  88      en passant square
  89      position repeated at least twice in the game
  90      side to move was White (before mirroring)
"""

import chess
import numpy as np

HISTORY = 6  # previous positions kept
SNAPSHOTS = HISTORY + 1
PLANES = SNAPSHOTS * 12 + 7  # 91


def _mirror_bb(bb: int) -> int:
    """Vertical flip of a 64-bit bitboard: reverse the 8 rank bytes."""
    return int.from_bytes(bb.to_bytes(8, "little")[::-1], "little")


def board_bitboards(board: chess.Board, black_to_move_flip: bool) -> np.ndarray:
    """Return uint64[12]: our 6 piece bitboards then their 6, from the side to move's view."""
    us = board.turn
    out = np.zeros(12, dtype=np.uint64)
    for i, piece_type in enumerate(range(1, 7)):  # P N B R Q K
        ours = int(board.pieces_mask(piece_type, us))
        theirs = int(board.pieces_mask(piece_type, not us))
        if black_to_move_flip:
            ours, theirs = _mirror_bb(ours), _mirror_bb(theirs)
        out[i] = ours
        out[6 + i] = theirs
    return out


def encode_record(board: chess.Board, history: list[chess.Board]):
    """Encode one position.

    board:   the position to predict a move from (side to move = board.turn).
    history: up to HISTORY earlier positions, most recent first.

    Returns (boards uint64[7,12], castle uint8 (4 bits), ep int8 (-1 = none),
             repeated uint8 (0/1), white_to_move uint8 (0/1)).
    """
    flip = board.turn == chess.BLACK
    boards = np.zeros((SNAPSHOTS, 12), dtype=np.uint64)
    boards[0] = board_bitboards(board, flip)
    for k, past in enumerate(history[:HISTORY], start=1):
        boards[k] = board_bitboards(past, past.turn == chess.BLACK)
    # Pad missing history with zeros (already zero).

    us = board.turn
    castle = 0
    if board.has_kingside_castling_rights(us):
        castle |= 1
    if board.has_queenside_castling_rights(us):
        castle |= 2
    if board.has_kingside_castling_rights(not us):
        castle |= 4
    if board.has_queenside_castling_rights(not us):
        castle |= 8

    ep = -1
    if board.ep_square is not None:
        ep = board.ep_square ^ 56 if flip else board.ep_square

    repeated = 1 if board.is_repetition(2) else 0
    white_to_move = 0 if flip else 1
    return boards, np.uint8(castle), np.int8(ep), np.uint8(repeated), np.uint8(white_to_move)


def records_to_planes(boards: np.ndarray, castle: np.ndarray, ep: np.ndarray,
                      repeated: np.ndarray, white_to_move: np.ndarray) -> np.ndarray:
    """Vectorised: batch of stored records -> float32 planes (N, PLANES, 8, 8).

    boards: uint64 (N, 7, 12); castle/ep/repeated/white_to_move: (N,).
    """
    n = boards.shape[0]
    # bits: (N, 7, 12, 8) bytes -> (N, 7, 12, 64) bits, little bit order = square index.
    as_bytes = boards.astype("<u8").view(np.uint8).reshape(n, SNAPSHOTS, 12, 8)
    bits = np.unpackbits(as_bytes, axis=-1, bitorder="little")  # (N,7,12,8*8)
    planes = bits.reshape(n, SNAPSHOTS * 12, 8, 8).astype(np.float32)

    meta = np.zeros((n, 7, 8, 8), dtype=np.float32)
    for bit in range(4):
        meta[:, bit] = ((castle >> bit) & 1).astype(np.float32)[:, None, None]
    ep_ok = ep >= 0
    idx = np.nonzero(ep_ok)[0]
    if idx.size:
        sq = ep[idx].astype(np.int64)
        meta[idx, 4, sq // 8, sq % 8] = 1.0
    meta[:, 5] = repeated.astype(np.float32)[:, None, None]
    meta[:, 6] = white_to_move.astype(np.float32)[:, None, None]
    return np.concatenate([planes, meta.reshape(n, 7, 8, 8)], axis=1)
