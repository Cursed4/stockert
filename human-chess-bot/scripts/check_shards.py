"""Sanity-check shards: rebuild each stored position as a real board and verify it.

For every position it checks:
  1. the stored move (label) is a legal move on the rebuilt board;
  2. the stored tag bits equal a fresh tagging of that move on the rebuilt board.
     Caveat: the 'recapture' rule needs move history, which the rebuilt board does not
     have, so mismatches are counted but not explained here.

Usage: python scripts/check_shards.py data/sample/shards --samples 3
"""

import argparse
from pathlib import Path

import chess
import numpy as np

from hcb.encoding import _mirror_bb
from hcb.moves import index_to_move
from hcb.tagger import tag_move

PIECES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]


def _squares(bb: int):
    out = []
    while bb:
        lsb = bb & -bb
        out.append(lsb.bit_length() - 1)
        bb ^= lsb
    return out


def rebuild_board(bitboards: np.ndarray, white_to_move: int, castle: int, ep: int) -> chess.Board:
    """bitboards: uint64[12] in side-to-move frame (ours 0..5, theirs 6..11).

    castle: 4 bits [ours K, ours Q, theirs K, theirs Q] in the side-to-move frame.
    ep: en passant square in the side-to-move frame, or -1.
    """
    black_to_move = white_to_move == 0
    us = chess.BLACK if black_to_move else chess.WHITE
    them = not us
    board = chess.Board(None)
    for i, pt in enumerate(PIECES):
        ours = int(bitboards[i])
        theirs = int(bitboards[6 + i])
        if black_to_move:
            ours, theirs = _mirror_bb(ours), _mirror_bb(theirs)
        for sq in _squares(ours):
            board.set_piece_at(sq, chess.Piece(pt, us))
        for sq in _squares(theirs):
            board.set_piece_at(sq, chess.Piece(pt, them))

    # Castling rights in real coordinates. Frame flip maps h1<->h8 and a1<->a8 by
    # vertical mirror, which is exactly what we want for "ours" when Black moves.
    rights = chess.BB_EMPTY
    base_rank = 0 if us == chess.WHITE else 7
    def sq(file, rank):
        return chess.square(file, rank)
    if castle & 1:
        rights |= chess.BB_SQUARES[sq(7, base_rank)]
    if castle & 2:
        rights |= chess.BB_SQUARES[sq(0, base_rank)]
    if castle & 4:
        rights |= chess.BB_SQUARES[sq(7, 7 - base_rank)]
    if castle & 8:
        rights |= chess.BB_SQUARES[sq(0, 7 - base_rank)]
    board.castling_rights = rights & board.occupied
    board.turn = us
    if ep >= 0:
        real_ep = ep ^ 56 if black_to_move else ep
        board.ep_square = real_ep
    return board


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shard_dir", type=Path)
    ap.add_argument("--samples", type=int, default=3)
    args = ap.parse_args()

    files = sorted(args.shard_dir.rglob("*.npz"))
    total = legal = tag_match = tag_mismatch = 0
    examples = []  # first few positions, for display

    for f in files:
        with np.load(f) as z:
            boards, moves, white, tags = z["boards"], z["move"], z["white"], z["tags"]
            castle, ep = z["castle"], z["ep"]
            for i in range(len(moves)):
                total += 1
                board = rebuild_board(boards[i, 0], int(white[i]), int(castle[i]), int(ep[i]))
                move = index_to_move(int(moves[i]), board.turn == chess.BLACK)
                if move not in board.legal_moves:
                    continue
                legal += 1
                fresh = tag_move(board, move).as_bits()
                if fresh == int(tags[i]):
                    tag_match += 1
                else:
                    tag_mismatch += 1
                if len(examples) < args.samples and total % 997 == 1:
                    examples.append((board.fen(), move.uci(), int(tags[i])))

    print(f"shard files:                 {len(files)}")
    print(f"positions checked:           {total}")
    print(f"move legal on rebuilt board: {legal} ({100 * legal / max(total, 1):.2f}%)")
    print(f"tags match fresh tagging:    {tag_match} ({100 * tag_match / max(legal, 1):.2f}% of legal)")
    print(f"tag mismatches:              {tag_mismatch}")
    print("examples (FEN | move | tag bits: A=1 D=2 P=4):")
    for fen, uci, bits in examples[: args.samples]:
        print(f"  {fen} | {uci} | {bits}")


if __name__ == "__main__":
    main()
