"""Move vocabulary, the same as the one used by Maia / Maia-2.

The vocabulary is built from White's point of view:
  * every queen-line or knight move from every square (1,792 + 64 - ... see tests), and
  * pawn promotions on the 7th->8th rank (queen, rook, bishop, knight).

When Black is to move, the board is mirrored vertically (square ^ 56) so the
network always sees "the side to move" as White. The label is mirrored the same way.
"""

import chess

_KNIGHT_OR_QUEEN_MOVES = None


def _build_base_moves():
    moves = []
    for square in chess.SQUARES:
        for piece_type in (chess.QUEEN, chess.KNIGHT):
            board = chess.Board(None)
            board.set_piece_at(square, chess.Piece(piece_type, chess.WHITE))
            moves.extend(m.uci() for m in board.legal_moves)
    return moves


def _build_promotions():
    # Mirrors maia2's generate_pawn_promotions for White only.
    promos = []
    for file in "abcdefgh":
        for piece in "qrbn":
            promos.append(f"{file}7{file}8{piece}")
        if file != "a":
            left = chr(ord(file) - 1)
            for piece in "qrbn":
                promos.append(f"{file}7{left}8{piece}")
        if file != "h":
            right = chr(ord(file) + 1)
            for piece in "qrbn":
                promos.append(f"{file}7{right}8{piece}")
    return promos


ALL_MOVES = _build_base_moves() + _build_promotions()
MOVE_TO_INDEX = {uci: i for i, uci in enumerate(ALL_MOVES)}
NUM_MOVES = len(ALL_MOVES)


def label_index(move: chess.Move, black_to_move: bool) -> int:
    """Index in the vocabulary for `move`, seen from the side to move."""
    if black_to_move:
        move = chess.Move(
            move.from_square ^ 56, move.to_square ^ 56, move.promotion
        )
    return MOVE_TO_INDEX[move.uci()]


def index_to_move(index: int, black_to_move: bool) -> chess.Move:
    """Inverse of label_index: returns the move in the real board's coordinates."""
    move = chess.Move.from_uci(ALL_MOVES[index])
    if black_to_move:
        move = chess.Move(
            move.from_square ^ 56, move.to_square ^ 56, move.promotion
        )
    return move
