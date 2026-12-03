"""Rule-based style tagger (design §5.2). No engine. Each move can carry several tags.

Definitions used here (chosen by the builder, design §9):
  King zone  = the king's square plus all squares next to it.
  Piece values for exchange counting: P1 N3 B3 R5 Q9 (king not counted).

Aggressive, if any of:
  * gives check
  * is a capture
  * moves a (non-king) piece into the enemy king zone
  * is a pawn push that ends closer (Chebyshev distance) to the enemy king than it started
  * is a non-capture that leaves the moved piece en prise: attacked by the enemy and
    either undefended, or attacked by a cheaper piece.

Defensive, if any of:
  * moves a (non-king) piece into the mover's own king zone
  * moves a piece off a square the enemy attacked before the move (escape, incl. king)
  * blocks an enemy slider's attack on one of our pieces that was attacked before
  * after the move, the moved piece defends one of our pieces that the enemy attacks
  * recaptures: a capture on the square where the opponent's previous move ended
    (and that previous move was itself a capture)

Passive: none of the above, not a capture, and not a pawn move onto the 5th rank or beyond.
A quiet pawn push onto the 5th rank or beyond that is neither Aggressive nor Defensive gets
no tag at all (the design excludes it from Passive). About 1% of sample moves are like this.
"""

from dataclasses import dataclass

import chess

PIECE_VALUE = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,  # used only to say "undefendable"; king is never exchanged
}

SLIDERS = (chess.BISHOP, chess.ROOK, chess.QUEEN)


@dataclass(frozen=True)
class Tags:
    aggressive: bool
    defensive: bool
    passive: bool

    def as_bits(self) -> int:
        return (1 if self.aggressive else 0) | (2 if self.defensive else 0) | (4 if self.passive else 0)


def _make_zones():
    zones = []
    for s in chess.SQUARES:
        zones.append(frozenset(t for t in chess.SQUARES if chess.square_distance(t, s) <= 1))
    return zones


_KING_ZONES = _make_zones()


def king_zone(square: int):
    return _KING_ZONES[square]


def _enemy_attack_on_piece(board: chess.Board, square: int, enemy: chess.Color):
    """Return (lowest enemy attacker value or None, count of enemy attackers)."""
    attackers = board.attackers(enemy, square)
    if not attackers:
        return None
    lowest = min(PIECE_VALUE[board.piece_type_at(sq)] for sq in attackers)
    return lowest


def _pawn_advanced_past_fifth(move: chess.Move, mover: chess.Color) -> bool:
    rank = chess.square_rank(move.to_square)
    return rank >= 4 if mover == chess.WHITE else rank <= 3


def _is_aggressive(board: chess.Board, move: chess.Move, mover: chess.Color, after: chess.Board) -> bool:
    enemy = not mover
    piece = board.piece_type_at(move.from_square)

    if board.gives_check(move):
        return True
    if board.is_capture(move):
        return True

    enemy_king = board.king(enemy)
    if enemy_king is not None and piece != chess.KING:
        if move.to_square in king_zone(enemy_king):
            return True

    if piece == chess.PAWN and enemy_king is not None:
        dist_before = chess.square_distance(move.from_square, enemy_king)
        dist_after = chess.square_distance(move.to_square, enemy_king)
        if dist_after < dist_before:
            return True

    # Leaves a piece en prise for activity (non-capture, non-king).
    if piece != chess.KING:
        lowest = _enemy_attack_on_piece(after, move.to_square, enemy)
        if lowest is not None:
            defended = bool(after.attackers(mover, move.to_square))
            if not defended or lowest < PIECE_VALUE[piece]:
                return True
    return False


def _is_defensive(board: chess.Board, move: chess.Move, mover: chess.Color, after: chess.Board) -> bool:
    enemy = not mover
    piece = board.piece_type_at(move.from_square)

    own_king = board.king(mover)
    if own_king is not None and piece != chess.KING:
        if move.to_square in king_zone(own_king):
            return True

    # Escape: the moved piece's square was attacked by the enemy before the move.
    if board.is_attacked_by(enemy, move.from_square):
        return True

    # Block: the move's destination is between an enemy slider and one of our pieces
    # that was attacked by that slider before the move.
    for our_sq in chess.SquareSet(board.pieces(chess.ROOK, mover) | board.pieces(chess.BISHOP, mover)
                                  | board.pieces(chess.QUEEN, mover) | board.pieces(chess.KNIGHT, mover)
                                  | board.pieces(chess.PAWN, mover) | board.pieces(chess.KING, mover)):
        for att_sq in board.attackers(enemy, our_sq):
            if board.piece_type_at(att_sq) not in SLIDERS:
                continue
            if move.to_square in chess.SquareSet(chess.between(att_sq, our_sq)):
                return True

    # Defends an attacked piece: after the move, the moved piece defends one of our
    # pieces that the enemy attacks.
    for our_sq in chess.SquareSet(after.occupied_co[mover]):
        if our_sq == move.to_square:
            continue
        if after.is_attacked_by(enemy, our_sq) and move.to_square in after.attackers(mover, our_sq):
            return True

    # Recapture: this capture lands on the square of the opponent's previous capture.
    if board.is_capture(move) and board.move_stack:
        last = board.move_stack[-1]
        prev = board.copy(stack=True)  # keep history so pop() can undo the last move
        prev.pop()
        if last.to_square == move.to_square and prev.is_capture(last):
            return True
    return False


def tag_move(board: chess.Board, move: chess.Move) -> Tags:
    """Tag `move`, which is about to be played on `board` (side to move = board.turn)."""
    mover = board.turn
    after = board.copy(stack=False)  # one copy, shared by both checks
    after.push(move)
    aggressive = _is_aggressive(board, move, mover, after)
    defensive = _is_defensive(board, move, mover, after)
    piece = board.piece_type_at(move.from_square)
    passive = (
        not aggressive
        and not defensive
        and not board.is_capture(move)
        and not (piece == chess.PAWN and _pawn_advanced_past_fifth(move, mover))
    )
    return Tags(aggressive, defensive, passive)


def profile(counts_a: int, counts_d: int, counts_p: int, n_moves: int) -> tuple[float, float, float]:
    """Share of moves carrying each tag. Tags can overlap, so each value is 0..1 separately."""
    if n_moves <= 0:
        return (1 / 3, 1 / 3, 1 / 3)
    return (counts_a / n_moves, counts_d / n_moves, counts_p / n_moves)
