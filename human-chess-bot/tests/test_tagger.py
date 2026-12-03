import chess

from hcb.tagger import Tags, profile, tag_move


def tags_for(fen: str, uci: str, history_moves: list[str] | None = None) -> Tags:
    board = chess.Board(fen)
    for m in history_moves or []:
        board.push_uci(m)
    return tag_move(board, chess.Move.from_uci(uci))


def test_check_is_aggressive():
    # Rh8+ gives check to Ke8 along the 8th rank.
    t = tags_for("4k3/8/8/8/8/8/8/4K2R w - - 0 1", "h1h8")
    assert t == Tags(aggressive=True, defensive=False, passive=False)


def test_quiet_king_move_is_passive():
    t = tags_for("4k3/8/8/8/8/8/8/4K2R w - - 0 1", "e1f2")
    assert t.passive and not t.aggressive and not t.defensive


def test_short_pawn_move_far_from_king_is_passive():
    # Black king on a1, white pawn e2-e4 (still on rank 4, not past the 5th): not aggressive.
    t = tags_for("8/8/8/8/8/8/4P3/k3K3 w - - 0 1", "e2e4")
    assert t == Tags(aggressive=False, defensive=False, passive=True)


def test_pawn_push_toward_enemy_king_is_aggressive():
    # Black king on a8: e2-e4 brings the pawn closer to the king (7 -> 4 steps).
    t = tags_for("k7/8/8/8/8/8/4P3/4K3 w - - 0 1", "e2e4")
    assert t.aggressive


def test_capture_is_aggressive_not_passive():
    t = tags_for("k7/8/3p4/8/4N3/8/8/K7 w - - 0 1", "e4d6")
    assert t.aggressive and not t.passive


def test_knight_to_square_attacked_by_pawn_is_aggressive():
    # Black pawn c4 attacks d3; Nd3 is then en prise, undefended, to a pawn.
    t = tags_for("k7/8/8/8/2p5/8/8/K3N3 w - - 0 1", "e1d3")
    assert t.aggressive and not t.passive


def test_move_into_own_king_zone_is_defensive():
    # White king a1; Rb1 moves next to it (b1 is in the king zone).
    t = tags_for("k7/8/8/8/8/8/8/K3R3 w - - 0 1", "e1b1")
    assert t.defensive and not t.passive


def test_escape_from_attacked_square_is_defensive():
    # Black bishop b1 attacks the rook on e4 along the diagonal. Re4-e5 escapes.
    t = tags_for("k7/8/8/8/4R3/8/8/1b2K3 w - - 0 1", "e4e5")
    assert t.defensive
    assert not t.aggressive
    assert not t.passive


def test_recapture_is_defensive():
    # Black captures d5xe4; White recaptures Qxe4 on the same square.
    fen = "k7/8/8/3p4/4N3/8/8/K3Q3 b - - 0 1"
    board = chess.Board(fen)
    board.push_uci("d5e4")
    recap = tag_move(board, chess.Move.from_uci("e1e4"))
    assert recap.aggressive                     # it is a capture
    assert recap.defensive                      # and it is a recapture
    assert not recap.passive


def test_quiet_non_recapture_after_capture_is_not_defensive():
    fen = "k7/8/8/3p4/4N3/8/8/K3Q3 b - - 0 1"
    board = chess.Board(fen)
    board.push_uci("d5e4")
    quiet = tag_move(board, chess.Move.from_uci("a1b1"))
    assert not quiet.defensive
    assert quiet.passive


def test_every_legal_move_in_start_position_gets_a_tag():
    # Only checks the start position (no pawn reaches the 5th rank there).
    board = chess.Board()
    for move in list(board.legal_moves):
        t = tag_move(board, move)
        assert t.aggressive or t.defensive or t.passive, move.uci()


def test_profile_fractions_and_empty_game():
    assert profile(3, 1, 6, 10) == (0.3, 0.1, 0.6)
    assert profile(0, 0, 0, 0) == (1 / 3, 1 / 3, 1 / 3)
