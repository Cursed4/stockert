import chess
import numpy as np

from hcb.encoding import PLANES, encode_record, records_to_planes
from hcb.moves import ALL_MOVES, MOVE_TO_INDEX, NUM_MOVES, index_to_move, label_index


def test_vocabulary_size_and_uniqueness():
    assert NUM_MOVES == 1880
    assert len(set(ALL_MOVES)) == NUM_MOVES


def test_known_moves_in_vocabulary():
    assert "e2e4" in MOVE_TO_INDEX
    assert "g1f3" in MOVE_TO_INDEX
    assert "e7e8q" in MOVE_TO_INDEX  # promotion
    assert "a7b8n" in MOVE_TO_INDEX  # capture-promotion


def test_label_round_trip_white_and_black():
    board = chess.Board()
    for move in board.legal_moves:
        idx = label_index(move, black_to_move=False)
        assert index_to_move(idx, black_to_move=False) == move
    board.push_san("e4")
    for move in board.legal_moves:
        idx = label_index(move, black_to_move=True)
        assert index_to_move(idx, black_to_move=True) == move


def test_black_move_is_mirrored_to_white_vocabulary():
    # Black plays Nf6 (g8f6). Seen from Black's side it is the mirror of g1f3.
    move = chess.Move.from_uci("g8f6")
    assert label_index(move, black_to_move=True) == MOVE_TO_INDEX["g1f3"]


def test_start_position_planes():
    board = chess.Board()
    boards, castle, ep, rep, white = encode_record(board, [])
    planes = records_to_planes(boards[None], np.array([castle]), np.array([ep]),
                               np.array([rep]), np.array([white]))[0]
    assert planes.shape == (PLANES, 8, 8)
    assert PLANES == 91
    assert planes[0, 1].sum() == 8        # our pawns on rank 2
    assert planes[0, 0].sum() == 0       # our pawn plane is only rank 2
    assert planes[6, 6].sum() == 8        # their pawns on rank 7 (row 6)
    assert planes[84].sum() == 64 and planes[85].sum() == 64  # our K, Q rights
    assert planes[86].sum() == 64 and planes[87].sum() == 64  # their K, Q rights
    assert planes[88].sum() == 0          # no en passant
    assert planes[89].sum() == 0          # not repeated
    assert planes[90].sum() == 64         # white to move


def test_black_to_move_is_flipped():
    board = chess.Board()
    board.push_san("e4")                  # Black to move
    boards, castle, ep, rep, white = encode_record(board, [chess.Board()])
    planes = records_to_planes(boards[None], np.array([castle]), np.array([ep]),
                               np.array([rep]), np.array([white]))[0]
    # Black's pawns sit on rank 7 which becomes row 1 after the flip: "ours" pawns on row 1.
    assert planes[0, 1].sum() == 8
    # White's e-pawn on e4 (rank index 3) is mirrored to rank index 4 = row 4, file e (col 4).
    assert planes[6, 4, 4] == 1.0
    assert planes[90].sum() == 0          # black to move


def test_en_passant_square_plane():
    board = chess.Board("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3")
    boards, castle, ep, rep, white = encode_record(board, [])
    planes = records_to_planes(boards[None], np.array([castle]), np.array([ep]),
                               np.array([rep]), np.array([white]))[0]
    assert planes[88, 5, 3] == 1.0       # d6 = row 5, file d


def test_castling_bits_follow_side_to_move():
    board = chess.Board("4k2r/8/8/8/8/8/8/R3K3 w k - 0 1")
    _, castle, _, _, _ = encode_record(board, [])
    # White: no castling rights, Black: kingside only -> only "theirs K" (bit 2)
    assert int(castle) == 4


def test_history_is_stored_and_padded():
    past = chess.Board()
    now = chess.Board()
    now.push_san("e4")
    boards, _, _, _, _ = encode_record(now.copy(), [past])
    # Snapshot 1 is the previous position (start), which has 16 pieces in total.
    snap1 = boards[1]
    total = sum(bin(int(bb)).count("1") for bb in snap1)
    assert total == 32
    # Snapshots beyond the history passed are zeros.
    assert all(int(bb) == 0 for bb in boards[2])
