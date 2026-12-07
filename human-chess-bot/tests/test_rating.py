import math

import pytest

from hcb import rating as R


# ----- Glicko-1: numbers from Glickman's paper (glicko.pdf) -----

PAPER_GAMES = [(1400, 30, 1), (1550, 100, 0), (1700, 300, 0)]


def test_q_constant():
    assert R.Q == pytest.approx(0.0057565, abs=1e-7)


@pytest.mark.parametrize("rd, want", [(30, 0.9955), (100, 0.9531), (300, 0.7242)])
def test_g_matches_paper_table(rd, want):
    assert R.g(rd) == pytest.approx(want, abs=5e-5)


@pytest.mark.parametrize("r_j, rd_j, want", [(1400, 30, 0.639), (1550, 100, 0.432), (1700, 300, 0.303)])
def test_expected_matches_paper_table(r_j, rd_j, want):
    assert R.expected(1500, r_j, rd_j) == pytest.approx(want, abs=5e-4)


def test_update_matches_paper_example():
    r, rd = R.glicko1_update(1500, 200, PAPER_GAMES)
    assert r == pytest.approx(1464, abs=0.5)
    assert rd == pytest.approx(151.4, abs=0.05)


def test_expected_outcome_matches_paper_example():
    assert R.expected_outcome(1400, 80, 1500, 150) == pytest.approx(0.376, abs=5e-4)


def test_confidence_interval_matches_paper_example():
    lo, hi = R.confidence_interval(1500, 30)
    assert (round(lo), round(hi)) == (1441, 1559)


def test_solve_c_matches_paper_example():
    c = R.solve_c(50, 30)
    assert c == pytest.approx(63.2, abs=0.05)
    assert R.inflate_rd(50, c, 30) == pytest.approx(350)


def test_rd_inflation_is_capped_and_no_games_changes_nothing():
    assert R.inflate_rd(340, 100, 10) == 350
    assert R.glicko1_update(1600, 80, []) == (1600, 80)


def test_games_always_shrink_rd_and_wins_raise_rating():
    r, rd = R.glicko1_update(1500, 200, [(1500, 50, 1)])
    assert r > 1500 and rd < 200
    r2, _ = R.glicko1_update(1500, 200, [(1500, 50, 0)])
    assert r2 < 1500
    assert r - 1500 == pytest.approx(1500 - r2)


def test_high_rd_moves_more_than_low_rd():
    big, _ = R.glicko1_update(1500, 300, [(1500, 50, 1)])
    small, _ = R.glicko1_update(1500, 50, [(1500, 50, 1)])
    assert big - 1500 > 4 * (small - 1500)


# ----- Glicko-2: numbers from Glickman's example (glicko2.pdf) -----

def test_glicko2_matches_paper_example():
    r, rd, sigma = R.glicko2_update(1500, 200, 0.06, PAPER_GAMES, tau=0.5)
    assert r == pytest.approx(1464.06, abs=0.01)
    assert rd == pytest.approx(151.52, abs=0.01)
    assert sigma == pytest.approx(0.05999, abs=1e-5)


def test_glicko2_no_games_only_grows_rd():
    r, rd, sigma = R.glicko2_update(1500, 100, 0.06, [])
    assert r == 1500 and sigma == 0.06 and rd > 100


# ----- Common ground -----

def test_both_systems_use_the_same_expected_score_curve():
    # Glicko-2's internal scale is 1/q, so its expected score equals Glicko-1's on the display scale.
    assert 1 / R.GLICKO2_SCALE == pytest.approx(R.Q, rel=1e-6)
    for r, r_j, rd_j in [(1500, 1400, 30), (1200, 1850, 220), (2300, 2100, 75)]:
        mu, mu_j, phi_j = (r - 1500) / R.GLICKO2_SCALE, (r_j - 1500) / R.GLICKO2_SCALE, rd_j / R.GLICKO2_SCALE
        g2 = 1 / math.sqrt(1 + 3 * phi_j**2 / math.pi**2)
        e2 = 1 / (1 + math.exp(-g2 * (mu - mu_j)))
        assert e2 == pytest.approx(R.expected(r, r_j, rd_j), abs=1e-6)


def test_lichess_is_the_common_scale():
    m = R.DEFAULT_MAPS["lichess"]
    assert m.to_sr(1730) == 1730 and m.from_sr(1730) == 1730 and not m.provisional


def test_chesscom_map_is_the_measured_line_and_round_trips():
    m = R.DEFAULT_MAPS["chesscom"]
    assert not m.provisional
    assert m.to_sr(1000) == pytest.approx(1353)
    assert m.to_sr(2000) == pytest.approx(1964)
    assert m.from_sr(m.to_sr(1234)) == pytest.approx(1234)


def test_fit_rating_map_recovers_a_line():
    pairs = [(x, 0.85 * x + 480) for x in (800, 1200, 1500, 1900, 2300)]
    m = R.fit_rating_map(pairs)
    assert m.slope == pytest.approx(0.85) and m.intercept == pytest.approx(480)
    assert not m.provisional
    with pytest.raises(ValueError):
        R.fit_rating_map([(1500, 1700)])
    with pytest.raises(ValueError):
        R.fit_rating_map([(1500, 1700), (1500, 1800)])


def test_maps_save_and_load(tmp_path):
    p = tmp_path / "maps.json"
    maps = dict(R.DEFAULT_MAPS)
    maps["chesscom"] = R.RatingMap(0.9, 300.0, False, "test")
    R.save_maps(p, maps)
    loaded = R.load_maps(p)
    assert loaded["chesscom"] == maps["chesscom"]
    assert loaded["lichess"] == R.DEFAULT_MAPS["lichess"]
    assert R.load_maps(tmp_path / "missing.json") == R.DEFAULT_MAPS


# ----- Bot calibration maths -----

def test_gap_from_score():
    assert R.gap_from_score(0.5, 100) == pytest.approx(0)
    assert R.gap_from_score(10 / 11, 1000) == pytest.approx(400, abs=0.01)  # 10:1 odds
    assert R.gap_from_score(0.25, 100) == pytest.approx(-R.gap_from_score(0.75, 100))
    assert math.isfinite(R.gap_from_score(1.0, 50)) and R.gap_from_score(1.0, 50) > 600


def test_ladder_keeps_the_average_and_the_gaps():
    ladder = R.ladder_from_gaps([1000, 1200, 1400], [100, 150])
    assert sum(ladder) / 3 == pytest.approx(1200)
    assert ladder[1] - ladder[0] == pytest.approx(100) and ladder[2] - ladder[1] == pytest.approx(150)


def test_calibration_interpolates_and_extends():
    c = R.Calibration((1000, 1200, 1400), (1050, 1150, 1400))
    assert c.strength(1100) == pytest.approx(1100)
    assert c.strength(1300) == pytest.approx(1275)
    assert c.strength(900) == pytest.approx(950)
    assert c.strength(1500) == pytest.approx(1500)


# ----- Stockert rating for the player -----

def test_scale_changes_the_curve_but_not_the_paper_defaults():
    assert R.expected(1900, 1500, 0) == pytest.approx(10 / 11)  # 400 points = 10:1 with the paper's scale
    assert R.expected(2150, 1500, 0, scale=650) == pytest.approx(10 / 11)  # 650 points = 10:1 on the Stockert scale
    assert R.expected(1700, 1500, 0, scale=650) < R.expected(1700, 1500, 0)
    assert R.STOCKERT_SCALE == 650


def test_stockert_rating_finds_the_level_where_real_scores_match():
    # A player who scores against a 1900 bot what real players 400 points lower score (scale 650)
    # should settle about 400 points below the bot.
    win_rate = R.expected(1500, 1900, 0, scale=650)
    p = R.PlayerRating()
    wins = 0.0
    for i in range(3000):
        wins += win_rate
        score = 1.0 if wins >= 1.0 else 0.0
        wins -= score
        p.rate_game(1900, score, now=1000.0 + i)
    assert abs(p.rating - 1500) < 60


def test_new_player_starts_unrated():
    p = R.PlayerRating()
    assert (p.rating, p.rd, p.games) == (1500, 350, 0)
    assert p.summary(R.DEFAULT_MAPS)["provisional"]


def test_rate_game_uses_glicko1_single_game():
    p = R.PlayerRating()
    change = p.rate_game(1500, 1.0, now=1000.0)
    want_r, want_rd = R.glicko1_update(1500, 350, [(1500, R.BOT_RD, 1.0)], R.STOCKERT_SCALE)
    assert p.rating == pytest.approx(want_r) and p.rd == pytest.approx(want_rd)
    assert p.games == 1 and p.last_played == 1000.0
    assert change["before"] == 1500 and change["after"] == pytest.approx(want_r)
    assert change["expected"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        p.rate_game(1500, 0.7)


def test_rating_settles_and_rd_has_a_floor():
    p = R.PlayerRating()
    for i in range(400):
        p.rate_game(1500, 1.0 if i % 2 else 0.0, now=1000.0 + i)
    assert p.rd == R.RD_MIN
    assert abs(p.rating - 1500) < 40


def test_idle_time_raises_rd():
    p = R.PlayerRating(rating=1600, rd=50, games=30, last_played=0.0)
    day = 86400.0
    assert p.current_rd(now=0.0) == pytest.approx(50)
    assert 50 < p.current_rd(now=365 * day) < 350
    assert p.current_rd(now=5 * 365.25 * day) == pytest.approx(350)


def test_seed_from_a_site_rating():
    p = R.PlayerRating()
    p.seed("chesscom", 1600, R.DEFAULT_MAPS)
    assert p.rating == pytest.approx(1719.6) and p.rd == 200
    p.seed("lichess", 1700, R.DEFAULT_MAPS)
    assert p.rating == 1700 and p.rd == 150
    with pytest.raises(ValueError):
        p.seed("fide", 1700, R.DEFAULT_MAPS)


def test_player_saves_and_loads(tmp_path):
    path = tmp_path / "sub" / "player.json"
    p = R.PlayerRating()
    p.rate_game(1400, 0.5, now=5.0)
    p.save(path)
    q = R.PlayerRating.load(path)
    assert q == p
    assert R.PlayerRating.load(tmp_path / "none.json") == R.PlayerRating()
