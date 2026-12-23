from enginetools_samples import FEN_A, FEN_B, FEN_C, PAIR1, PAIR2, UNFINISHED, game, output

from enginetools import footer, pgn
from enginetools.llr import Penta


def write(tmp_path, games, out_text, book_lines=(FEN_A, FEN_B, FEN_C)):
    (tmp_path / "games.pgn").write_text("".join(games))
    (tmp_path / "out.txt").write_text(out_text)
    (tmp_path / "engines.log").write_text("")
    (tmp_path / "book.epd").write_text("\n".join(book_lines) + "\n")


def run_footer(tmp_path, capsys, *extra):
    args = [
        "--pgn",
        str(tmp_path / "games.pgn"),
        "--log",
        str(tmp_path / "engines.log"),
        "--output",
        str(tmp_path / "out.txt"),
        "--book",
        str(tmp_path / "book.epd"),
        "--engine1",
        "hce",
        *extra,
    ]
    status = footer.main(args)
    return status, capsys.readouterr().out


def test_read_games_and_movetext(tmp_path):
    (tmp_path / "g.pgn").write_text("".join(PAIR1 + [UNFINISHED]))
    games = pgn.read_games(tmp_path / "g.pgn")
    assert len(games) == 3
    assert games[0].moves == ["Nc6", "Nf3"]
    assert games[0].comments == ["+0.10/5 0.002s", "+0.45/5 0.001s"]
    assert games[0].normalized_movetext() == "Nc6 {+0.10/5} Nf3 {+0.45/5} 1-0"
    assert games[0].opening == " ".join(FEN_A.split()[:4])
    assert not games[2].finished()


def test_pairing_and_penta(tmp_path):
    (tmp_path / "g.pgn").write_text("".join(PAIR1 + PAIR2 + [UNFINISHED]))
    games = pgn.read_games(tmp_path / "g.pgn")
    report = pgn.pair_games(games, "hce")
    assert len(report.pairs) == 2
    assert len(report.incomplete) == 1
    assert report.duplicate_openings == 0
    assert pgn.penta(report.pairs, "hce") == Penta(ww=1, wd=1)


def test_duplicate_opening_detected(tmp_path):
    dup = [g.replace('[Round "2"]', '[Round "3"]') for g in PAIR1]
    (tmp_path / "g.pgn").write_text("".join(PAIR1 + dup))
    report = pgn.pair_games(pgn.read_games(tmp_path / "g.pgn"), "hce")
    assert report.duplicate_openings == 0  # same round number, so a round conflict instead
    assert report.round_conflicts
    dup = [g.replace('[Round "1"]', '[Round "3"]') for g in PAIR1]
    (tmp_path / "g.pgn").write_text("".join(PAIR1 + dup))
    report = pgn.pair_games(pgn.read_games(tmp_path / "g.pgn"), "hce")
    assert report.duplicate_openings == 1


def test_footer_valid_with_sprt(tmp_path, capsys):
    write(tmp_path, PAIR1 + PAIR2, output([0, 0, 0, 1, 1], llr="0.06"))
    status, out = run_footer(
        tmp_path,
        capsys,
        "--sprt",
        "elo0=0 elo1=10 alpha=0.05 beta=0.05 model=logistic",
        "--pairs-max",
        "2",
    )
    assert status == 0, out
    assert "recount equals runner counts: yes" in out
    assert "round to book line check: pass" in out
    # The runner's own line says H1, but 0.06 is inside the bounds and pairs_max was reached.
    assert "verdict (from LLR and bounds): inconclusive (pairs_max reached)" in out


def test_footer_population_and_extra_games(tmp_path, capsys):
    # The runner stopped after pair 1; pair 2 completed afterwards and an unfinished game remains.
    write(tmp_path, PAIR1 + PAIR2 + [UNFINISHED], output([0, 0, 0, 0, 1], llr="0.03"))
    status, out = run_footer(
        tmp_path, capsys, "--sprt", "elo0=0 elo1=10 alpha=0.05 beta=0.05", "--pairs-max", "100"
    )
    assert status == 0, out
    assert "complete pairs beyond the population: 1" in out
    assert "unfinished or unpaired games, not counted: 1" in out
    assert "no verdict (stopped inside the bounds)" in out


def test_footer_llr_mismatch_aborts(tmp_path, capsys):
    write(tmp_path, PAIR1 + PAIR2, output([0, 0, 0, 1, 1], llr="0.07"))
    status, out = run_footer(
        tmp_path, capsys, "--sprt", "elo0=0 elo1=10 alpha=0.05 beta=0.05", "--pairs-max", "2"
    )
    assert status == 2
    assert "independent LLR differs" in out


def test_footer_count_mismatch_aborts(tmp_path, capsys):
    write(tmp_path, PAIR1 + PAIR2, output([0, 0, 1, 0, 1]))
    status, out = run_footer(tmp_path, capsys, "--rounds", "2")
    assert status == 2
    assert "differ from the runner's" in out


def test_footer_duplicate_and_book_order(tmp_path, capsys):
    dup = [g.replace('[Round "1"]', '[Round "3"]') for g in PAIR1]
    write(tmp_path, PAIR1 + PAIR2 + dup, output([0, 0, 0, 1, 2]), book_lines=(FEN_A, FEN_B, FEN_A))
    status, out = run_footer(tmp_path, capsys, "--rounds", "3")
    assert status == 2
    assert "duplicate openings" in out

    write(tmp_path, PAIR2 + PAIR1, output([0, 0, 0, 1, 1]), book_lines=(FEN_B, FEN_A))
    status, out = run_footer(tmp_path, capsys, "--rounds", "2")
    assert status == 2
    assert "line order" in out


def test_footer_fixed_rounds_and_bad_termination(tmp_path, capsys):
    write(tmp_path, PAIR1 + PAIR2, output([0, 0, 0, 1, 1]))
    status, out = run_footer(tmp_path, capsys, "--rounds", "2")
    assert status == 0, out
    assert "fixed rounds, SPRT off" in out

    crashed = PAIR2[:1] + [game(2, "material", "hce", "0-1", FEN_B, "2. Nc3", "illegal move")]
    write(tmp_path, PAIR1 + crashed, output([0, 0, 0, 1, 1]))
    status, out = run_footer(tmp_path, capsys, "--rounds", "2")
    assert status == 2
    assert "illegal move 1" in out

    write(tmp_path, PAIR1 + PAIR2 + [UNFINISHED], output([0, 0, 0, 1, 1]))
    status, out = run_footer(tmp_path, capsys, "--rounds", "2")
    assert status == 2


def test_footer_wrong_first_engine(tmp_path, capsys):
    write(tmp_path, PAIR1, output([0, 0, 0, 0, 1], first="material"))
    status, out = run_footer(tmp_path, capsys, "--rounds", "1")
    assert status == 2
    assert "first" in out


def test_footer_rounds_past_short_book(tmp_path, capsys):
    # A two-line book with three rounds: fastchess wraps, so round 3 replays line 1.
    wrapped = [g.replace('[Round "1"]', '[Round "3"]') for g in PAIR1]
    write(tmp_path, PAIR1 + PAIR2 + wrapped, output([0, 0, 0, 1, 2]), book_lines=(FEN_A, FEN_B))
    status, out = run_footer(tmp_path, capsys, "--rounds", "3")
    assert status == 2
    assert "past the book's 2 lines" in out
    assert "1 duplicate openings" in out
