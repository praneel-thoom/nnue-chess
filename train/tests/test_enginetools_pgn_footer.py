import tracemalloc

import pytest
from enginetools_samples import (
    FEN_A,
    FEN_B,
    FEN_C,
    PAIR1,
    PAIR2,
    UNFINISHED,
    game,
    log_line,
    option_log,
    output,
    runner_lines,
)

from enginetools import footer, pgn
from enginetools.llr import Penta


def write(
    tmp_path,
    games,
    out_text,
    book_lines=(FEN_A, FEN_B, FEN_C),
    runner=None,
    log=None,
):
    """The run directory files. By default the runner output starts with a Started and a Finished
    line for every PGN game, and the engine log holds both engines' uci replies and options."""
    (tmp_path / "games.pgn").write_text("".join(games))
    (tmp_path / "out.txt").write_text(
        (runner_lines(games) if runner is None else runner) + out_text
    )
    (tmp_path / "engines.log").write_text(option_log(len(games)) if log is None else log)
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
    assert "complete games whose pair is incomplete, not counted: 1" in out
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


SPRT = ("--sprt", "elo0=0 elo1=10 alpha=0.05 beta=0.05", "--pairs-max", "100")
PAIR3 = [
    game(3, "hce", "material", "1-0", FEN_C, "1... e5 {+0.10/5 0.002s}"),
    game(3, "material", "hce", "0-1", FEN_C, "1... e5 {+0.10/5 0.002s}"),
]


def test_footer_lists_games_started_but_not_finished(tmp_path, capsys):
    # Games 1 to 6 started; game 5 was running at the stop, so it has no Finished line and is not
    # in the PGN (fastchess writes neither for a game cut by the stop). Game 6 finished without it.
    games = PAIR1 + PAIR2 + PAIR3[1:]
    runner = runner_lines(games, started_only=[(5, "hce", "material")])
    write(tmp_path, games, output([0, 0, 0, 1, 1], llr="0.06"), runner=runner)
    status, out = run_footer(tmp_path, capsys, *SPRT)
    assert status == 0, out
    assert "# footer games started but not finished at the stop (not in the PGN): 1\n" in out
    assert "# footer   game 5 (hce vs material), round 3\n" in out
    assert "# footer complete games whose pair is incomplete, not counted: 1\n" in out
    assert "# footer   round 3 material-hce: 0-1 (normal)\n" in out
    assert "# footer Finished game lines equal games in PGN: yes (5)\n" in out


def test_footer_fixed_rounds_aborts_on_a_game_started_but_not_finished(tmp_path, capsys):
    runner = runner_lines(PAIR1 + PAIR2, started_only=[(5, "hce", "material")])
    write(tmp_path, PAIR1 + PAIR2, output([0, 0, 0, 1, 1]), runner=runner)
    status, out = run_footer(tmp_path, capsys, "--rounds", "2")
    assert status == 2
    assert "abort reason: fixed rounds 2: games started but not finished: [5]" in out


def test_footer_finished_count_must_equal_pgn_games(tmp_path, capsys):
    runner = runner_lines(PAIR1 + PAIR2 + PAIR3[:1])
    write(tmp_path, PAIR1 + PAIR2, output([0, 0, 0, 1, 1]), runner=runner)
    status, out = run_footer(tmp_path, capsys, "--rounds", "2")
    assert status == 2
    assert "# footer Finished game lines equal games in PGN: NO (5 Finished, 4 in PGN)\n" in out


def test_footer_prints_zero_counts(tmp_path, capsys):
    write(tmp_path, PAIR1 + PAIR2, output([0, 0, 0, 1, 1]))
    status, out = run_footer(tmp_path, capsys, "--rounds", "2")
    assert status == 0, out
    for line in (
        "time forfeits: 0",
        "illegal moves: 0",
        "abandoned (disconnect or stall; fastchess counts crashes here): 0",
        "unterminated in the PGN: 0",
    ):
        assert f"# footer {line}\n" in out


def test_footer_names_each_bad_game(tmp_path, capsys):
    games = [
        game(1, "hce", "material", "0-1", FEN_A, "1... Nc6", "time forfeit"),
        game(1, "material", "hce", "1-0", FEN_A, "1... d5", "illegal move"),
        game(2, "hce", "material", "0-1", FEN_B, "2. Nf3", "abandoned"),
        PAIR2[1],
    ]
    write(tmp_path, games, output([1, 0, 0, 0, 1]))
    status, out = run_footer(tmp_path, capsys, "--rounds", "2")
    assert status == 2
    assert "# footer time forfeits: 1\n# footer   game 1 (round 1, hce vs material)" in out
    assert "# footer illegal moves: 1\n# footer   game 2 (round 1, material vs hce)" in out
    assert (
        "# footer abandoned (disconnect or stall; fastchess counts crashes here): 1\n"
        "# footer   game 3 (round 2, hce vs material): abandoned, White mates\n"
    ) in out


def test_footer_names_a_game_stopped_with_no_recover_option(tmp_path, capsys):
    # A stall or disconnect with no recover option stops fastchess: the game gets a Finished line
    # but is not written to the PGN, so only the runner output names it.
    games = PAIR1 + PAIR2[:1]
    runner = runner_lines(games + PAIR2[1:]) + (
        "Game 4 stalled / disconnected and no recover option set for engine, stopping tournament.\n"
    )
    write(tmp_path, games, output([0, 0, 0, 0, 1]), runner=runner)
    status, out = run_footer(tmp_path, capsys, "--rounds", "2")
    assert status == 2
    assert (
        "# footer abandoned (disconnect or stall; fastchess counts crashes here): 1\n"
        "# footer   game 4 (round 2, material vs hce): not in the PGN, stalled or disconnected "
        "with no recover option\n"
    ) in out
    assert "abort reason: abandoned games the stop does not explain: [4]" in out


def test_footer_reports_options_sent_and_threads(tmp_path, capsys):
    log = option_log(4, extra_sent=[("hce", "setoption name Threads value 2")])
    write(tmp_path, PAIR1 + PAIR2, output([0, 0, 0, 1, 1]), log=log)
    status, out = run_footer(tmp_path, capsys, "--rounds", "2")
    assert (
        "# footer options sent (engine log): hce: setoption name Evaluator value HCE x4, "
        "setoption name Hash value 16 x4, setoption name Threads value 2 x1; "
        "material: setoption name Evaluator value Material x4, setoption name Hash value 16 x4\n"
    ) in out
    assert "# footer Threads sent: 1\n" in out
    assert (
        "# footer uci options (engine log): hce: option name Hash type spin default 16 min 1 "
        "max 1024 | option name Evaluator type combo default HCE var HCE var Material; material:"
    ) in out
    assert status == 0, out


def test_footer_threads_none(tmp_path, capsys):
    write(tmp_path, PAIR1 + PAIR2, output([0, 0, 0, 1, 1]))
    status, out = run_footer(tmp_path, capsys, "--rounds", "2")
    assert status == 0, out
    assert "# footer Threads sent: none\n" in out


def test_footer_aborts_without_the_thread_proof(tmp_path, capsys):
    write(tmp_path, PAIR1 + PAIR2, output([0, 0, 0, 1, 1]), log=option_log(4, with_setoption=False))
    status, out = run_footer(tmp_path, capsys, "--rounds", "2")
    assert status == 2
    assert "abort reason: thread proof missing: no setoption sent to hce, material" in out

    write(tmp_path, PAIR1 + PAIR2, output([0, 0, 0, 1, 1]), log="")
    status, out = run_footer(tmp_path, capsys, "--rounds", "2")
    assert status == 2
    assert "abort reason: thread proof missing: no engine traffic in the log" in out


def stored_results(tmp_path, capsys):
    """A stored results file whose footer hashed the run directory as it is now."""
    _, out = run_footer(tmp_path, capsys, "--rounds", "2")
    original = tmp_path / "2026-12-23-test.txt"
    original.write_text("# header\n" + out)
    return original


def test_recheck_record_writes_header_and_footer(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("ALLOW_PROTECTED", "1")
    write(tmp_path, PAIR1 + PAIR2, output([0, 0, 0, 1, 1]))
    original = stored_results(tmp_path, capsys)
    dest = tmp_path / "2026-12-23-test-recheck.txt"
    extra = ("--rounds", "2", "--record", str(dest), "--original", str(original))
    status, out = run_footer(tmp_path, capsys, *extra)
    assert status == 0, out
    text = dest.read_text()
    assert text.startswith("# Recheck of 2026-12-23-test.txt with the current footer\n")
    assert "# PGN and engine log SHA-256 equal the original footer's: yes\n" in text
    assert "# footer Threads sent: none\n" in text
    run_footer(tmp_path, capsys, *extra)
    assert (tmp_path / "2026-12-23-test-recheck-2.txt").exists()


def test_recheck_record_refuses_changed_files(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("ALLOW_PROTECTED", "1")
    write(tmp_path, PAIR1 + PAIR2, output([0, 0, 0, 1, 1]))
    original = stored_results(tmp_path, capsys)
    with open(tmp_path / "games.pgn", "a") as handle:
        handle.write("\n")
    dest = tmp_path / "recheck.txt"
    with pytest.raises(SystemExit, match="PGN SHA-256 .* differs from 2026-12-23-test.txt's"):
        run_footer(
            tmp_path, capsys, "--rounds", "2", "--record", str(dest), "--original", str(original)
        )
    assert not dest.exists()


def test_recheck_record_refuses_without_thread_proof(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("ALLOW_PROTECTED", "1")
    write(tmp_path, PAIR1 + PAIR2, output([0, 0, 0, 1, 1]), log=option_log(4, with_setoption=False))
    original = stored_results(tmp_path, capsys)
    dest = tmp_path / "recheck.txt"
    with pytest.raises(SystemExit, match="not recording a recheck without the thread proof"):
        run_footer(
            tmp_path, capsys, "--rounds", "2", "--record", str(dest), "--original", str(original)
        )
    assert not dest.exists()


def test_recheck_record_needs_allow_protected(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("ALLOW_PROTECTED", raising=False)
    write(tmp_path, PAIR1 + PAIR2, output([0, 0, 0, 1, 1]))
    dest = tmp_path / "recheck.txt"
    with pytest.raises(SystemExit, match="needs ALLOW_PROTECTED=1"):
        run_footer(tmp_path, capsys, "--rounds", "2", "--record", str(dest), "--original", "x")
    assert not dest.exists()


def test_footer_aborts_on_a_log_with_one_engine(tmp_path, capsys):
    # The per-engine rules only see engines present in the log, so a log naming one engine passes
    # them; this rule is what catches it.
    write(tmp_path, PAIR1 + PAIR2, output([0, 0, 0, 1, 1]), log=option_log(4, names=("hce",)))
    status, out = run_footer(tmp_path, capsys, "--rounds", "2")
    assert status == 2
    assert "abort reason: thread proof missing: engine log names 1 engine(s), expected 2" in out


def test_footer_aborts_when_an_engine_lists_no_options(tmp_path, capsys):
    # Options were sent to both engines, so only the missing option list can trip the abort.
    log = option_log(4, without_options=("material",))
    write(tmp_path, PAIR1 + PAIR2, output([0, 0, 0, 1, 1]), log=log)
    status, out = run_footer(tmp_path, capsys, "--rounds", "2")
    assert status == 2
    assert "abort reason: thread proof missing: no uci option replies from material" in out
    assert "material: none" in out


def test_footer_streams_the_engine_log(tmp_path, capsys):
    # The log grows with the number of games, so the footer's memory must not grow with the log. The option evidence sits at both ends, so all of it has to be read.
    info = log_line("b1", "hce", "--->", "info depth 5 score cp 10 nodes 900 time 1 nps 1 pv e2e4")
    threads = log_line("b2", "material", "<---", "setoption name Threads value 2")
    log = option_log(4) + (info + "\n") * 120_000 + threads + "\n"
    write(tmp_path, PAIR1 + PAIR2, output([0, 0, 0, 1, 1]), log=log)
    size = len(log)
    del log
    tracemalloc.start()
    try:
        status, out = run_footer(tmp_path, capsys, "--rounds", "2")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert status == 0, out
    assert "# footer Threads sent: 1\n" in out
    # The hash reads blocks of 1 MiB, a fixed cost; loading the log would need its full size.
    assert size > 12_000_000
    assert peak < size / 4
