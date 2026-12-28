import pytest
from enginetools_samples import FEN_A, FEN_B, FEN_C, PAIR1, PAIR2, game_traffic, log_line, output

from enginetools import b2, canary, determinism, pgn


def games(tmp_path, texts):
    path = tmp_path / "g.pgn"
    path.write_text("".join(texts))
    return pgn.read_games(path)


OPTIONS = {
    "hce": {"Evaluator": "HCE", "Hash": "16"},
    "material": {"Evaluator": "Material", "Hash": "16"},
}
GO = "go nodes 25000"
# Pair 1 with the second game's result turned round: hce wins one and loses one, a 1-1 pair.
EVEN = [PAIR1[0], PAIR1[1].replace('"0-1"', '"1-0"').replace(" 0-1", " 1-0")]


def traffic(
    hce_eval="HCE",
    mat_eval="Material",
    go=GO,
    newgame=True,
    fens=(FEN_A, FEN_B),
    mat_nodes=700,
    mat_time=1,
):
    lines = []
    for fen in fens:
        for _ in range(2):
            lines += game_traffic("a1", "hce", hce_eval, fen, 2, go=go, newgame=newgame)
            lines += game_traffic(
                "a1", "material", mat_eval, fen, 2, go=go, nodes=mat_nodes, time=mat_time
            )
    # Each round's second game starts a new game on the same stream: same FEN, shorter move list.
    return "\n".join(lines) + "\n"


def check(log, g, ptnml=(0, 0, 0, 1, 1), first="hce", options=OPTIONS):
    return canary.check(log.splitlines(), g, output(list(ptnml), first=first), GO, "hce", options)


def test_canary_passes(tmp_path):
    assert check(traffic(), games(tmp_path, PAIR1 + PAIR2)) == []


def test_canary_swapped_options(tmp_path):
    failures = check(traffic("Material", "HCE"), games(tmp_path, PAIR1 + PAIR2))
    assert "hce was sent Evaluator Material, expected HCE" in failures
    assert "material was sent Evaluator HCE, expected Material" in failures


def test_canary_error_reply_and_bad_go(tmp_path):
    log = traffic(go="go nodes 25000 wtime 1000") + (
        "[Engine] [x] <  0xa1>  hce ---> info string error: setoption: Evaluator is HCE or Material\n"
    )
    failures = check(log, games(tmp_path, PAIR1 + PAIR2))
    assert any("info string error" in f for f in failures)
    assert any("search command" in f for f in failures)


def test_canary_missing_ucinewgame(tmp_path):
    failures = check(traffic(newgame=False), games(tmp_path, PAIR1 + PAIR2))
    assert any("without ucinewgame" in f for f in failures)


def test_canary_accepts_even_pairs_from_engines_that_search_differently(tmp_path):
    # Two close engines can score 1-1 in every pair honestly, and a deterministic run repeats it.
    assert check(traffic(fens=(FEN_A,)), games(tmp_path, EVEN), (0, 0, 1, 0, 0)) == []


@pytest.mark.parametrize("texts, ptnml", [(EVEN, (0, 0, 1, 0, 0)), (PAIR1, (0, 0, 0, 0, 1))])
def test_canary_rejects_engines_that_search_alike(tmp_path, texts, ptnml):
    # An option without effect gives equal replies whatever the score; only the times differ.
    log = traffic(fens=(FEN_A,), mat_nodes=900, mat_time=3)
    assert check(log, games(tmp_path, texts), ptnml) == [
        "hce and material searched all 2 shared positions alike: the options that differ had no effect"
    ]


def test_canary_one_different_reply_is_enough(tmp_path):
    log = traffic(fens=(FEN_A,), mat_nodes=900)
    old = "material ---> info depth 5 score cp 10 nodes 901 "
    assert old in log
    assert check(log.replace(old, old.replace("901", "902")), games(tmp_path, PAIR1)) == []


def test_canary_keeps_parallel_games_apart(tmp_path):
    # At concurrency above 1 the log interleaves games: both engines of one name search at once.
    # Mixing their replies up would show differences between engines that search alike.
    streams = []
    for thread, fen, nodes in (("a1", FEN_A, 900), ("a2", FEN_B, 500)):
        lines = game_traffic(thread, "hce", "HCE", fen, 2, nodes=nodes)
        lines += game_traffic(thread, "material", "Material", fen, 2, nodes=nodes)
        streams.append(lines)
    log = "\n".join(line for pair in zip(*streams, strict=True) for line in pair)
    entries = list(canary.parse_log(log.splitlines()))
    assert canary.compare_searches(entries) == (4, 0)


@pytest.mark.parametrize("change", ["nodes of an early depth", "bestmove"])
def test_canary_compares_every_depth_and_the_bestmove(change):
    def replies(name, nodes, best):
        lines = [log_line("a1", name, "<---", f"position fen {FEN_A}")]
        for depth, count in ((1, nodes), (2, 900)):
            info = f"info depth {depth} score cp 10 nodes {count} time 1 nps 1 pv e2e4"
            lines.append(log_line("a1", name, "--->", info))
        return lines + [log_line("a1", name, "--->", f"bestmove {best}")]

    other = (41, "e2e4") if change != "bestmove" else (40, "d2d4")
    log = replies("hce", 40, "e2e4") + replies("material", *other)
    assert canary.compare_searches(canary.parse_log(log)) == (1, 1)


def test_canary_ignores_a_position_that_was_not_answered(tmp_path):
    # A search cut off by the end of the run is not a difference between the engines.
    lines = traffic(fens=(FEN_A,), mat_nodes=900).splitlines()
    assert lines.pop().endswith("material ---> bestmove e2e4")
    failures = check("\n".join(lines), games(tmp_path, PAIR1))
    assert any("searched all" in f for f in failures)


def test_canary_needs_a_shared_position(tmp_path):
    log = traffic().replace(
        f"material <--- position fen {FEN_A}", f"material <--- position fen {FEN_C}"
    )
    log = log.replace(f"material <--- position fen {FEN_B}", f"material <--- position fen {FEN_C}")
    failures = check(log, games(tmp_path, PAIR1 + PAIR2))
    assert "no position was searched by both engines" in failures


def test_canary_checks_every_option_of_the_config(tmp_path):
    # Neither the switch nor the names are known to the canary; both come from the config.
    options = {n: {**o, "PVS": v} for (n, o), v in zip(OPTIONS.items(), ("true", "false"))}
    g = games(tmp_path, PAIR1 + PAIR2)
    failures = check(traffic(), g, options=options)
    assert "hce was never sent PVS true" in failures
    assert "material was never sent PVS false" in failures

    sent = log_line("a1", "material", "<---", "setoption name PVS value true")
    failures = check(traffic() + sent + "\n", g)
    assert failures == ["material was sent PVS true, which is not in the config"]


def test_canary_rejects_a_swapped_or_wrong_config(tmp_path):
    options = {"hce": OPTIONS["material"], "material": {"Evaluator": "Material", "Hash": "32"}}
    failures = check(traffic(), games(tmp_path, PAIR1 + PAIR2), options=options)
    assert "config gives hce Evaluator Material, expected HCE" in failures
    assert "config gives material Hash 32, expected 16" in failures


def test_canary_rejects_equal_options_and_unreadable_ones(tmp_path):
    g = games(tmp_path, PAIR1 + PAIR2)
    same = {"hce": OPTIONS["hce"], "material": OPTIONS["hce"]}
    assert "the config gives both engines the same options" in check(traffic(), g, options=same)
    sent = log_line("a1", "hce", "<---", "setoption name Null Move value true")
    assert check(traffic() + sent + "\n", g) == [
        "hce was sent an option the canary cannot read: setoption name Null Move value true"
    ]


def test_canary_rejects_an_engine_missing_from_the_log(tmp_path):
    log = "\n".join(game_traffic("a1", "hce", "HCE", FEN_A, 2))
    failures = check(log, games(tmp_path, PAIR1))
    assert "the log names hce, the config hce, material" in failures


def test_canary_wrong_first_engine(tmp_path):
    failures = check(traffic(), games(tmp_path, PAIR1 + PAIR2), first="material")
    assert any("first" in f for f in failures)


def test_canary_command_line(tmp_path, capsys):
    games(tmp_path, EVEN)
    log = tmp_path / "engines.log"
    out = tmp_path / "out.txt"
    out.write_text(output([0, 0, 1, 0, 0]))
    args = ["--log", str(log), "--pgn", str(tmp_path / "g.pgn"), "--output", str(out), "--go", GO]
    args += ["--engine1", "hce", "--options1", "Evaluator=HCE Hash=16"]
    args += ["--engine2", "material", "--options2", "Evaluator=Material Hash=16"]
    log.write_text(traffic(fens=(FEN_A,)))
    assert canary.main(args) == 0
    assert "2 of 2 shared positions searched differently" in capsys.readouterr().out
    log.write_text(traffic(fens=(FEN_A,), mat_nodes=900))
    assert canary.main(args) == 1
    assert "canary FAIL: hce and material searched all 2" in capsys.readouterr().out


def test_determinism_identical_ignores_times(tmp_path):
    a = games(tmp_path, PAIR1 + PAIR2)
    later = [t.replace("0.002s", "0.009s") for t in reversed(PAIR1 + PAIR2)]
    b = games(tmp_path, later)
    lines, failures = determinism.compare([a, b, a])
    assert failures == []
    assert "identical across all runs: 4 of 4" in lines


def test_determinism_detects_difference(tmp_path):
    a = games(tmp_path, PAIR1 + PAIR2)
    b = games(tmp_path, [PAIR1[0].replace("Nf3 {+0.45/5", "Nc3 {+0.45/5"), *PAIR1[1:], *PAIR2])
    _, failures = determinism.compare([a, b])
    assert len(failures) == 1
    c = games(tmp_path, PAIR1)
    _, failures = determinism.compare([a, c])
    assert any("different set" in f for f in failures)


def test_b2_parsers():
    assert b2.parse_info("info depth 7 score cp 22 nodes 250168 time 21 nps 1 pv b1c3") == (
        250168,
        21,
    )
    assert b2.parse_info("info string Hash 16 MiB") is None
    bench = (
        "bench 1/16 depth 7 nodes 250168 score cp 22 bestmove b1c3 fen 8/8/8/8/8/8/8/K6k w - - 0 1"
    )
    assert b2.parse_bench(bench) == [b2.BenchPosition("8/8/8/8/8/8/8/K6k w - - 0 1", 7, 250168)]
    assert b2.nps([(1000, 10), (3000, 30)]) == 100000.0
    med, q1, q3, iqr = b2.summary([1.0, 2.0, 3.0, 4.0, 5.0])
    assert (med, q1, q3, iqr) == (3.0, 2.0, 4.0, 2.0)


def test_b2_refuses_mismatched_build(tmp_path):
    (tmp_path / "engine").write_bytes(b"binary")
    sha = b2.sha256_file(tmp_path / "engine")
    (tmp_path / "BUILD_INFO").write_text(f"commit: abc\nbinary_sha256: {sha}\n")
    assert b2.verify_build(tmp_path, "abc")["binary_sha256"] == sha
    with pytest.raises(SystemExit, match="is not HEAD"):
        b2.verify_build(tmp_path, "def")
    (tmp_path / "engine").write_bytes(b"other binary")
    with pytest.raises(SystemExit, match="differs from BUILD_INFO"):
        b2.verify_build(tmp_path, "abc")
    (tmp_path / "BUILD_INFO").unlink()
    with pytest.raises(SystemExit, match="missing"):
        b2.verify_build(tmp_path, "abc")


# Determinism file header (D-028): date, command, machine, compiler and flags.
RUN_INFO = {
    "commit": "abc",
    "binary sha256": "f" * 64,
    "rounds": "20",
    "concurrency": "4",
    "overrides": "-rounds 20",
    "command": "fastchess ...",
    "compiler": "/usr/bin/c++",
    "compiler version": "Apple clang version 21.0.0",
    "configure": "cmake -DCMAKE_BUILD_TYPE=Release",
    "machine": "sprt/results/2026-12-23-machine.txt; Mac17,9 Apple M5 Pro; macOS 27.0 (26A428)",
}


def run_dirs(tmp_path, changes=({}, {}, {})):
    dirs = []
    for i, change in enumerate(changes, start=1):
        d = tmp_path / f"run{i}"
        d.mkdir()
        (d / "games.pgn").write_text("".join(PAIR1 + PAIR2))
        info = {**RUN_INFO, **change}
        (d / "run-info.txt").write_text(
            "".join(f"{k}: {v}\n" for k, v in info.items() if v is not None)
        )
        dirs.append(str(d))
    return dirs


COMMAND = ["--command", "sprt/run.sh --determinism-compare run1 run2 run3 --record"]


def test_determinism_header_has_spec_fields(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ALLOW_PROTECTED", "1")
    dest = tmp_path / "2026-12-23-determinism.txt"
    assert determinism.main([*run_dirs(tmp_path), *COMMAND, "--record", str(dest)]) == 0
    text = dest.read_text().splitlines()
    assert text[0].startswith("# date: 20")
    assert text[1] == "# command: sprt/run.sh --determinism-compare run1 run2 run3 --record"
    assert text[2] == f"# machine: {RUN_INFO['machine']}"
    assert text[3] == "# compiler: Apple clang version 21.0.0 (/usr/bin/c++)"
    assert text[4] == "# configure: cmake -DCMAKE_BUILD_TYPE=Release"
    assert "#   compiler version: Apple clang version 21.0.0" in text
    assert "#   machine: " + RUN_INFO["machine"] in text
    assert text[-1] == "# result: identical"


@pytest.mark.parametrize(
    "change, message",
    [
        ({"compiler version": None}, "run 2 has no compiler version"),
        ({"machine": None}, "run 2 has no machine"),
        ({"binary sha256": "e" * 64}, "runs differ in binary sha256"),
        ({"configure": "cmake -DCMAKE_BUILD_TYPE=Debug"}, "runs differ in configure"),
    ],
)
def test_determinism_record_refuses_incomplete_or_mixed_runs(
    tmp_path, monkeypatch, change, message
):
    monkeypatch.setenv("ALLOW_PROTECTED", "1")
    dest = tmp_path / "d.txt"
    with pytest.raises(SystemExit, match=message):
        determinism.main([*run_dirs(tmp_path, ({}, change, {})), *COMMAND, "--record", str(dest)])
    assert not dest.exists()


def test_determinism_record_needs_the_command(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_PROTECTED", "1")
    with pytest.raises(SystemExit, match="--record needs --command"):
        determinism.main([*run_dirs(tmp_path), "--record", str(tmp_path / "d.txt")])


def test_determinism_without_record_prints_missing(tmp_path, capsys):
    status = determinism.main(run_dirs(tmp_path, ({"compiler": None}, {}, {})))
    out = capsys.readouterr().out
    assert status == 0
    assert "#   compiler: (missing)" in out
