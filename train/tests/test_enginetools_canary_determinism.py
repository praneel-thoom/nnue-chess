import pytest
from enginetools_samples import FEN_A, FEN_B, PAIR1, PAIR2, game_traffic, output

from enginetools import b2, canary, determinism, pgn


def games(tmp_path, texts):
    path = tmp_path / "g.pgn"
    path.write_text("".join(texts))
    return pgn.read_games(path)


def traffic(hce_eval="HCE", mat_eval="Material", go="go nodes 25000", newgame=True):
    lines = []
    for thread, fen in (("a1", FEN_A), ("a1", FEN_B)):
        for _ in range(2):
            lines += game_traffic(thread, "hce", hce_eval, fen, 2, go=go, newgame=newgame)
            lines += game_traffic(thread, "material", mat_eval, fen, 2, go=go)
    # Each round's second game starts a new game on the same stream: same FEN, shorter move list.
    return "\n".join(lines) + "\n"


def test_canary_passes(tmp_path):
    g = games(tmp_path, PAIR1 + PAIR2)
    assert canary.check(traffic(), g, output([0, 0, 0, 1, 1]), "go nodes 25000", "hce") == []


def test_canary_swapped_options(tmp_path):
    g = games(tmp_path, PAIR1 + PAIR2)
    failures = canary.check(
        traffic("Material", "HCE"), g, output([0, 0, 0, 1, 1]), "go nodes 25000", "hce"
    )
    assert any("hce was sent Evaluator Material" in f for f in failures)


def test_canary_error_reply_and_bad_go(tmp_path):
    g = games(tmp_path, PAIR1 + PAIR2)
    log = traffic(go="go nodes 25000 wtime 1000") + (
        "[Engine] [x] <  0xa1>  hce ---> info string error: setoption: Evaluator is HCE or Material\n"
    )
    failures = canary.check(log, g, output([0, 0, 0, 1, 1]), "go nodes 25000", "hce")
    assert any("info string error" in f for f in failures)
    assert any("search command" in f for f in failures)


def test_canary_missing_ucinewgame(tmp_path):
    g = games(tmp_path, PAIR1 + PAIR2)
    failures = canary.check(
        traffic(newgame=False), g, output([0, 0, 0, 1, 1]), "go nodes 25000", "hce"
    )
    assert any("without ucinewgame" in f for f in failures)


def test_canary_all_pairs_even(tmp_path):
    even = [PAIR1[0], PAIR1[1].replace('"0-1"', '"1-0"').replace(" 0-1", " 1-0")]
    g = games(tmp_path, even)
    lines = []
    for _ in range(2):
        lines += game_traffic("a1", "hce", "HCE", FEN_A, 2)
        lines += game_traffic("a1", "material", "Material", FEN_A, 2)
    failures = canary.check("\n".join(lines), g, output([0, 0, 1, 0, 0]), "go nodes 25000", "hce")
    assert "every pair scored 1-1" in failures


def test_canary_wrong_first_engine(tmp_path):
    g = games(tmp_path, PAIR1 + PAIR2)
    failures = canary.check(
        traffic(), g, output([0, 0, 0, 1, 1], first="material"), "go nodes 25000", "hce"
    )
    assert any("first" in f for f in failures)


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


# Determinism file header (plan 08g item 3): date, command, machine, compiler and flags.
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
