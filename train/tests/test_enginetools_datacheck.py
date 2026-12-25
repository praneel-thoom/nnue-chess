"""Tests for enginetools.datacheck: journal and replay parsing, game index rebuild, manifest, quiet
moves, UCI score parsing, and end to end on a small run made by the engine (skipped when no engine
binary is built)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from data import format as fmt
from enginetools import datacheck
from enginetools.common import REPO

JOURNAL = """datagen journal 2
shard 1
shard_bytes 96
next_game 9
first_game 5
last_game 8
finished 0 128 0 4
games finished 7
games move-cap 1
games opening-rejected 1
termination checkmate 3
termination stalemate 0
termination fifty-moves 1
termination repetition 2
termination insufficient-material 1
termination win-adjudication 0
termination move-cap 0
positions 500
fallbacks 3
fallback_max_nodes 15404
verdict kept 7
verdict in-check 10
verdict noisy-best-move 20
verdict mate-score 1
verdict early-ply 30
verdict no-depth 0
verdict occurred-before 2
records 7
end
"""


def test_parse_journal():
    journal = datacheck.parse_journal(JOURNAL)
    assert journal.shard == 1
    assert journal.shard_bytes == 96
    assert journal.next_game == 9
    assert journal.first_game == 5
    assert journal.last_game == 8
    assert journal.finished == [datacheck.ShardSummary(0, 128, 0, 4)]
    assert journal.records == 7


def test_parse_journal_refuses_version_one():
    with pytest.raises(ValueError, match="version 1"):
        datacheck.parse_journal(JOURNAL.replace("datagen journal 2", "datagen journal 1"))


def test_parse_journal_without_games_in_the_current_shard():
    text = JOURNAL.replace("first_game 5", "first_game -").replace("last_game 8", "last_game -")
    journal = datacheck.parse_journal(text)
    assert journal.first_game is None
    assert journal.last_game is None


@pytest.mark.parametrize("cut", ["end\n", "records 7\n"])
def test_parse_journal_refuses_incomplete_text(cut):
    with pytest.raises(ValueError):
        datacheck.parse_journal(JOURNAL.replace(cut, ""))


def record(game_id: int) -> bytes:
    fen = "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
    return fmt.encode(fen, 10, 1, game_id)


def test_game_spans_follow_the_ids_and_wrap():
    shards = [
        record(65534) * 2 + record(65535) + record(1),  # wraps from 65535 to 1 (65537)
        record(3) * 3,  # 65539
    ]
    spans = datacheck.game_spans([65534, 65539], shards)
    assert spans == [
        datacheck.GameSpan(65534, 0, 0, 2),
        datacheck.GameSpan(65535, 0, 2, 1),
        datacheck.GameSpan(65537, 0, 3, 1),
        datacheck.GameSpan(65539, 1, 0, 3),
    ]


REPLAY = """game 3 status finished end checkmate result 2 plies 5 records 1
ply 0 e2e4 random score 0 depth 0 verdict early-ply fallback 0
ply 1 e7e5 random score 0 depth 0 verdict early-ply fallback 0
ply 2 g1f3 searched score 31 depth 3 verdict kept fallback 0
record {hex}
ply 3 b8c6 searched score -12 depth 3 verdict occurred-before fallback 0
ply 4 f1c4 searched score 0 depth 0 verdict no-depth fallback 5151
"""


def test_parse_replay():
    data = record(3)
    replay = datacheck.parse_replay(REPLAY.format(hex=data.hex()))
    assert replay.index == 3
    assert replay.status == "finished"
    assert replay.result == 2
    assert [p.move for p in replay.plies] == ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"]
    assert replay.plies[2] == datacheck.Ply(2, "g1f3", False, 31, 3, "kept", data, 0)
    assert replay.plies[3].record is None
    assert replay.plies[4] == datacheck.Ply(4, "f1c4", False, 0, 0, "no-depth", None, 5151)
    assert replay.records() == [data]
    assert replay.kept_plies() == [2]


def test_parse_replay_refuses_a_record_without_a_kept_ply():
    text = REPLAY.format(hex=record(3).hex()).replace("verdict kept", "verdict early-ply")
    with pytest.raises(ValueError):
        datacheck.parse_replay(text)


def small_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "shard-0000.bin").write_bytes(record(0) * 2 + record(1))
    (run / "shard-0001.bin").write_bytes(record(4))
    journal = datacheck.parse_journal(
        "datagen journal 2\nshard 1\nshard_bytes 32\nnext_game 5\nfirst_game 4\nlast_game 4\n"
        "finished 0 96 0 1\n" + JOURNAL.split("last_game 8\nfinished 0 128 0 4\n")[1]
    )
    spans = datacheck.game_spans(
        datacheck.shard_first_games(journal), datacheck.read_shards(run, journal)
    )
    return run, journal, spans


def test_manifest_round_trip_and_flipped_byte(tmp_path):
    run, journal, spans = small_run(tmp_path)
    text = datacheck.manifest_text(run, journal, spans)
    lines = text.splitlines()
    assert lines[0].startswith("shard-0000.bin sha256 ")
    assert lines[0].endswith(" records 3 games 2 first 0 last 1")
    assert lines[1].endswith(" records 1 games 1 first 4 last 4")
    assert datacheck.manifest_problems(text, text) == []

    data = bytearray((run / "shard-0000.bin").read_bytes())
    data[40] ^= 0x01
    (run / "shard-0000.bin").write_bytes(bytes(data))
    problems = datacheck.manifest_problems(datacheck.manifest_text(run, journal, spans), text)
    assert len(problems) == 1
    assert problems[0].startswith("shard-0000.bin sha256 ")


def test_manifest_compares_every_field_and_every_shard(tmp_path):
    run, journal, spans = small_run(tmp_path)
    text = datacheck.manifest_text(run, journal, spans)
    first, second = text.splitlines()
    assert datacheck.manifest_problems(text, first + "\n") == [
        "shard-0001.bin is missing from the manifest"
    ]
    extra = text + second.replace("shard-0001", "shard-0002") + "\n"
    assert datacheck.manifest_problems(text, extra) == [
        "shard-0002.bin is in the manifest but not in the run"
    ]
    counts = text.replace(" records 3 games 2", " records 4 games 2")
    assert datacheck.manifest_problems(text, counts) == [
        "shard-0000.bin records 3, the manifest records 4"
    ]
    assert datacheck.manifest_problems(text, first + "\nshard-0001.bin sha256\n") == [
        "malformed line 'shard-0001.bin sha256'",
        "shard-0001.bin is missing from the manifest",
    ]


def test_game_spans_refuse_records_without_a_first_game():
    with pytest.raises(ValueError, match="names no game"):
        datacheck.game_spans([None], [record(0)])


# Check 5 against a fake engine that records what it is sent.

AFTER_E4_E5 = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
AFTER_E4_D5 = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"


class FakeEngine:
    def __init__(
        self, best: str, score: int, refuse_position: bool = False, refuse_go: bool = False
    ):
        self.best, self.score, self.refuse_position = best, score, refuse_position
        self.refuse_go = refuse_go
        self.sent: list[str] = []

    def send(self, line: str) -> None:
        self.sent.append(line)

    def until(self, prefix: str) -> list[str]:
        if prefix == "readyok" and self.refuse_position and self.sent[-2].startswith("position"):
            return ["info string error: illegal move", "readyok"]
        if prefix == "bestmove" and self.refuse_go:
            return ["info string error: go: nodes needs a number", "bestmove 0000"]
        if prefix == "bestmove":
            return [
                f"info depth 3 score cp {self.score} nodes 9 pv {self.best}",
                f"bestmove {self.best}",
            ]
        return [prefix]


def sample_case(fen: str, moves: list[str], score: int):
    data = fmt.encode(fen, score, 1, 7)
    plies = [datacheck.Ply(i, m, i < 2, 0, 0, "early-ply", None) for i, m in enumerate(moves[:-1])]
    plies.append(datacheck.Ply(len(plies), moves[-1], False, score, 3, "kept", data))
    game = datacheck.Replay(7, "finished", 1, plies)
    spans = [datacheck.GameSpan(7, 0, 0, 1)]
    options = {"hash_mb": 1, "evaluator": "hce", "depth": 64, "nodes": 200}
    return game, data, spans, options


def run_sample(engine, fen, moves, score, stored=None):
    game, data, spans, options = sample_case(fen, moves, score)
    shards = [stored if stored is not None else data]
    return datacheck.engine_sample(engine, options, shards, spans, [0], lambda g: game)


def test_sample_searches_from_the_start_position_with_the_game_moves():
    engine = FakeEngine("g1f3", 31)
    assert run_sample(engine, AFTER_E4_E5, ["e2e4", "e7e5", "g1f3"], 31) == []
    assert "position startpos moves e2e4 e7e5" in engine.sent
    assert not any(line.startswith("position fen") for line in engine.sent)
    assert engine.sent.index("ucinewgame") < engine.sent.index("position startpos moves e2e4 e7e5")
    assert "go depth 64 nodes 200" in engine.sent


def test_sample_of_a_run_without_a_node_limit_sends_depth_only():
    # datagen takes the largest u64 as "no node limit"; UCI go reads nodes as a signed 64-bit value
    # and refuses it, so the check sends the depth alone, which leaves the same default limit.
    engine = FakeEngine("g1f3", 31)
    game, data, spans, options = sample_case(AFTER_E4_E5, ["e2e4", "e7e5", "g1f3"], 31)
    for nodes in (2**64 - 1, 2**63):
        engine.sent.clear()
        options = dict(options, depth=3, nodes=nodes)
        assert datacheck.engine_sample(engine, options, [data], spans, [0], lambda g: game) == []
        assert "go depth 3" in engine.sent
        assert not any("nodes" in line for line in engine.sent)
    engine.sent.clear()
    options = dict(options, nodes=2**63 - 1)
    assert datacheck.engine_sample(engine, options, [data], spans, [0], lambda g: game) == []
    assert f"go depth 3 nodes {2**63 - 1}" in engine.sent


def test_sample_reports_the_engine_refusing_the_search():
    engine = FakeEngine("g1f3", 31, refuse_go=True)
    problems = run_sample(engine, AFTER_E4_E5, ["e2e4", "e7e5", "g1f3"], 31)
    refusal = "info string error: go: nodes needs a number"
    assert problems == [f"record 0 (game 7, ply 2): engine refused the search: {refusal}"]


def test_sample_reports_a_best_move_the_game_did_not_play():
    problems = run_sample(FakeEngine("b1c3", 31), AFTER_E4_E5, ["e2e4", "e7e5", "g1f3"], 31)
    assert problems == ["record 0 (game 7, ply 2): best move b1c3, the game played g1f3"]


def test_sample_reports_a_capture():
    problems = run_sample(FakeEngine("e4d5", 0), AFTER_E4_D5, ["e2e4", "d7d5", "e4d5"], 0)
    assert problems == ["record 0 (game 7, ply 2): best move e4d5 is a capture or a promotion"]


def test_sample_reports_a_refused_position():
    engine = FakeEngine("g1f3", 31, refuse_position=True)
    problems = run_sample(engine, AFTER_E4_E5, ["e2e4", "e7e5", "g1f3"], 31)
    assert len(problems) == 1 and "engine refused the position" in problems[0]
    assert not any(line.startswith("go ") for line in engine.sent)


def test_sample_reports_a_record_the_game_does_not_replay_to():
    other = fmt.encode(AFTER_E4_D5, 31, 1, 7)
    engine = FakeEngine("g1f3", 31)
    problems = run_sample(engine, AFTER_E4_E5, ["e2e4", "e7e5", "g1f3"], 31, stored=other)
    assert problems == ["record 0: game 7 does not replay to this position"]
    assert not any(line.startswith("go ") for line in engine.sent)


def test_sample_reports_a_score_one_off():
    _, data, _, _ = sample_case(AFTER_E4_E5, ["e2e4", "e7e5", "g1f3"], 32)
    problems = run_sample(FakeEngine("g1f3", 31), AFTER_E4_E5, ["e2e4", "e7e5", "g1f3"], 31, data)
    assert problems == ["record 0 (game 7, ply 2): stored score 32, the engine searched 31"]


@pytest.mark.parametrize(
    "fen, move, quiet",
    [
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "e2e4", True),
        ("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", "e4d5", False),
        ("rnbqkbnr/ppp2ppp/4p3/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3", "e5d6", False),
        ("8/4P3/8/8/8/8/k7/4K3 w - - 0 1", "e7e8q", False),
        ("8/4P3/8/8/8/8/k7/4K3 w - - 0 1", "e7e8n", False),
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1", True),
        ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8c8", True),
    ],
)
def test_is_quiet_move(fen, move, quiet):
    assert datacheck.is_quiet_move(fen, move) is quiet


def test_last_score():
    lines = [
        "info depth 1 score cp 25 nodes 34 time 0 nps 34000 pv b1c3",
        "info depth 2 score cp -7 nodes 254 time 0 nps 254000 pv b1c3",
        "bestmove b1c3",
    ]
    assert datacheck.last_score(lines) == ("cp", -7)
    assert datacheck.last_score(["info depth 3 score mate 2 nodes 9 pv a1a8", "bestmove a1a8"]) == (
        "mate",
        2,
    )
    assert datacheck.last_score(["bestmove a1a8"]) is None


def test_white_score():
    assert datacheck.white_score("8/8/8/8/8/8/k7/4K3 w - - 0 1", 30) == 30
    assert datacheck.white_score("8/8/8/8/8/8/k7/4K3 b - - 0 1", 30) == -30


# End to end, on a run the engine makes. Needs a built engine (build/engine, or NNUE_ENGINE).

ENGINE = Path(os.environ.get("NNUE_ENGINE", REPO / "build" / "engine"))
needs_engine = pytest.mark.skipif(not ENGINE.exists(), reason=f"no engine binary at {ENGINE}")

DATAGEN_ARGS = [
    "--seed", "20261224", "--games", "6", "--threads", "2", "--nodes", "200", "--depth", "64",
    "--random-plies", "8", "--balance-bound", "300", "--opening-attempts", "10",
    "--max-fullmove", "254", "--win-score", "1000", "--win-plies", "4", "--win-enforce", "0",
    "--min-ply", "8", "--hash", "1", "--shard-records", "60", "--journal-games", "2",
    "--journal-seconds", "60", "--disk-floor-mb", "1",
]  # fmt: skip


@pytest.fixture(scope="module")
def generated_run(tmp_path_factory):
    base = tmp_path_factory.mktemp("datacheck")
    info = base / "BUILD_INFO"
    info.write_text(
        "commit: test\nconfigure: test\ncompiler: test\ncompiler_version: test\n"
        f"binary_sha256: {'a' * 64}\n"
    )
    run = base / "run"
    subprocess.run(
        [str(ENGINE), "datagen", "--dir", str(run), *DATAGEN_ARGS, "--build-info", str(info)],
        check=True,
        capture_output=True,
    )
    return run


def check(run: Path, *extra: str, capsys) -> tuple[int, str]:
    status = datacheck.main([str(run), "--engine", str(ENGINE), "--seed", "1", *extra])
    return status, capsys.readouterr().out


@needs_engine
def test_generated_run_passes_and_writes_a_manifest(generated_run, tmp_path, capsys):
    run = tmp_path / "run"
    shutil.copytree(generated_run, run)
    status, out = check(run, "--samples", "8", "--replays", "3", "--write-manifest", capsys=capsys)
    assert status == 0, out
    assert "datacheck.py: pass" in out
    assert (run / "manifest.txt").exists()
    status, out = check(run, "--samples", "2", "--replays", "1", capsys=capsys)
    assert status == 0, out
    assert "manifest: pass" in out


@needs_engine
def test_every_record_passes_the_engine_sample_check(generated_run, capsys):
    total = sum(p.stat().st_size for p in generated_run.glob("shard-*.bin")) // fmt.RECORD_BYTES
    records = ",".join(str(i) for i in range(total))
    status, out = check(generated_run, "--records", records, "--replays", "0", capsys=capsys)
    assert status == 0, out
    assert f"engine sample: pass ({total} records)" in out


@needs_engine
def test_flipped_byte_is_a_sha256_mismatch(generated_run, tmp_path, capsys):
    run = tmp_path / "run"
    shutil.copytree(generated_run, run)
    assert check(run, "--samples", "1", "--replays", "0", "--write-manifest", capsys=capsys)[0] == 0
    data = bytearray((run / "shard-0000.bin").read_bytes())
    data[100] ^= 0x10
    (run / "shard-0000.bin").write_bytes(bytes(data))
    status, out = check(run, "--samples", "1", "--replays", "0", capsys=capsys)
    assert status == 1
    assert "FAIL manifest: shard-0000.bin sha256" in out


@needs_engine
def test_injected_record_in_check_fails_check_2(generated_run, tmp_path, capsys):
    run = tmp_path / "run"
    shutil.copytree(generated_run, run)
    data = bytearray((run / "shard-0000.bin").read_bytes())
    old = fmt.decode(bytes(data[0:32]))
    data[0:32] = fmt.encode("4k3/8/8/8/8/8/4Q3/4K3 b - - 0 9", 0, old.result, old.game_id)
    (run / "shard-0000.bin").write_bytes(bytes(data))
    status, out = check(run, "--samples", "1", "--replays", "0", capsys=capsys)
    assert status == 1
    assert "FAIL engine datacheck:" in out and "in check" in out


@needs_engine
def test_score_changed_by_one_is_reported_by_the_engine_sample_check(
    generated_run, tmp_path, capsys
):
    run = tmp_path / "run"
    shutil.copytree(generated_run, run)
    data = bytearray((run / "shard-0000.bin").read_bytes())
    index = 5
    old = fmt.decode(bytes(data[index * 32 : index * 32 + 32]))
    data[index * 32 : index * 32 + 32] = fmt.encode(old.fen, old.score + 1, old.result, old.game_id)
    (run / "shard-0000.bin").write_bytes(bytes(data))
    status, out = check(run, "--records", f"4,{index},6", "--replays", "0", capsys=capsys)
    assert status == 1
    assert f"FAIL engine sample: record {index} " in out
    assert "FAIL engine sample: record 4 " not in out
    assert "FAIL engine sample: record 6 " not in out


@needs_engine
def test_changed_record_fails_the_replay_check(generated_run, tmp_path, capsys):
    run = tmp_path / "run"
    shutil.copytree(generated_run, run)
    data = bytearray((run / "shard-0000.bin").read_bytes())
    old = fmt.decode(bytes(data[0:32]))
    data[0:32] = fmt.encode(old.fen, old.score + 1, old.result, old.game_id)
    (run / "shard-0000.bin").write_bytes(bytes(data))
    status, out = check(run, "--samples", "0", "--replays", "0", capsys=capsys)
    assert status == 1
    assert f"FAIL replay: game {old.game_id} " in out


@needs_engine
def test_manifest_is_not_written_when_a_later_check_fails(generated_run, tmp_path, capsys):
    run = tmp_path / "run"
    shutil.copytree(generated_run, run)
    data = bytearray((run / "shard-0000.bin").read_bytes())
    old = fmt.decode(bytes(data[160:192]))
    data[160:192] = fmt.encode(old.fen, old.score + 1, old.result, old.game_id)
    (run / "shard-0000.bin").write_bytes(bytes(data))
    status, out = check(run, "--records", "5", "--replays", "0", "--write-manifest", capsys=capsys)
    assert status == 1
    assert "manifest: not written, a check failed" in out
    assert not (run / "manifest.txt").exists()


@needs_engine
def test_replay_statistics_and_all_replays(generated_run, capsys):
    status, out = check(generated_run, "--samples", "0", "--replays", "all", capsys=capsys)
    assert status == 0, out
    assert "replayed_games 6" in out
    assert "replay: pass (6 games)" in out
    assert "replayed_searched_depth_" in out


@pytest.fixture(scope="module")
def capped_run(tmp_path_factory):
    """A run whose cap of 12 full moves drops most games, so some games write no record."""
    base = tmp_path_factory.mktemp("datacheck-capped")
    info = base / "BUILD_INFO"
    info.write_text(
        "commit: test\nconfigure: test\ncompiler: test\ncompiler_version: test\n"
        f"binary_sha256: {'a' * 64}\n"
    )
    run = base / "run"
    args = list(DATAGEN_ARGS)
    args[args.index("--max-fullmove") + 1] = "12"
    subprocess.run(
        [str(ENGINE), "datagen", "--dir", str(run), *args, "--build-info", str(info)],
        check=True,
        capture_output=True,
    )
    return run


@needs_engine
def test_a_fixed_depth_run_without_a_node_limit_passes_the_engine_sample(tmp_path, capsys):
    info = tmp_path / "BUILD_INFO"
    info.write_text(
        "commit: test\nconfigure: test\ncompiler: test\ncompiler_version: test\n"
        f"binary_sha256: {'a' * 64}\n"
    )
    args = list(DATAGEN_ARGS)
    args[args.index("--nodes") + 1] = str(2**64 - 1)
    args[args.index("--depth") + 1] = "2"
    run = tmp_path / "run"
    subprocess.run(
        [str(ENGINE), "datagen", "--dir", str(run), *args, "--build-info", str(info)],
        check=True,
        capture_output=True,
    )
    status, out = check(run, "--samples", "8", "--replays", "2", capsys=capsys)
    assert status == 0, out
    assert "engine sample: pass (8 records)" in out


@needs_engine
def test_all_replays_cover_games_without_records_and_are_saved(capped_run, tmp_path, capsys):
    journal = datacheck.parse_journal((capped_run / "journal").read_text())
    spans = datacheck.game_spans(
        datacheck.shard_first_games(journal), datacheck.read_shards(capped_run, journal)
    )
    with_records = {s.game for s in spans}
    # The case this test is for: some game played wrote no record.
    assert len(with_records) < journal.next_game
    saved = tmp_path / "replays"
    status, out = check(
        capped_run, "--samples", "0", "--replays", "all", "--save-replays", str(saved),
        capsys=capsys,
    )  # fmt: skip
    assert status == 0, out
    assert f"replay: pass ({journal.next_game} games)" in out
    names = sorted(p.name for p in saved.iterdir())
    assert names == [datacheck.saved_replay_name(g) for g in range(journal.next_game)]
    capped = [datacheck.parse_replay((saved / n).read_text()) for n in names]
    assert any(r.status == "move-cap" and r.end == "move-cap" and not r.records() for r in capped)


@needs_engine
def test_save_replays_refuses_an_existing_directory(generated_run, tmp_path):
    with pytest.raises(SystemExit):
        datacheck.main(
            [str(generated_run), "--engine", str(ENGINE), "--save-replays", str(tmp_path)]
        )


@needs_engine
def test_datapilot_passes_on_the_saved_replays_of_a_run(capped_run, tmp_path, capsys):
    from enginetools import datapilot

    saved = tmp_path / "replays"
    output = tmp_path / "datacheck.txt"
    status, out = check(
        capped_run, "--samples", "0", "--replays", "all", "--save-replays", str(saved),
        capsys=capsys,
    )  # fmt: skip
    assert status == 0, out
    output.write_text(out)
    status = datapilot.main([str(capped_run), "--replays", str(saved), "--datacheck", str(output)])
    pilot = capsys.readouterr().out
    assert status == 0, pilot
    counts = datapilot.parse_counts((capped_run / "journal").read_text())
    assert f"games_move-cap {counts['games_move-cap']} " in pilot
    assert f"journal_fallbacks {counts['fallbacks']}\n" in pilot
    assert f"journal_fallback_max_nodes {counts['fallback_max_nodes']}\n" in pilot
    assert "duplicate_keys_within_shards " in pilot
    assert pilot.endswith("datapilot: pass\n")


def test_missing_engine_is_a_failure_not_a_traceback(tmp_path, capsys):
    status = datacheck.main([str(tmp_path), "--engine", str(tmp_path / "no-engine")])
    out = capsys.readouterr().out
    assert status == 1
    assert "FAIL engine: no engine binary" in out


def test_sample_refuses_an_unknown_evaluator():
    game, data, spans, options = sample_case(AFTER_E4_E5, ["e2e4", "e7e5", "g1f3"], 31)
    options["evaluator"] = "nnue"
    engine = FakeEngine("g1f3", 31)
    problems = datacheck.engine_sample(engine, options, [data], spans, [0], lambda g: game)
    assert problems == ["run.json names an unknown evaluator 'nnue'"]
    assert engine.sent == []


def test_records_must_be_indices(tmp_path):
    with pytest.raises(SystemExit):
        datacheck.main([str(tmp_path), "--records", "1,x"])
