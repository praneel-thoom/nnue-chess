from pathlib import Path

import pytest

from enginetools import b2
from enginetools.b2 import parse_bench, parse_info, power_source, refuse_on_battery, summary

AC = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t19%; charging; (no estimate) present: true"
BATTERY = (
    "Now drawing from 'Battery Power'\n"
    " -InternalBattery-0 (id=1)\t19%; discharging; 3:55 remaining present: true"
)


def test_power_source():
    assert power_source(AC) == "AC Power"
    assert power_source(BATTERY) == "Battery Power"
    assert power_source("") == "unknown"


def test_refuses_on_battery_only():
    refuse_on_battery(AC, "before the runs")
    refuse_on_battery("", "before the runs")
    with pytest.raises(SystemExit, match="Battery Power before the runs"):
        refuse_on_battery(BATTERY, "before the runs")


def test_parse_info():
    assert parse_info("info depth 7 score cp 20 nodes 1234 nps 5 time 56 pv e2e4") == (1234, 56)
    assert parse_info("info string hello") is None
    assert parse_info("bestmove e2e4") is None


def test_parse_bench():
    text = (
        "bench 1/16 depth 7 nodes 250168 score cp 22 bestmove b1c3 fen "
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1\n"
        "total nodes 250168\n"
    )
    (pos,) = parse_bench(text)
    assert (pos.depth, pos.nodes) == (7, 250168)
    assert pos.fen.startswith("rnbqkbnr/")


def test_summary_median_and_iqr():
    med, q1, q3, iqr = summary([1.0, 2.0, 3.0, 4.0, 5.0])
    assert (med, q1, q3, iqr) == (3.0, 2.0, 4.0, 2.0)


# main() with its outside world replaced (D-028). REPO points at tmp_path, so out_path is
# tmp_path/bench/results/...: a passing test never writes into the real, protected bench/results/.
FAKE_POSITIONS = [
    b2.BenchPosition(f"8/8/8/8/8/8/8/K6k w - - 0 {i + 1}", 7, 1000 + i) for i in range(16)
]


class FakeWorld:
    def __init__(self, monkeypatch, tmp_path, pmset):
        self.pmset = list(pmset)  # one pmset text per call: before the runs, after the runs
        self.runs = 0
        self.called = []
        build = tmp_path / "build-match"
        build.mkdir()
        self.build = build
        monkeypatch.setattr(b2, "REPO", tmp_path)
        monkeypatch.setattr(b2, "tree_problems", self.record("tree_problems", []))
        monkeypatch.setattr(b2, "head_commit", self.record("head_commit", "abc"))
        info = {
            "commit": "abc",
            "binary_sha256": "f" * 64,
            "compiler": "c++",
            "compiler_version": "clang",
            "configure": "cmake",
        }
        monkeypatch.setattr(b2, "verify_build", self.record("verify_build", info))
        monkeypatch.setattr(b2, "bench_positions", self.record("bench_positions", FAKE_POSITIONS))
        monkeypatch.setattr(b2, "shell", self.shell)
        monkeypatch.setattr(b2, "one_run", self.one_run)

    def record(self, name, value):
        def fake(*_args, **_kwargs):
            self.called.append(name)
            return value

        return fake

    def shell(self, cmd):
        self.called.append("shell")
        if cmd[:1] == ["pmset"]:
            return self.pmset.pop(0)
        return "fake " + " ".join(cmd)

    def one_run(self, _engine, _evaluator, positions):
        self.called.append("one_run")
        self.runs += 1
        return [(p.nodes, 10) for p in positions]

    def main(self, *extra):
        return b2.main(["--build-dir", str(self.build), *extra])


def results_dir(tmp_path):
    return tmp_path / "bench" / "results"


def written(tmp_path):
    return sorted(p.name for p in results_dir(tmp_path).iterdir())


def test_main_records_on_ac_power(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_PROTECTED", "1")
    results_dir(tmp_path).mkdir(parents=True)
    world = FakeWorld(monkeypatch, tmp_path, [AC, AC])
    assert world.main("--record") == 0
    assert world.runs == 20
    (name,) = written(tmp_path)
    assert name.endswith("-b2-evaluator-nps.txt")
    # A second record on the same day keeps the first (D-028).
    world.pmset = [AC, AC]
    assert world.main("--record") == 0
    assert len(written(tmp_path)) == 2


def test_record_writes_repository_relative_configure_paths(tmp_path, monkeypatch):
    # sprt/run.sh writes BUILD_INFO's configure line with the repository's absolute path; the
    # record must not carry it (it names the home directory).
    monkeypatch.setenv("ALLOW_PROTECTED", "1")
    results_dir(tmp_path).mkdir(parents=True)
    world = FakeWorld(monkeypatch, tmp_path, [AC, AC])
    configure = f"cmake -S {tmp_path} -B {tmp_path}/build-match -G Ninja -DOUT={tmp_path}-runs/x"
    monkeypatch.setattr(b2, "verify_build", world.record("verify_build", {
        "commit": "abc", "binary_sha256": "f" * 64, "compiler": "c++",
        "compiler_version": "clang", "configure": configure,
    }))  # fmt: skip
    assert world.main("--record") == 0
    (name,) = written(tmp_path)
    text = (results_dir(tmp_path) / name).read_text()
    line = next(x for x in text.splitlines() if x.startswith("# configure: "))
    # A sibling path that only starts with the repository's path is left alone.
    assert line == f"# configure: cmake -S . -B build-match -G Ninja -DOUT={tmp_path}-runs/x"


def test_repository_relative():
    repo, home = Path("/home/u/code/re.po"), Path("/home/u")
    text = (
        "cmake -S /home/u/code/re.po -B /home/u/code/re.po/build /home/u/code/re.po-x "
        "/home/u/code/reXpo/build /mnt/home/u/code/re.po/b -DX=/home/u/code/re.po/y "
        "/private/home/u/code/re.po /home/u/code/re.po"
    )
    # The repository's sibling and a path that only contains it are not the repository; home
    # paths left after that become "~"; "." in the name is not a regex wildcard ("reXpo").
    assert b2.repository_relative(text, repo, home) == (
        "cmake -S . -B build ~/code/re.po-x ~/code/reXpo/build /mnt/home/u/code/re.po/b -DX=y "
        "/private/home/u/code/re.po ."
    )


def test_repository_relative_masks_another_spelling_of_the_home_directory():
    # The repository reached through a symlink: its path does not match REPO, but the home
    # directory is still replaced.
    text = "cmake -S /home/u/link/repo -B /home/u/link/repo/build"
    out = b2.repository_relative(text, Path("/real/repo"), Path("/home/u"))
    assert out == "cmake -S ~/link/repo -B ~/link/repo/build"


def test_main_refuses_battery_before_the_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_PROTECTED", "1")
    results_dir(tmp_path).mkdir(parents=True)
    world = FakeWorld(monkeypatch, tmp_path, [BATTERY, AC])
    with pytest.raises(SystemExit, match="Battery Power before the runs"):
        world.main("--record")
    assert world.runs == 0
    assert written(tmp_path) == []


def test_main_refuses_battery_after_the_runs_before_writing(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_PROTECTED", "1")
    results_dir(tmp_path).mkdir(parents=True)
    world = FakeWorld(monkeypatch, tmp_path, [AC, BATTERY])
    with pytest.raises(SystemExit, match="Battery Power after the runs"):
        world.main("--record")
    assert world.runs == 20
    # Fails if the after-run refusal is moved below the write.
    assert written(tmp_path) == []


def test_main_without_record_ignores_battery(tmp_path, monkeypatch):
    monkeypatch.delenv("ALLOW_PROTECTED", raising=False)
    world = FakeWorld(monkeypatch, tmp_path, [BATTERY, BATTERY])
    assert world.main() == 0
    assert world.runs == 20
    assert not results_dir(tmp_path).exists()


def test_main_record_needs_allow_protected(tmp_path, monkeypatch):
    # The session that runs these tests may export ALLOW_PROTECTED=1; this case needs it unset.
    monkeypatch.delenv("ALLOW_PROTECTED", raising=False)
    world = FakeWorld(monkeypatch, tmp_path, [AC, AC])
    with pytest.raises(SystemExit, match="needs ALLOW_PROTECTED=1"):
        world.main("--record")
    assert world.called == []
    assert not results_dir(tmp_path).exists()
