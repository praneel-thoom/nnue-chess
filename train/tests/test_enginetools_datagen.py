"""Tests for enginetools.datagen, the driver of long datagen runs. Every external command (git,
pmset, the build, the engine under caffeinate) goes through a seam that the tests replace, so no
engine runs and nothing is built."""

from __future__ import annotations

import signal
import subprocess
from pathlib import Path

import pytest

from enginetools import datagen
from enginetools.common import sha256_file

HEAD = "f" * 40
AC = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t100%; charged"
BATTERY = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t80%; discharging"
ENGINE_ARGS = ["--seed", "1", "--games", "10", "--nodes", "5000"]


class FakeProcess:
    """Stands in for the engine under caffeinate: finishes after `polls` timeouts."""

    def __init__(self, polls: int, status: int = 0, interrupt_at: int | None = None):
        self.interrupt_at = interrupt_at
        self.polls = polls
        self.status = status
        self.signals: list[int] = []
        self.returncode: int | None = None

    def wait(self, timeout=None):
        if self.interrupt_at is not None and self.polls == self.interrupt_at:
            self.interrupt_at = None
            raise KeyboardInterrupt
        if self.polls > 0:
            self.polls -= 1
            raise subprocess.TimeoutExpired("engine", timeout)
        self.returncode = self.status
        return self.status

    def send_signal(self, sig):
        self.signals.append(sig)


class Env:
    def __init__(self, tmp_path: Path, monkeypatch):
        self.build_dir = tmp_path / "build-datagen"
        self.runs_dir = tmp_path / "runs"
        self.tracked: list[str] = []
        self.power = [AC]
        self.built = 0
        self.launched: list[list[str]] = []
        self.process = FakeProcess(0)
        monkeypatch.setattr(datagen, "head_commit", lambda: HEAD)
        monkeypatch.setattr(datagen, "tracked_changes", lambda: list(self.tracked))
        monkeypatch.setattr(datagen, "pmset_batt", self.next_power)
        monkeypatch.setattr(datagen, "pmset_assertions", lambda: "Assertion status system-wide:")
        monkeypatch.setattr(datagen, "build", self.fake_build)
        monkeypatch.setattr(datagen, "launch", self.fake_launch)

    def next_power(self) -> str:
        return self.power.pop(0) if len(self.power) > 1 else self.power[0]

    def write_build(self, commit: str = HEAD, sha: str | None = None) -> None:
        self.build_dir.mkdir(parents=True, exist_ok=True)
        engine = self.build_dir / "engine"
        engine.write_bytes(b"engine binary")
        digest = sha if sha is not None else sha256_file(engine)
        (self.build_dir / "BUILD_INFO").write_text(
            f"commit: {commit}\nconfigure: cmake -S . -B build-datagen\ncompiler: c++\n"
            f"compiler_version: test\nbinary_sha256: {digest}\n"
        )

    def fake_build(self, build_dir: Path, head: str) -> None:
        assert build_dir == self.build_dir and head == HEAD
        self.built += 1
        self.write_build()

    def fake_launch(self, cmd: list[str]):
        self.launched.append(cmd)
        return self.process

    def main(self, *extra: str) -> int:
        return datagen.main(
            [
                "--name", "pilot", "--build-dir", str(self.build_dir),
                "--runs-dir", str(self.runs_dir), "--poll-seconds", "1", *extra,
                "--", *ENGINE_ARGS,
            ]
        )  # fmt: skip

    def nothing_written(self) -> bool:
        return not self.runs_dir.exists() and not self.launched


@pytest.fixture
def env(tmp_path, monkeypatch):
    return Env(tmp_path, monkeypatch)


def test_dirty_tracked_tree_is_refused(env):
    env.tracked = [" M src/datagen/run.cpp"]
    with pytest.raises(SystemExit, match="refused: .*tracked"):
        env.main()
    assert env.nothing_written() and env.built == 0


def test_battery_is_refused(env):
    env.power = [BATTERY]
    with pytest.raises(SystemExit, match="refused: .*Battery Power"):
        env.main()
    assert env.nothing_written() and env.built == 0


def test_binary_that_differs_from_build_info_is_refused(env):
    env.write_build(sha="0" * 64)
    with pytest.raises(
        SystemExit, match="refused: engine SHA-256 .*delete .*BUILD_INFO to rebuild"
    ):
        env.main()
    # BUILD_INFO names HEAD, so the driver does not rebuild: the binary on disk is checked as it is.
    assert env.nothing_written() and env.built == 0


def test_binary_check_also_runs_on_resume(env):
    env.write_build(sha="0" * 64)
    (env.runs_dir / "pilot").mkdir(parents=True)
    with pytest.raises(SystemExit, match="refused: engine SHA-256"):
        env.main("--resume")
    assert not env.launched
    assert not (env.runs_dir / "pilot.driver.log").exists()


def test_build_info_of_another_commit_is_rebuilt(env):
    env.write_build(commit="e" * 40)
    assert env.main() == 0
    assert env.built == 1
    assert len(env.launched) == 1


def test_missing_build_is_built(env):
    assert env.main() == 0
    assert env.built == 1


def test_command_line(env):
    env.write_build()
    assert env.main() == 0
    assert env.built == 0
    cmd = env.launched[0]
    assert cmd[:4] == ["caffeinate", "-i", "-m", "-s"]
    assert cmd[4] == str(env.build_dir / "engine")
    assert cmd[5:8] == ["datagen", "--dir", str(env.runs_dir / "pilot")]
    assert cmd[8 : 8 + len(ENGINE_ARGS)] == ENGINE_ARGS
    assert cmd[8 + len(ENGINE_ARGS) :] == ["--build-info", str(env.build_dir / "BUILD_INFO")]
    log = (env.runs_dir / "pilot.driver.log").read_text()
    assert "Assertion status system-wide:" in log
    assert "AC Power" in log
    assert " ".join(cmd) in log


def test_resume_adds_the_flag(env):
    env.write_build()
    (env.runs_dir / "pilot").mkdir(parents=True)
    assert env.main("--resume") == 0
    assert env.launched[0][-1] == "--resume"


def test_new_run_into_an_existing_directory_is_refused(env):
    env.write_build()
    (env.runs_dir / "pilot").mkdir(parents=True)
    with pytest.raises(SystemExit, match="refused: .*exists"):
        env.main()
    assert not env.launched


def test_resume_without_a_run_is_refused(env):
    env.write_build()
    with pytest.raises(SystemExit, match="refused: .*no run"):
        env.main("--resume")
    assert env.nothing_written()


@pytest.mark.parametrize("option", ["--dir", "--build-info", "--resume"])
def test_options_the_driver_owns_are_refused(env, option, monkeypatch):
    env.write_build()
    with pytest.raises(SystemExit, match=f"refused: .*{option}"):
        datagen.main(
            [
                "--name", "pilot", "--build-dir", str(env.build_dir),
                "--runs-dir", str(env.runs_dir), "--", *ENGINE_ARGS, option, "x",
            ]
        )  # fmt: skip
    assert env.nothing_written()


def test_battery_during_the_run_stops_it_gracefully(env):
    env.write_build()
    env.power = [AC, AC, BATTERY]
    env.process = FakeProcess(polls=4, status=0)
    assert env.main() == 0
    # One SIGINT only: a second would make the engine exit at once (D-031).
    assert env.process.signals == [signal.SIGINT]
    assert "Battery Power" in (env.runs_dir / "pilot.driver.log").read_text()


def test_engine_exit_status_is_returned(env):
    env.write_build()
    env.process = FakeProcess(polls=0, status=2)
    assert env.main() == 2


def test_prints_the_backup_and_index_exclusions_without_running_them(env, capsys):
    env.write_build()
    env.main()
    out = capsys.readouterr().out
    assert "tmutil addexclusion" in out
    assert ".metadata_never_index" in out


def test_build_info_text(tmp_path):
    text = datagen.build_info_text(
        commit=HEAD,
        configure="cmake -S . -B build-datagen -G Ninja",
        compiler="/usr/bin/c++",
        compiler_version="Apple clang version 21.0.0",
        binary_sha256="ab" * 32,
    )
    assert text == (
        f"commit: {HEAD}\nconfigure: cmake -S . -B build-datagen -G Ninja\n"
        "compiler: /usr/bin/c++\ncompiler_version: Apple clang version 21.0.0\n"
        f"binary_sha256: {'ab' * 32}\n"
    )


def test_configure_line_is_relative_to_the_repository():
    line = datagen.configure_line(datagen.REPO / "build-datagen")
    assert line.startswith("cmake -S . -B build-datagen ")
    assert "-DCMAKE_BUILD_TYPE=Release" in line and "-DNNUE_BUILD_TESTS=OFF" in line
    assert str(datagen.REPO) not in line


def test_ctrl_c_waits_for_the_engine_and_logs_its_exit(env):
    env.write_build()
    env.process = FakeProcess(polls=2, status=0, interrupt_at=1)
    assert env.main() == 0
    assert env.process.signals == []
    log = (env.runs_dir / "pilot.driver.log").read_text()
    assert "interrupted: waiting for the engine to stop" in log
    assert "engine exit status 0" in log


def test_ctrl_c_during_the_power_poll_still_waits(env, monkeypatch):
    env.write_build()
    env.process = FakeProcess(polls=2, status=0)
    calls = []

    def batt():
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return AC

    monkeypatch.setattr(datagen, "pmset_batt", batt)
    assert env.main() == 0
    log = (env.runs_dir / "pilot.driver.log").read_text()
    assert "interrupted: waiting for the engine to stop" in log
    assert "engine exit status 0" in log
