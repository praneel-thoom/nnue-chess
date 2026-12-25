"""sprt/run.sh --dry-run header (D-028), without fastchess.

macOS only: the header reads the machine with sysctl and sw_vers. A dry run builds, plays and
writes nothing.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from enginetools.common import REPO

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="header uses sysctl and sw_vers")


@pytest.fixture(scope="module")
def header() -> list[str]:
    done = subprocess.run(
        ["bash", str(REPO / "sprt" / "run.sh"), "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return done.stdout.splitlines()


def test_no_trailing_whitespace(header):
    assert [line for line in header if line != line.rstrip()] == []


def test_bench_line(header):
    (line,) = [line for line in header if line.startswith("# bench: ")]
    assert line.startswith("# bench: not run; HEAD's Bench: line ")


def test_compliance_line_names_fastchess_once(header):
    assert "# compliance: not run; fastchess not checked" in header
    assert not any("fastchess fastchess" in line for line in header)


def test_engine_option_lines(header):
    assert "# engine uci options: not built" in header
    assert "# engine Threads option: not built" in header


def test_header_names_no_home_directory_or_absolute_repository_path():
    # Paths under the home directory in the environment, as on the machine that records results.
    home = Path.home()
    env = dict(
        os.environ,
        FASTCHESS=str(home / "tools" / "fastchess"),
        SPRT_RUNS=str(home / "runs"),
        SPRT_BOOK=str(home / "books" / "book.epd"),
    )
    done = subprocess.run(
        ["bash", str(REPO / "sprt" / "run.sh"), "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    lines = done.stdout.splitlines()
    assert [line for line in lines if str(home) in line or str(REPO) in line] == []
    (configure,) = [line for line in lines if line.startswith("# configure: ")]
    assert configure.startswith("# configure: cmake -S . -B build-match ")
    (command,) = [line for line in lines if line.startswith("# command: ")]
    assert command.startswith("# command: ~/tools/fastchess -engine cmd=build-match/engine ")
    assert "file=~/books/book.epd " in command
    (run_dir,) = [line for line in lines if line.startswith("# run directory: ")]
    assert run_dir.startswith("# run directory: ~/runs/")
