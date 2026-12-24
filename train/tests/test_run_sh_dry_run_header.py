"""sprt/run.sh --dry-run header (plan 08g items 6, 7 and 8), without fastchess.

macOS only: the header reads the machine with sysctl and sw_vers. A dry run builds, plays and
writes nothing.
"""

from __future__ import annotations

import subprocess
import sys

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
