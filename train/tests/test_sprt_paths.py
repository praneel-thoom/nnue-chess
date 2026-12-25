"""sprt/paths.sh: the `shown` function that writes paths into records without the home directory."""

from __future__ import annotations

import re
import subprocess

import pytest

from enginetools.common import REPO

PATHS = REPO / "sprt" / "paths.sh"


def shown(text: str, repo: str = "/home/u/code/repo", home: str = "/home/u") -> str:
    script = 'source "$1"; shown "$2"'
    done = subprocess.run(
        ["bash", "-c", script, "bash", str(PATHS), text],
        env={"REPO": repo, "HOME": home, "PATH": "/usr/bin:/bin"},
        check=True,
        capture_output=True,
        text=True,
    )
    return done.stdout


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("/home/u/code/repo", "."),
        ("cmake -S /home/u/code/repo -B /home/u/code/repo/build-match -G Ninja",
         "cmake -S . -B build-match -G Ninja"),
        ("cmd=/home/u/code/repo/build-match/engine name=hce", "cmd=build-match/engine name=hce"),
        # Not the repository: a sibling, and a path that only contains it after another prefix.
        ("/home/u/code/repo-runs/x", "~/code/repo-runs/x"),
        ("/mnt/home/u/code/repo/b", "/mnt/home/u/code/repo/b"),
        # Home paths outside the repository.
        ("FASTCHESS=/home/u/tools/fastchess sprt/compliance.sh", "FASTCHESS=~/tools/fastchess sprt/compliance.sh"),
        ("-pgnout file=/home/u/runs/1/games.pgn", "-pgnout file=~/runs/1/games.pgn"),
        ("/home/u", "~"),
        # Two paths that share one space are both rewritten.
        ("/home/u/code/repo /home/u/code/repo /home/u /home/u", ". . ~ ~"),
        # A trailing "/" on the repository is still the repository.
        ("-S /home/u/code/repo/ -B x", "-S . -B x"),
        ("/home/u/code/repo/", "."),
        ("no paths here", "no paths here"),
    ],
)  # fmt: skip
def test_shown(text, expected):
    assert shown(text) == expected


def test_shown_without_a_home_directory_rewrites_the_repository_only():
    assert shown("/home/u/code/repo/x /home/u/y", home="") == "x /home/u/y"


def test_shown_with_a_trailing_slash_on_home():
    assert shown("/home/u/y", repo="/r", home="/home/u/") == "~/y"


def test_shown_leaves_paths_alone_when_home_is_the_root():
    assert shown("/usr/bin/x /", repo="/r", home="/") == "/usr/bin/x /"


def test_every_path_run_sh_writes_into_a_record_goes_through_shown():
    # run-info.txt is written only during a real run, so its lines cannot be checked by a dry run;
    # this reads the script instead. Every echo of the configure line, the quoted command or the
    # run directory must pass it through shown.
    text = (REPO / "sprt" / "run.sh").read_text().splitlines()
    pattern = re.compile(r'\$configure_line|\$\(quoted "\$\{cmd\[@\]\}"\)|run directory: ')
    echoes = [
        line.strip() for line in text if line.strip().startswith("echo ") and pattern.search(line)
    ]
    # run-info.txt command and configure; header configure, command and run directory; BUILD_INFO.
    assert len(echoes) == 6, echoes
    unshown = [e for e in echoes if "shown" not in e]
    # BUILD_INFO keeps the absolute configure line: it is not a record, and b2 rewrites it itself.
    assert unshown == ['echo "configure: $configure_line"'], unshown
