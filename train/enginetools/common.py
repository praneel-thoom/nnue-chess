"""Helpers shared by the enginetools commands."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def head_commit() -> str:
    return git("rev-parse", "HEAD")


def tree_problems() -> list[str]:
    """Entries that make the tree unclean under run.sh check 5.

    Untracked files under sprt/results/ are allowed, so that an aborted run's results file can stay
    in place while the run restarts; anything else, tracked changes there included, is a problem.
    """
    out = git("status", "--porcelain", "--untracked-files=all")
    problems = []
    for line in out.splitlines():
        if line.startswith("?? sprt/results/"):
            continue
        problems.append(line)
    return problems


def require_protected(what: str) -> None:
    """Refuse a protected write unless ALLOW_PROTECTED=1.

    This is a convention, not a barrier: setting the variable inline passes it, and the hooks do not
    see writes made by scripts (D-023).
    """
    if os.environ.get("ALLOW_PROTECTED") != "1":
        sys.exit(f"refused: writing {what} needs ALLOW_PROTECTED=1 (a protected session)")


def write_new(path: Path, text: str) -> Path:
    """Write text to path, or to path-2, path-3, ... before the suffix; never overwrite.

    Stored results are raw output and are never edited after the fact, and every record name holds
    only a date, so a second record on the same day must not replace the first. This is the rule
    sprt/run.sh uses for results files. Exclusive creation ("x") makes the check and the write one
    step, so a file appearing between them is not overwritten either. Returns the path written.
    """
    if not path.suffix:
        raise ValueError(f"{path}: a record path needs a suffix")
    candidate, n = path, 2
    while True:
        try:
            with open(candidate, "x") as handle:
                handle.write(text)
            return candidate
        except FileExistsError:
            candidate = path.with_name(f"{path.stem}-{n}{path.suffix}")
            n += 1


def read_key_values(path: Path) -> dict[str, str]:
    """Parse the key=value lines of the lock file or a config (no shell evaluation)."""
    values: dict[str, str] = {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        if not sep:
            raise ValueError(f"{path}: not key=value: {raw!r}")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1]
        values[key.strip()] = value
    return values
