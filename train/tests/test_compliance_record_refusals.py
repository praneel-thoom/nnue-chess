"""sprt/compliance.sh --record refusals (D-028), without fastchess.

The script is copied into a temporary git repository laid out like this one (sprt/ and
build-match/), so the refusals run against a HEAD and a BUILD_INFO the test controls and the
project repository is never touched. FASTCHESS is removed from the environment: every refusal must
come before the FASTCHESS check, and a case that got past them stops there instead of running a
checker.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from enginetools.common import REPO

FASTCHESS_MESSAGE = "compliance.sh: FASTCHESS must be the absolute path of the fastchess binary"

pytestmark = pytest.mark.skipif(
    shutil.which("shasum") is None or shutil.which("bash") is None,
    reason="compliance.sh needs bash and shasum",
)


def clean_env(tmp_path: Path) -> dict[str, str]:
    """No user or system git config, no inherited git location, no FASTCHESS."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("GIT_") and k not in ("FASTCHESS", "ALLOW_PROTECTED")
    }
    empty = tmp_path / "empty-gitconfig"
    empty.write_text("")
    env["GIT_CONFIG_GLOBAL"] = str(empty)
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["ALLOW_PROTECTED"] = "1"
    return env


def git(repo: Path, env: dict[str, str], *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], env=env, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "sprt").mkdir(parents=True)
    shutil.copy2(REPO / "sprt" / "compliance.sh", root / "sprt" / "compliance.sh")
    shutil.copy2(REPO / "sprt" / "paths.sh", root / "sprt" / "paths.sh")
    shutil.copy2(REPO / "sprt" / "fastchess.lock", root / "sprt" / "fastchess.lock")
    (root / "README").write_text("tracked\n")
    env = clean_env(tmp_path)
    git(root, env, "init", "-q")
    git(root, env, "add", ".")
    git(
        root,
        env,
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "-m",
        "init",
    )
    build = root / "build-match"
    build.mkdir()
    (build / "engine").write_bytes(b"#!/bin/sh\nexit 0\n")
    (build / "engine").chmod(0o755)
    head = git(root, env, "rev-parse", "HEAD")
    sha = hashlib.sha256((build / "engine").read_bytes()).hexdigest()
    (build / "BUILD_INFO").write_text(f"commit: {head}\nbinary_sha256: {sha}\n")
    return root, env, head, sha


def run(root: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(root / "sprt" / "compliance.sh"), "--record"],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def assert_refused(done: subprocess.CompletedProcess[str], line: str) -> None:
    # Exactly one line: a refusal whose exit was deleted would fall through to the next check,
    # which also exits 2, so the exit status alone cannot tell them apart.
    assert done.returncode == 2, done
    assert done.stderr.splitlines() == [line], done.stderr
    assert done.stdout == ""


def test_good_build_reaches_the_fastchess_check(repo):
    root, env, _, _ = repo
    # build-match/ is untracked, which the tracked-tree rule allows.
    assert_refused(run(root, env), FASTCHESS_MESSAGE)


def test_dirty_tracked_tree_refused(repo):
    root, env, _, _ = repo
    (root / "README").write_text("changed\n")
    assert_refused(
        run(root, env),
        "compliance.sh: refused: --record needs a clean tracked tree; changed: README",
    )


def test_missing_build_info_refused(repo):
    root, env, _, _ = repo
    (root / "build-match" / "BUILD_INFO").unlink()
    assert_refused(
        run(root, env),
        f"compliance.sh: refused: {root}/build-match/BUILD_INFO missing; "
        "run sprt/run.sh --preflight first",
    )


def test_build_info_commit_not_head_refused(repo):
    root, env, head, sha = repo
    stale = "0" * 40
    (root / "build-match" / "BUILD_INFO").write_text(f"commit: {stale}\nbinary_sha256: {sha}\n")
    assert_refused(
        run(root, env), f"compliance.sh: refused: BUILD_INFO commit {stale} is not HEAD {head}"
    )


def test_binary_hash_mismatch_refused(repo):
    root, env, _, sha = repo
    (root / "build-match" / "engine").write_bytes(b"#!/bin/sh\nexit 1\n")
    actual = hashlib.sha256((root / "build-match" / "engine").read_bytes()).hexdigest()
    assert_refused(
        run(root, env),
        f"compliance.sh: refused: engine SHA-256 {actual} differs from BUILD_INFO's {sha}",
    )


def test_missing_engine_refused(repo):
    root, env, _, _ = repo
    (root / "build-match" / "engine").unlink()
    assert_refused(
        run(root, env), f"compliance.sh: refused: no engine at {root}/build-match/engine"
    )


def test_record_names_no_home_directory_or_absolute_repository_path(repo, tmp_path):
    # A fake fastchess under a fake home directory that passes every step: the stored record shows
    # the engine repository-relative and FASTCHESS under "~".
    root, env, _, _ = repo
    home = tmp_path / "home"
    fastchess = home / "tools" / "fastchess"
    fastchess.parent.mkdir(parents=True)
    version = next(
        line.split("=", 1)[1]
        for line in (REPO / "sprt" / "fastchess.lock").read_text().splitlines()
        if line.startswith("fastchess_version_line=")
    )
    steps = "".join(f"echo 'Passed Step {n}: x'; " for n in range(1, 41))
    fastchess.write_text(
        "#!/bin/sh\n"
        f"if [ \"$1\" = --version ]; then echo '{version}'; exit 0; fi\n"
        f"{steps}echo 'Engine passed all compliance checks.'\n"
    )
    fastchess.chmod(0o755)
    env = dict(env, HOME=str(home), FASTCHESS=str(fastchess))
    done = run(root, env)
    assert done.returncode == 0, done
    (record,) = (root / "sprt" / "results").iterdir()
    text = record.read_text()
    assert str(root) not in text and str(home) not in text
    lines = text.splitlines()
    assert "# engine: build-match/engine" in lines
    assert "# command: FASTCHESS=~/tools/fastchess sprt/compliance.sh --record" in lines
