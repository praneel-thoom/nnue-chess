"""Compare the games of several fixed-round runs by opening and colour (plan 08 Section 5).

  python -m enginetools.determinism RUN_DIR RUN_DIR RUN_DIR [--record OUT]

Each run directory holds games.pgn and run-info.txt from `run.sh --determinism`. Games are keyed by
opening (first four FEN fields) and the engine playing White; for every key the normalized movetext
(moves, scores and depths, result; times removed) must be identical in every run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from enginetools import pgn
from enginetools.common import require_protected, sha256_file, write_new


def keyed(games: list[pgn.Game]) -> dict[tuple[str, str], pgn.Game]:
    out: dict[tuple[str, str], pgn.Game] = {}
    for game in games:
        key = (game.opening, game.tags.get("White", ""))
        if key in out:
            raise ValueError(f"two games with opening {key[0]} and White {key[1]}")
        out[key] = game
    return out


def compare(runs: list[list[pgn.Game]]) -> tuple[list[str], list[str]]:
    lines: list[str] = []
    failures: list[str] = []
    maps = [keyed(r) for r in runs]
    keys = set(maps[0])
    for i, m in enumerate(maps[1:], start=2):
        if set(m) != keys:
            failures.append(f"run {i} has a different set of (opening, White) keys from run 1")
    identical = 0
    for key in sorted(keys):
        texts = [m[key].normalized_movetext() if key in m else None for m in maps]
        if all(t == texts[0] for t in texts):
            identical += 1
        else:
            failures.append(f"movetext differs: opening {key[0]}, White {key[1]}")
    lines.append(f"games per run: {[len(r) for r in runs]}")
    lines.append(f"keys (opening, White): {len(keys)}")
    lines.append(f"identical across all runs: {identical} of {len(keys)}")
    return lines, failures


def read_info(run_dir: Path) -> dict[str, str]:
    info = {}
    path = run_dir / "run-info.txt"
    if path.exists():
        for line in path.read_text().splitlines():
            key, _, value = line.partition(": ")
            info[key] = value
    return info


def record(dest: Path, text: str) -> Path:
    """Write the comparison to dest, or dest-2, dest-3, ...; never overwrite a stored file."""
    require_protected(str(dest))
    written = write_new(dest, text)
    print(f"recorded {written}")
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="enginetools.determinism")
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--record", type=Path)
    args = parser.parse_args(argv)
    if args.record:
        require_protected(str(args.record))
    if len(args.runs) < 2:
        sys.exit("need at least two runs")
    infos = [read_info(r) for r in args.runs]
    commits = {i.get("commit") for i in infos}
    header = []
    for n, (run, info) in enumerate(zip(args.runs, infos), start=1):
        header.append(f"# run {n}: {run.name}")
        for key in ("commit", "binary sha256", "concurrency", "rounds", "overrides", "command"):
            header.append(f"#   {key}: {info.get(key, '(missing)')}")
        header.append(f"#   PGN SHA-256: {sha256_file(run / 'games.pgn')}")
    lines, failures = compare([pgn.read_games(r / "games.pgn") for r in args.runs])
    if len(commits) != 1 or None in commits:
        failures.append(f"runs come from different or unknown commits: {sorted(map(str, commits))}")
    body = header + [f"# {line}" for line in lines]
    body += [f"# FAIL: {f}" for f in failures]
    body.append(f"# result: {'identical' if not failures else 'DIFFERENT'}")
    text = "\n".join(body) + "\n"
    print(text, end="")
    if args.record:
        if failures:
            sys.exit("refused: not recording a failed comparison")
        record(args.record, text)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
