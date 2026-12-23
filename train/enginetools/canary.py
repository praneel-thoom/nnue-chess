"""Canary checks on a short run's engine log, PGN and runner output (plan 08 Section 6).

  python -m enginetools.canary --log L --pgn P --output O --go "go nodes 25000" --engine1 hce

R1: each engine gets the evaluator its name stands for and Hash 16; the runner reports engine 1
first. R2: every search command is exactly the expected `go`. R8b: no `info string error` or
`ignored` reply; the HCE's reported scores are not all equal; not every pair is 1-1. R10: every
game on every engine starts with `ucinewgame`.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

from enginetools import pgn
from enginetools.footer import parse_runner_output

LOG_LINE = re.compile(r"^\[Engine\] \[[^\]]*\] <\s*(\S+)>\s+(\S+) (<---|--->) (.*)$")
POSITION = re.compile(r"^position (?:fen (.+?)|startpos)(?: moves (.*))?$")
SETOPTION = re.compile(r"^setoption name (\S+) value (.*)$")

# The evaluator each M2 engine name stands for (Evaluator option values, D-021). A config that sends
# Material to "hce" is a swapped config, whatever the config file says.
NAME_EVALUATOR = {"hce": "HCE", "material": "Material"}
HASH_MIB = "16"  # spec Section 9
SCORE = re.compile(r"^([+-]?\d+\.\d+|[+-]?M\d+)/")


def parse_log(text: str) -> list[tuple[str, str, str, str]]:
    entries = []
    for line in text.splitlines():
        m = LOG_LINE.match(line)
        if m:
            entries.append((m.group(1), m.group(2), m.group(3), m.group(4).strip()))
    return entries


def check(
    log_text: str, games: list[pgn.Game], runner_text: str, go: str, engine1: str
) -> list[str]:
    failures: list[str] = []
    entries = parse_log(log_text)
    if not entries:
        return ["no engine traffic in the log (was the log written with engine=true?)"]
    names = sorted({name for _, name, _, _ in entries})

    # R1 and R8b: options and error replies.
    hash_sent: dict[str, int] = defaultdict(int)
    for _, name, direction, text in entries:
        if direction == "--->":
            if text.startswith(("info string error", "info string ignored")):
                failures.append(f"{name} replied: {text}")
            continue
        m = SETOPTION.match(text)
        if not m:
            continue
        option, value = m.group(1), m.group(2).strip()
        if option.lower() == "evaluator":
            want = NAME_EVALUATOR.get(name)
            if want is not None and value != want:
                failures.append(f"{name} was sent Evaluator {value}, expected {want}")
        elif option.lower() == "hash":
            if value != HASH_MIB:
                failures.append(f"{name} was sent Hash {value}, expected {HASH_MIB}")
            hash_sent[name] += 1
    for name in names:
        if hash_sent[name] == 0:
            failures.append(f"{name} was never sent Hash {HASH_MIB}")
        if name in NAME_EVALUATOR and not any(
            n == name
            and d == "<---"
            and t == f"setoption name Evaluator value {NAME_EVALUATOR[name]}"
            for _, n, d, t in entries
        ):
            failures.append(f"{name} was never sent Evaluator {NAME_EVALUATOR[name]}")

    runner = parse_runner_output(runner_text)
    if runner.get("first") != engine1:
        failures.append(f"runner reports {runner.get('first')} first, expected {engine1}")

    # R2: search commands.
    bad_go = {t for _, _, d, t in entries if d == "<---" and t.startswith("go") and t != go}
    for text in sorted(bad_go):
        failures.append(f"search command {text!r}, expected {go!r}")

    # R10: a new game on a stream (one game thread talking to one engine) is a position command
    # whose start position changes or whose move list gets shorter; it must follow ucinewgame.
    starts: dict[str, int] = defaultdict(int)
    state: dict[tuple[str, str], tuple[str, int, bool]] = {}
    for thread, name, direction, text in entries:
        if direction != "<---":
            continue
        key = (thread, name)
        last_fen, last_len, armed = state.get(key, ("", -1, False))
        if text == "ucinewgame":
            state[key] = (last_fen, last_len, True)
            continue
        m = POSITION.match(text)
        if not m:
            continue
        fen = m.group(1) or "startpos"
        length = len(m.group(2).split()) if m.group(2) else 0
        if fen != last_fen or length < last_len:
            starts[name] += 1
            if not armed:
                failures.append(f"{name} on thread {thread}: new game without ucinewgame")
            armed = False
        state[key] = (fen, length, armed)
    for name in names:
        if starts[name] != len(games):
            failures.append(
                f"{name} started {starts[name]} games in the log, the PGN has {len(games)}"
            )

    # R8b: an evaluator option that did not take effect shows as equal play from both sides.
    report = pgn.pair_games(games, engine1)
    if report.pairs and all(
        a.score_for(engine1) + b.score_for(engine1) == 1.0 for a, b in report.pairs
    ):
        failures.append("every pair scored 1-1")
    hce_scores = set()
    for game in games:
        side = 0 if game.tags.get("White") == "hce" else 1
        if game.tags.get("FEN", "").split()[1:2] == ["b"]:
            side = 1 - side
        for comment in game.comments[side::2][:10]:
            m = SCORE.match(comment)
            if m:
                hce_scores.add(m.group(1))
    if "hce" in names and len(hce_scores) < 2:
        failures.append(f"hce reported {len(hce_scores)} distinct scores in its first moves")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="enginetools.canary")
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--pgn", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--go", required=True)
    parser.add_argument("--engine1", required=True)
    args = parser.parse_args(argv)
    games = pgn.read_games(args.pgn)
    failures = check(args.log.read_text(), games, args.output.read_text(), args.go, args.engine1)
    for failure in failures:
        print(f"canary FAIL: {failure}")
    if failures:
        return 1
    print(f"canary passed: {len(games)} games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
