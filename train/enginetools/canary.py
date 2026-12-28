"""Canary checks on a short run's engine log, PGN and runner output (D-023, D-037).

  python -m enginetools.canary --log L --pgn P --output O --go "go nodes 25000"
      --engine1 hce --options1 "Evaluator=HCE Hash=16"
      --engine2 material --options2 "Evaluator=Material Hash=16"

R1: each engine is sent exactly the options the config gives it, with Hash 16 and, for the names in
NAME_EVALUATOR, the evaluator the name stands for; the runner reports engine 1 first. R2: every
search command is exactly the expected `go`. R8b: no `info string error` or `ignored` reply; the
HCE's reported scores are not all equal; the two engines do not search alike (compare_searches).
R10: every game on every engine starts with `ucinewgame`.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator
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
# The only fields of an info line that vary between two runs of the same fixed-node search.
CLOCK_FIELDS = re.compile(r" (?:time|nps) \d+")


Entry = tuple[str, str, str, str]  # thread, engine name, direction, text


def parse_log(lines: Iterable[str]) -> Iterator[Entry]:
    """The engine traffic in `lines`, one entry at a time: an open log file is never held whole."""
    for line in lines:
        m = LOG_LINE.match(line)
        if m:
            yield m.group(1), m.group(2), m.group(3), m.group(4).strip()


def compare_searches(entries: Iterable[Entry]) -> tuple[int, int]:
    """Positions searched by both engines, and how many of them the engines searched differently.

    A pair plays one opening with the colours swapped, so both engines are asked about the same
    position, with the same move list, at least at the first move. At fixed nodes, with the table
    cleared by ucinewgame, a search is a function of the engine and the game so far (D-023). If the
    options that differ had no effect, the engines are one function: they give equal replies, so
    the second game follows the first move for move, and no shared position can differ. One
    difference therefore shows that at least one of those options acts; if several differ, it does
    not show which. No difference at all means the run holds no trace of them.

    The score cannot show this. Two close engines may honestly score 1-1 in every pair, and since
    the run is deterministic, a retry would score the same.

    A reply is every "info depth" line, clock fields removed, and the bestmove. The node count of each
    depth is in it, so a change that alters the tree but not the move or the score still shows.
    """
    replies: dict[str, dict[str, tuple[str, ...]]] = defaultdict(dict)
    open_searches: dict[tuple[str, str], tuple[str, list[str]]] = {}
    for thread, name, direction, text in entries:
        key = (thread, name)
        if direction == "<---":
            if text.startswith("position "):
                open_searches[key] = (text, [])
        elif key in open_searches:
            position, reply = open_searches[key]
            if text.startswith("info depth "):
                reply.append(CLOCK_FIELDS.sub("", text))
            elif text.startswith("bestmove "):
                # Only an answered search counts; one cut off by the end of the run is dropped.
                replies[name][position] = (*reply, text)
                del open_searches[key]
    if len(replies) != 2:
        return 0, 0
    first, second = replies.values()
    shared = first.keys() & second.keys()
    return len(shared), sum(first[p] != second[p] for p in shared)


def parse_options(text: str) -> dict[str, str]:
    """The options field of a config: "Name=Value Name=Value"."""
    options = {}
    for item in text.split():
        name, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"option {item!r} is not Name=Value")
        options[name] = value
    return options


def check(
    log_lines: Iterable[str],
    games: list[pgn.Game],
    runner_text: str,
    go: str,
    engine1: str,
    options: dict[str, dict[str, str]],
) -> list[str]:
    """Failures of a canary run; `options` is what the config gives each engine, by name."""
    failures: list[str] = []
    # Several passes follow. A canary is a few games, so its entries fit in memory.
    entries = list(parse_log(log_lines))
    if not entries:
        return ["no engine traffic in the log (was the log written with engine=true?)"]
    names = sorted({name for _, name, _, _ in entries})

    if names != sorted(options):
        failures.append(
            f"the log names {', '.join(names)}, the config {', '.join(sorted(options))}"
        )

    # R1: the config itself, then what the log shows was sent.
    for name, wanted in options.items():
        for option, want in (("Evaluator", NAME_EVALUATOR.get(name)), ("Hash", HASH_MIB)):
            if want is not None and wanted.get(option) != want:
                failures.append(
                    f"config gives {name} {option} {wanted.get(option)}, expected {want}"
                )
    if len({tuple(sorted(wanted.items())) for wanted in options.values()}) == 1:
        failures.append("the config gives both engines the same options")
    sent: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for _, name, direction, text in entries:
        if direction == "--->":
            if text.startswith(("info string error", "info string ignored")):
                failures.append(f"{name} replied: {text}")
            continue
        m = SETOPTION.match(text)
        if m:
            sent[name].add((m.group(1), m.group(2).strip()))
        elif text.startswith("setoption"):
            failures.append(f"{name} was sent an option the canary cannot read: {text}")
    for name, wanted in options.items():
        for option, value in sorted(sent[name]):
            if option not in wanted:
                failures.append(f"{name} was sent {option} {value}, which is not in the config")
            elif value != wanted[option]:
                failures.append(f"{name} was sent {option} {value}, expected {wanted[option]}")
        for option, value in wanted.items():
            if (option, value) not in sent[name]:
                failures.append(f"{name} was never sent {option} {value}")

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

    # R8b: the options that differ must change the search.
    shared, differing = compare_searches(entries)
    if shared == 0:
        failures.append("no position was searched by both engines")
    elif differing == 0:
        failures.append(
            f"{' and '.join(names)} searched all {shared} shared positions alike: "
            "the options that differ had no effect"
        )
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
    parser.add_argument("--options1", required=True)
    parser.add_argument("--engine2", required=True)
    parser.add_argument("--options2", required=True)
    args = parser.parse_args(argv)
    games = pgn.read_games(args.pgn)
    options = {
        args.engine1: parse_options(args.options1),
        args.engine2: parse_options(args.options2),
    }
    with open(args.log) as log:
        failures = check(log, games, args.output.read_text(), args.go, args.engine1, options)
    for failure in failures:
        print(f"canary FAIL: {failure}")
    if failures:
        return 1
    with open(args.log) as log:
        shared, differing = compare_searches(parse_log(log))
    print(
        f"canary passed: {len(games)} games, "
        f"{differing} of {shared} shared positions searched differently"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
