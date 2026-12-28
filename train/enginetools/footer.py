"""Results footer recomputed from the PGN (D-023).

  python -m enginetools.footer --pgn P --log L --output O --book SHUFFLED --engine1 hce
      [--sprt "elo0=0 elo1=10 alpha=0.05 beta=0.05"] [--pairs-max N | --rounds N]
      [--book-start 1] [--abort-reason TEXT] [--record DEST --original RESULTS_FILE]

Prints `# footer ...` lines and a status. Exit 0 when the run is valid, 2 when it is aborted.

With --record (a recheck of a stored run, D-028), writes DEST, or DEST-2, ... if it exists,
with a header naming the command, the tool commit and the original results file, and refuses
(writes nothing) unless the PGN and engine log hash to the values in that file's footer and the
thread proof (uci options and options sent, from the log) is present. Needs ALLOW_PROTECTED=1.

Population: fastchess prints its counts at the moment it stops, so the population is the first P
pairs to complete in PGN order (completion order), P being the pair total of fastchess's final
report. Complete pairs after them, and unfinished or unpaired games, are listed separately and not
counted. Games still running at the stop never reach the PGN (fastchess writes a game, and prints
its Finished line, only when it was not interrupted and no stop is set), so they are found in the
runner output: Started without Finished. The verdict comes from the LLR and the bounds, never
from fastchess's "completed - H1 was accepted" line, which says H1 whenever the last scheduled
game ends inside the bounds.
"""

from __future__ import annotations

import argparse
import datetime
import re
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from enginetools import pgn
from enginetools.common import head_commit, require_protected, sha256_file, write_new
from enginetools.llr import Penta, bounds, llr, llr_exact, verdict

PTNML = re.compile(r"Ptnml\(0-2\): \[(\d+), (\d+), (\d+), (\d+), (\d+)\]")
LLR_LINE = re.compile(r"^LLR: (-?\d+\.\d+) ")
RESULTS_OF = re.compile(r"^Results of (\S+) vs (\S+) ")
BAD_TERMINATIONS = {"abandoned", "time forfeit", "illegal move"}
# fastchess 1.8.3 output formats (output_fastchess.hpp, tournament.cpp). Both game lines carry the
# game id; with two engines and -games 2, game 2R - 1 of round R has engine 1 as White.
STARTED = re.compile(r"^Started game (\d+) of \d+ \((\S+) vs (\S+)\)$")
FINISHED = re.compile(r"^Finished game (\d+) \((\S+) vs (\S+)\): (\S+) \{(.*)\}$")
NO_RECOVER = re.compile(r"Game (\d+) stalled / disconnected and no recover option set")
# One line per kind, always printed, so a zero is stated rather than implied. fastchess has no
# crash termination: a failed command or a process error (a crashed engine among them) is a
# disconnect, an isready timeout is a stall, and the PGN writes both as "abandoned". fastchess's
# exit lines "Crashed: N" are a per-player count of disconnect and stall losses that reached its
# tracker, not a separate crash count. Without the recover option, which run.sh does not pass, no
# such game reaches the tracker, so the count is always 0. None is shown (D-028).
TERMINATION_LINES = (
    ("time forfeit", "time forfeits"),
    ("illegal move", "illegal moves"),
    ("abandoned", "abandoned (disconnect or stall; fastchess counts crashes here)"),
    ("unterminated", "unterminated in the PGN"),
)


def parse_runner_output(text: str) -> dict:
    out: dict = {"started": {}, "finished": {}, "no_recover": []}
    for line in text.splitlines():
        m = STARTED.match(line)
        if m:
            out["started"][int(m.group(1))] = (m.group(2), m.group(3))
            continue
        m = FINISHED.match(line)
        if m:
            out["finished"][int(m.group(1))] = (m.group(2), m.group(3), m.group(4), m.group(5))
            continue
        m = NO_RECOVER.search(line)
        if m:
            out["no_recover"].append(int(m.group(1)))
        m = PTNML.search(line)
        if m:
            out["ptnml"] = [int(x) for x in m.groups()]
        m = LLR_LINE.match(line)
        if m:
            out["llr"] = m.group(1)
        m = RESULTS_OF.match(line)
        if m:
            out["first"] = m.group(1)
    return out


def book_lines(path: Path, count: int) -> list[str]:
    lines = []
    with open(path) as handle:
        for line in handle:
            if len(lines) >= count:
                break
            lines.append(" ".join(line.split()[:4]))
    return lines


def parse_sprt(text: str) -> dict[str, float]:
    """elo0, elo1, alpha, beta from the config's sprt field; the model must be logistic."""
    values: dict[str, float] = {}
    for item in text.split():
        key, _, value = item.partition("=")
        if key == "model":
            if value != "logistic":
                raise SystemExit(f"only the logistic model is recomputed, not {value}")
            continue
        values[key] = float(value)
    return values


def game_id(game: pgn.Game, engine1: str) -> int:
    """fastchess's game id: 2R - 1 when engine 1 has White in round R, else 2R."""
    return 2 * game.round - 1 if game.tags.get("White") == engine1 else 2 * game.round


def thread_proof(log_lines: Iterable[str]) -> tuple[list[str], list[str]]:
    """What each engine offered (its uci option lines) and was sent (setoption counts).

    This is the stored evidence for "one thread": the engine offers no Threads option, so
    fastchess cannot set one, and the log shows none was sent. It does not show how many threads
    the engine uses internally; that is D-021 (the search runs on the main thread).

    One pass that keeps only the distinct option texts: the log grows with the number of games.
    """
    from enginetools.canary import parse_log  # canary imports this module

    lines: list[str] = []
    missing: list[str] = []
    offered: dict[str, list[str]] = {}
    sent: dict[str, Counter[str]] = {}
    for _, name, direction, text in parse_log(log_lines):
        if name not in offered:
            offered[name], sent[name] = [], Counter()
        if direction == "--->" and text.startswith("option name ") and text not in offered[name]:
            offered[name].append(text)
        elif direction == "<---" and text.startswith("setoption "):
            sent[name][text] += 1
    if not offered:
        return lines, ["no engine traffic in the log"]
    names = sorted(offered)
    lines.append(
        "uci options (engine log): "
        + "; ".join(f"{n}: {' | '.join(offered[n]) or 'none'}" for n in names)
    )
    lines.append(
        "options sent (engine log): "
        + "; ".join(
            f"{n}: " + (", ".join(f"{t} x{c}" for t, c in sorted(sent[n].items())) or "none")
            for n in names
        )
    )
    threads = sum(
        c for n in names for t, c in sent[n].items() if t.startswith("setoption name Threads ")
    )
    lines.append(f"Threads sent: {threads or 'none'}")
    no_offer = [n for n in names if not offered[n]]
    no_sent = [n for n in names if not sent[n]]
    if len(names) < 2:
        missing.append(f"engine log names {len(names)} engine(s), expected 2")
    if no_offer:
        missing.append(f"no uci option replies from {', '.join(no_offer)}")
    if no_sent:
        missing.append(f"no setoption sent to {', '.join(no_sent)}")
    return lines, missing


def footer(args: argparse.Namespace) -> tuple[list[str], list[str]]:
    lines: list[str] = []
    aborts: list[str] = []
    if args.abort_reason:
        aborts.append(args.abort_reason)

    games = pgn.read_games(args.pgn) if args.pgn.exists() else []
    runner = parse_runner_output(args.output.read_text()) if args.output.exists() else {}
    report = pgn.pair_games(games, args.engine1)

    lines.append(f"games in PGN: {len(games)}")
    terms = Counter(g.termination or "(none)" for g in games)
    lines.append("terminations: " + ", ".join(f"{k} {v}" for k, v in sorted(terms.items())))
    bad = {k: v for k, v in terms.items() if k in BAD_TERMINATIONS}
    if bad:
        aborts.append("bad terminations: " + ", ".join(f"{k} {v}" for k, v in sorted(bad.items())))

    started, finished = runner.get("started", {}), runner.get("finished", {})
    in_pgn = {game_id(g, args.engine1) for g in games}
    # A stall or disconnect with no recover option stops fastchess: that game prints a Finished
    # line but is not written to the PGN, so the runner output is the only place it is named.
    unwritten_abandoned = sorted(set(runner.get("no_recover", [])) - in_pgn)
    for kind, label in TERMINATION_LINES:
        kind_games = [g for g in games if g.termination == kind]
        extra = unwritten_abandoned if kind == "abandoned" else []
        lines.append(f"{label}: {len(kind_games) + len(extra)}")
        for g in kind_games:
            gid = game_id(g, args.engine1)
            reason = finished[gid][3] if gid in finished else "no Finished line"
            lines.append(
                f"  game {gid} (round {g.round}, {g.tags.get('White')} vs {g.tags.get('Black')}): "
                f"{kind}, {reason}"
            )
        for gid in extra:
            white, black = (finished.get(gid) or started.get(gid) or ("?", "?"))[:2]
            lines.append(
                f"  game {gid} (round {(gid + 1) // 2}, {white} vs {black}): not in the PGN, "
                "stalled or disconnected with no recover option"
            )
    # Games interrupted by the stop never reach the PGN, so every abandoned game that is in the PGN,
    # and every game named by the no-recover line, is one the stop does not explain.
    unexplained = sorted(
        {game_id(g, args.engine1) for g in games if g.termination == "abandoned"}
        | set(unwritten_abandoned)
    )
    if unexplained:
        aborts.append(f"abandoned games the stop does not explain: {unexplained}")
    lines.append(f"cap hits (maxmoves draws): {terms.get('adjudication', 0)}")

    lines.append(f"duplicate openings: {report.duplicate_openings}")
    if report.duplicate_openings:
        aborts.append(f"{report.duplicate_openings} duplicate openings")
    aborts.extend(report.round_conflicts)

    # Round k plays line book_start + k - 1 of the shuffled book (sequential order).
    max_round = max((g.round for g in games), default=0)
    if args.book and max_round:
        expected = book_lines(args.book, args.book_start - 1 + max_round)
        # fastchess wraps to the start of a book that is too short (index modulo the line count),
        # so a round past the end replays an earlier opening.
        beyond = sorted({g.round for g in games if args.book_start - 2 + g.round >= len(expected)})
        if beyond:
            aborts.append(
                f"rounds {beyond[:10]} lie past the book's {len(expected)} lines (openings wrapped)"
            )
        wrong = [
            g.round
            for g in games
            if g.round not in beyond and expected[args.book_start - 2 + g.round] != g.opening
        ]
        lines.append(f"round to book line check: {'pass' if not wrong else 'FAIL'}")
        if wrong:
            aborts.append(
                f"openings differ from the book's line order in rounds {sorted(set(wrong))[:10]}"
            )

    if runner.get("first") and runner["first"] != args.engine1:
        aborts.append(f"runner reports {runner['first']} first, expected {args.engine1}")

    runner_pairs = sum(runner["ptnml"]) if "ptnml" in runner else None
    if runner_pairs is None:
        population = report.pairs
        extra_pairs: list = []
        aborts.append("no Ptnml line in the runner output")
    else:
        population = report.pairs[:runner_pairs]
        extra_pairs = report.pairs[runner_pairs:]
        if len(report.pairs) < runner_pairs:
            aborts.append(
                f"PGN has {len(report.pairs)} complete pairs, the runner reports {runner_pairs}"
            )
    counts = pgn.penta(population, args.engine1)
    lines.append(f"population: first {len(population)} complete pairs in completion order")
    lines.append(
        "pentanomial recount (LL, LD, WL, DD, WD, WW): "
        f"{counts.ll}, {counts.ld}, {counts.wl}, {counts.dd}, {counts.wd}, {counts.ww}"
    )
    lines.append(f"pentanomial recount as Ptnml(0-2): {counts.printed()}")
    if runner_pairs is not None:
        lines.append(f"runner Ptnml(0-2): {runner['ptnml']}")
        agree = counts.printed() == runner["ptnml"]
        lines.append(f"recount equals runner counts: {'yes' if agree else 'NO'}")
        if not agree:
            aborts.append("recounted pentanomial counts differ from the runner's")
    lines.append(f"complete pairs beyond the population: {len(extra_pairs)}")
    for a, b in extra_pairs:
        lines.append(f"  extra pair round {a.round}: {a.result}, {b.result}")
    lines.append(f"complete games whose pair is incomplete, not counted: {len(report.incomplete)}")
    for g in report.incomplete:
        lines.append(
            f"  round {g.round} {g.tags.get('White')}-{g.tags.get('Black')}: "
            f"{g.result} ({g.termination})"
        )
    running = sorted(set(started) - set(finished))
    lines.append(f"games started but not finished at the stop (not in the PGN): {len(running)}")
    for gid in running:
        white, black = started[gid]
        lines.append(f"  game {gid} ({white} vs {black}), round {(gid + 1) // 2}")
    # fastchess prints a Finished line exactly for the games it writes to the PGN, apart from a game
    # stopped with no recover option (Finished, not written); any other difference means a
    # truncated or misread file.
    expected_finished = len(games) + len(unwritten_abandoned)
    if len(finished) == expected_finished:
        lines.append(f"Finished game lines equal games in PGN: yes ({len(games)})")
    else:
        lines.append(
            f"Finished game lines equal games in PGN: NO ({len(finished)} Finished, "
            f"{len(games)} in PGN)"
        )
        aborts.append("Finished game lines and PGN games differ")

    if args.rounds is not None:
        if len(report.pairs) != args.rounds or report.incomplete:
            aborts.append(
                f"fixed rounds {args.rounds}: {len(report.pairs)} complete pairs, "
                f"{len(report.incomplete)} unfinished games"
            )
        if running:
            aborts.append(f"fixed rounds {args.rounds}: games started but not finished: {running}")
    elif report.incomplete and runner.get("llr") is None:
        aborts.append("unfinished games in a run without an SPRT stop")

    status_verdict = "fixed rounds, SPRT off"
    if args.sprt:
        params = parse_sprt(args.sprt)
        lower, upper = bounds(params["alpha"], params["beta"])
        runner_counts = (
            Penta(
                ll=runner["ptnml"][0],
                ld=runner["ptnml"][1],
                dd=runner["ptnml"][2],
                wd=runner["ptnml"][3],
                ww=runner["ptnml"][4],
            )
            if runner_pairs is not None
            else counts
        )
        from_runner = llr(runner_counts, params["elo0"], params["elo1"])
        from_recount = llr(counts, params["elo0"], params["elo1"])
        exact = llr_exact(counts, params["elo0"], params["elo1"])
        lines.append(f"LLR bounds: ({lower:.4f}, {upper:.4f})")
        lines.append(f"independent LLR from runner counts: {from_runner:.6f}")
        lines.append(f"independent LLR from recount: {from_recount:.6f}")
        lines.append(f"LLR with theta solved exactly (information): {exact:.6f}")
        printed = runner.get("llr")
        lines.append(f"runner LLR (printed): {printed}")
        if printed is None:
            aborts.append("no LLR line in the runner output")
        elif f"{from_runner:.2f}" != printed or f"{from_recount:.2f}" != printed:
            aborts.append(f"independent LLR differs from the runner's {printed}")
        v = verdict(from_runner, params["alpha"], params["beta"])
        if v == "continue":
            if args.pairs_max is not None and runner_pairs == args.pairs_max:
                status_verdict = "inconclusive (pairs_max reached)"
            else:
                status_verdict = "no verdict (stopped inside the bounds)"
        else:
            status_verdict = f"{v} accepted"

    if args.log and args.log.exists():
        with open(args.log) as log:
            proof_lines, proof_missing = thread_proof(log)
    else:
        proof_lines, proof_missing = thread_proof(())
    lines.extend(proof_lines)
    if proof_missing:
        aborts.append("thread proof missing: " + "; ".join(proof_missing))

    for name, path in (("PGN", args.pgn), ("engine log", args.log)):
        digest = sha256_file(path) if path and path.exists() else "missing"
        lines.append(f"{name} SHA-256: {digest}")
    lines.append(f"verdict (from LLR and bounds): {status_verdict}")
    return lines, aborts


def recheck_header(args: argparse.Namespace, argv: list[str]) -> list[str]:
    """Refuse unless the run's files are the ones the original results file hashed."""
    require_protected(str(args.record))
    if not args.original or not args.original.exists():
        raise SystemExit("refused: --record needs --original, the stored results file")
    stored = {}
    for line in args.original.read_text().splitlines():
        for name in ("PGN", "engine log"):
            prefix = f"# footer {name} SHA-256: "
            if line.startswith(prefix):
                stored[name] = line[len(prefix) :]
    for name, path in (("PGN", args.pgn), ("engine log", args.log)):
        actual = sha256_file(path) if path and path.exists() else "missing"
        if stored.get(name) != actual:
            raise SystemExit(
                f"refused: {name} SHA-256 {actual} differs from {args.original.name}'s "
                f"{stored.get(name, '(none)')}"
            )
    command = "uv run --frozen --no-sync --offline python -m enginetools.footer " + " ".join(
        f"'{a}'" if " " in a else a for a in argv
    )
    return [
        f"# Recheck of {args.original.name} with the current footer",
        f"# date: {datetime.datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"# tool commit: {head_commit()} (train/enginetools/footer.py)",
        f"# command (from train/): {command}",
        f"# run directory: {args.pgn.parent}",
        "# PGN and engine log SHA-256 equal the original footer's: yes",
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="enginetools.footer")
    parser.add_argument("--pgn", type=Path, required=True)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--book", type=Path)
    parser.add_argument("--book-start", type=int, default=1)
    parser.add_argument("--engine1", required=True)
    parser.add_argument("--sprt")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pairs-max", type=int)
    group.add_argument("--rounds", type=int)
    parser.add_argument("--abort-reason")
    parser.add_argument("--record", type=Path)
    parser.add_argument("--original", type=Path)
    raw = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(raw)
    header = recheck_header(args, raw) if args.record else []
    lines, aborts = footer(args)
    out = [f"# footer {line}" for line in lines]
    if aborts:
        out.append("# footer status: ABORTED")
        out += [f"# footer abort reason: {reason}" for reason in aborts]
    else:
        out.append("# footer status: valid")
    print("\n".join(out))
    if args.record:
        missing = [a for a in aborts if a.startswith("thread proof missing")]
        if missing:
            raise SystemExit(f"refused: not recording a recheck without the {missing[0]}")
        written = write_new(args.record, "\n".join(header + out) + "\n")
        print(f"recorded {written}")
    return 2 if aborts else 0


if __name__ == "__main__":
    sys.exit(main())
