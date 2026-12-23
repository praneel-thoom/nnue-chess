"""Results footer recomputed from the PGN (D-023).

  python -m enginetools.footer --pgn P --log L --output O --book SHUFFLED --engine1 hce
      [--sprt "elo0=0 elo1=10 alpha=0.05 beta=0.05"] [--pairs-max N | --rounds N]
      [--book-start 1] [--abort-reason TEXT]

Prints `# footer ...` lines and a status. Exit 0 when the run is valid, 2 when it is aborted.

Population: fastchess prints its counts at the moment it stops, so the population is the first P
pairs to complete in PGN order (completion order), P being the pair total of fastchess's final
report. Complete pairs after them, and unfinished or unpaired games, are listed separately and not
counted. The verdict comes from the LLR and the bounds, never from fastchess's "completed - H1 was
accepted" line, which says H1 whenever the last scheduled game ends inside the bounds.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

from enginetools import pgn
from enginetools.common import sha256_file
from enginetools.llr import Penta, bounds, llr, llr_exact, verdict

PTNML = re.compile(r"Ptnml\(0-2\): \[(\d+), (\d+), (\d+), (\d+), (\d+)\]")
LLR_LINE = re.compile(r"^LLR: (-?\d+\.\d+) ")
RESULTS_OF = re.compile(r"^Results of (\S+) vs (\S+) ")
BAD_TERMINATIONS = {"abandoned", "time forfeit", "illegal move"}


def parse_runner_output(text: str) -> dict:
    out: dict = {}
    for line in text.splitlines():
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
    lines.append(f"cap hits (maxmoves draws): {terms.get('adjudication', 0)}")
    bad = {k: v for k, v in terms.items() if k in BAD_TERMINATIONS}
    if bad:
        aborts.append("bad terminations: " + ", ".join(f"{k} {v}" for k, v in sorted(bad.items())))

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
    lines.append(f"unfinished or unpaired games, not counted: {len(report.incomplete)}")
    for g in report.incomplete:
        lines.append(
            f"  round {g.round} {g.tags.get('White')}-{g.tags.get('Black')}: "
            f"{g.result} ({g.termination})"
        )

    if args.rounds is not None:
        if len(report.pairs) != args.rounds or report.incomplete:
            aborts.append(
                f"fixed rounds {args.rounds}: {len(report.pairs)} complete pairs, "
                f"{len(report.incomplete)} unfinished games"
            )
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

    for name, path in (("PGN", args.pgn), ("engine log", args.log)):
        digest = sha256_file(path) if path and path.exists() else "missing"
        lines.append(f"{name} SHA-256: {digest}")
    lines.append(f"verdict (from LLR and bounds): {status_verdict}")
    return lines, aborts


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
    args = parser.parse_args(argv)
    lines, aborts = footer(args)
    for line in lines:
        print(f"# footer {line}")
    if aborts:
        print("# footer status: ABORTED")
        for reason in aborts:
            print(f"# footer abort reason: {reason}")
        return 2
    print("# footer status: valid")
    return 0


if __name__ == "__main__":
    sys.exit(main())
