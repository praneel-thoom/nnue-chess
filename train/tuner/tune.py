"""Texel tuning of the piece-square tables of the handcrafted evaluation (docs/decisions.md D-047).

  python -m tuner.tune --run <dataset dir> --shard shard-n10 --out <new dir> [--fit-only]
  python -m tuner.tune --check-parity <dataset dir> --shard shard-n10 --part val --eval-dump <program>
  python -m tuner.tune --time-pass <dataset dir> --shard shard-n10 --part val

--run fits K with the present tables, then the tables once for each prior width, chooses the width by
the loss on val, writes the weights, and only then reads the test part for the overfitting check. The
new directory holds weights.json and report.txt, and pst_tables.hpp if the check passed. A run that
stops before the tables are final writes nothing. The test part can be read once in all: a run that
does so leaves data/test-reads/<SHA-256 of the test part>.json, and later runs on the same bytes,
wherever they are, stop at once. With --fit-only the run ends before the check, for repeating a fit.

--check-parity compares this program's evaluation with the engine's (tests/tools/eval_dump.cpp) on
every record. --time-pass measures one pass of the fit over the data and changes nothing.

Exit status: 0 done, 1 the held-out check failed or the evaluations differ, 2 the command was refused
or could not finish, a fit that does not converge included.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

from data.loader import Dataset
from tuner import fit, hce
from tuner.check import STANDARD_ERRORS, heldout_check
from tuner.sets import Sets
from tuner.tables import PIECES, read_header, table_hash, write_header

REPO = Path(__file__).resolve().parents[2]
HEADER = REPO / "src" / "eval" / "hce" / "pst_tables.hpp"

# Centipawns, fixed before any run and not extended because of a result.
PRIOR_WIDTHS = (10, 30, 100, 300)

BATCH = 8192  # a chunk's 384 float64 columns then take 25 MB
PHASE_GROUPS = ((0, 7), (8, 15), (16, 24))  # for the report
MOST_MOVED = 20


class Labels(NamedTuple):
    result: np.ndarray
    phase: np.ndarray


def labels(dataset: Dataset) -> Labels:
    parts = [(batch.result, hce.phases(batch)) for batch in dataset.batches(BATCH)]
    result, phase = (np.concatenate(column) for column in zip(*parts))
    return Labels(result.astype(np.float64), phase)


def evaluations(dataset: Dataset, tables: np.ndarray) -> np.ndarray:
    """The engine's integer scores. Every loss that decides something is computed from these."""
    return np.concatenate([hce.evaluate(batch, tables) for batch in dataset.batches(BATCH)])


def choose(losses: dict[int, float]) -> int:
    """The width with the lowest loss. A tie goes to the smaller one, nearer the present tables."""
    return min(losses, key=lambda width: (losses[width], width))


class Scored(NamedTuple):
    """One part, with its scores from the present and from the tuned tables."""

    labels: Labels
    present: np.ndarray
    tuned: np.ndarray

    def entropies(self, k: float) -> tuple[np.ndarray, np.ndarray]:
        result = self.labels.result
        return (
            fit.cross_entropy(self.present, result, k),
            fit.cross_entropy(self.tuned, result, k),
        )

    def squares(self, k: float) -> tuple[np.ndarray, np.ndarray]:
        result = self.labels.result
        return (
            (result - fit.probability(self.present, k)) ** 2,
            (result - fit.probability(self.tuned, k)) ** 2,
        )


def _change(name: str, present: np.ndarray, tuned: np.ndarray) -> str:
    before, after = present.mean(), tuned.mean()
    return f"{name}: present {before:.6f} tuned {after:.6f} change {after - before:+.6f}"


def loss_lines(name: str, scored: Scored, k: float) -> list[str]:
    entropy, squares = scored.entropies(k), scored.squares(k)
    lines = [
        _change(f"loss {name}, cross-entropy", *entropy),
        _change(f"loss {name}, squared error (decides nothing)", *squares),
    ]
    for low, high in PHASE_GROUPS:
        group = (scored.labels.phase >= low) & (scored.labels.phase <= high)
        if group.any():
            title = f"loss {name}, cross-entropy, phase {low} to {high}, {group.sum()} records"
            lines.append(_change(title, *(e[group] for e in entropy)))
    return lines


def gap_line(name: str, scored: Scored, train: Scored, k: float) -> str:
    present, tuned = (
        float(a.mean() - b.mean()) for a, b in zip(scored.entropies(k), train.entropies(k))
    )
    return f"gap {name} minus train, cross-entropy: present {present:+.6f} tuned {tuned:+.6f}"


def table_lines(present: np.ndarray, tuned: np.ndarray) -> list[str]:
    lines = []
    for piece, name in enumerate(PIECES):
        # A constant in a table is the same as piece value, so the two are shown added together.
        # Pawns can stand on 48 squares.
        squares = slice(8, 56) if name == "Pawn" else slice(None)
        means = [
            hce.PIECE_VALUES[piece] + tables[phase, piece, squares].mean()
            for tables in (present, tuned)
            for phase in (0, 1)
        ]
        lines.append(
            f"value plus mean entry, {name}: present mg {means[0]:.1f} eg {means[1]:.1f}"
            f" tuned mg {means[2]:.1f} eg {means[3]:.1f}"
        )
    moved = np.abs(tuned - present).ravel()
    # A stable sort, so entries that moved equally far keep the order of the tables.
    for at in np.argsort(-moved, kind="stable")[:MOST_MOVED]:
        phase, piece, square = np.unravel_index(at, present.shape)
        lines.append(
            f"moved: {PIECES[piece]} {('mg', 'eg')[phase]} {'abcdefgh'[square % 8]}{square // 8 + 1}"
            f" {present[phase, piece, square]} to {tuned[phase, piece, square]}"
        )
    return lines


def _git(*arguments: str) -> str:
    command = ["git", "-C", str(REPO), *arguments]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise ValueError(f"git {arguments[0]} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def source_commit() -> str:
    """The commit of this code. Raises if the code that runs is not the code of that commit, because
    the header and the report name it as the way to repeat the run."""
    changed = _git("status", "--porcelain", "--untracked-files=no")
    # A new file elsewhere does not matter, but one in the tuner could be imported by it.
    untracked = _git("ls-files", "--others", "--exclude-standard", "--full-name", "train/tuner")
    if changed or untracked:
        raise ValueError(f"commit these files first:\n{changed}\n{untracked}")
    return _git("rev-parse", "HEAD")


def run(directory: Path, shard: str, out: Path, fit_only: bool) -> int:
    if out.exists():
        raise ValueError(f"{out} exists; a run never overwrites another")
    sets = Sets(directory, shard)
    if not fit_only:
        # Now, and not after all the fitting for a check that cannot be done.
        sets.require_test_unread()
    commit = source_commit()
    report: list[str] = []

    def log(line: str) -> None:
        report.append(line)
        print(line, flush=True)

    present = read_header(HEADER.read_text())
    # Relative to train/, where the command runs, and without --out: a repeated run into another
    # directory must give the same header, byte for byte, and no local path belongs in it.
    where = os.path.relpath(Path(directory).resolve(), REPO / "train")
    origin = [
        f"command: python -m tuner.tune --run {where} --shard {shard}"
        + (" --fit-only" if fit_only else ""),
        f"tuner commit {commit}",
        *(f"input {shard}/{p}.bin sha256 {sets.sha256(p)}" for p in ("train", "val", "test")),
    ]
    for line in origin:
        log(line)
    log(f"python {platform.python_version()} numpy {np.__version__} on {platform.platform()}")
    log(f"present tables: table hash {table_hash(present)}")

    train, val = sets.open("train"), sets.open("val")
    games = sets.games("train")
    log(f"train: {len(train)} records, {games} games; val: {len(val)} records")
    train_labels, val_labels = labels(train), labels(val)
    train_present = evaluations(train, present)
    k = fit.fit_k(train_present, train_labels.result, games)
    # Fixed from here on. Fitted together with the tables, their common scale would be undetermined.
    log(f"K_hce {k:.4f}, fitted on train with the present tables")

    fits: dict[int, tuple[fit.TableFit, np.ndarray]] = {}
    losses: dict[int, float] = {}
    for width in PRIOR_WIDTHS:
        started = time.perf_counter()
        found = fit.fit_tables(lambda: train.batches(BATCH), games, k, present, width)
        rounded = np.rint(found.tables).astype(np.int64)  # ties to even
        entropy = fit.cross_entropy(evaluations(val, rounded), val_labels.result, k)
        fits[width], losses[width] = (found, rounded), float(entropy.mean())
        log(
            f"fit with prior width {width}: {found.iterations} iterations,"
            f" objective {found.objective:.6f}, val cross-entropy {losses[width]:.6f},"
            f" {time.perf_counter() - started:.1f} s"
        )
    width = choose(losses)
    found, tuned = fits[width]
    at_the_end = width in (PRIOR_WIDTHS[0], PRIOR_WIDTHS[-1])
    log(
        f"chosen: prior width {width}, the lowest val cross-entropy"
        + (", at the end of the grid, which is not extended" if at_the_end else "")
    )
    comment = [
        "Piece-square tables of the handcrafted evaluation, fitted to game results by",
        "train/tuner/tune.py (docs/decisions.md D-047). Written by that program; not to be edited.",
        "",
        *origin,
        f"K_hce {k:.4f}, prior width {width:g}",
        f"table hash {table_hash(tuned)}",
        "",
        "Values are centipawns, from the point of view of the piece's owner. Entry 8 * r + f is for",
        "file f (0 to 7 for a to h) and relative rank r, where 0 is the piece's own back rank. A",
        "white piece on square s (a1 = 0) reads entry s, a black piece entry s ^ 56.",
    ]
    header = write_header(tuned, comment)  # refuses an entry above the engine's limit

    train_scored = Scored(train_labels, train_present, evaluations(train, tuned))
    val_scored = Scored(val_labels, evaluations(val, present), evaluations(val, tuned))
    refitted = fit.fit_k(train_scored.tuned, train_labels.result, games)
    log(f"K refitted on the tuned tables: {refitted:.4f} (a check of the scale; nothing uses it)")
    for line in table_lines(present, tuned):
        log(line)
    log(f"tuned tables: table hash {table_hash(tuned)}")

    out.mkdir(parents=True)
    weights = out / "weights.json"
    contents = {
        "origin": origin,
        "k_hce": k,
        "prior_width": width,
        "table_hash": table_hash(tuned),
        "fitted": found.tables.tolist(),
        "rounded": tuned.tolist(),
    }
    weights.write_text(json.dumps(contents) + "\n")

    for name, scored in (("train", train_scored), ("val", val_scored)):
        for line in loss_lines(name, scored, k):
            log(line)
    log(gap_line("val", val_scored, train_scored, k))

    def finish() -> None:
        (out / "report.txt").write_text("".join(f"{line}\n" for line in report))

    if fit_only:
        log("held-out check: not run (--fit-only)")
        finish()
        return 0

    # The tables are final and on disk. Nothing below this line can change them.
    test, lengths = sets.open_test(weights, table_hash(tuned), commit)
    test_scored = Scored(labels(test), evaluations(test, present), evaluations(test, tuned))
    for line in loss_lines("test", test_scored, k):
        log(line)
    log(gap_line("test", test_scored, train_scored, k))
    before, after = test_scored.entropies(k)
    check = heldout_check(after - before, lengths)
    log(
        f"held-out check: games {check.games} records {check.records} d {check.mean:.8f}"
        f" SE {check.standard_error:.8f} d + {STANDARD_ERRORS} * SE {check.bound:.8f}"
    )
    log(f"held-out check: {'PASS' if check.passed else 'FAIL'}")
    if check.passed:
        (out / "pst_tables.hpp").write_text(header)
    else:
        log("no table header is written: these tables are not a candidate")
    finish()
    return 0 if check.passed else 1


def check_parity(directory: Path, shard: str, part: str, eval_dump: Path) -> int:
    sets = Sets(directory, shard)
    dataset = sets.open(part)  # checks the SHA-256 of the file that eval_dump reads next
    mine = evaluations(dataset, read_header(HEADER.read_text()))
    command = [str(eval_dump.resolve()), str(sets.path(part))]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise ValueError(f"eval_dump failed: {done.stderr.strip()}")
    engine = np.array(done.stdout.split(), dtype=np.int64)
    if len(engine) != len(mine):
        raise ValueError(f"eval_dump gave {len(engine)} scores for {len(mine)} records")
    different = np.flatnonzero(engine != mine)
    first = f", the first at record {different[0]}" if len(different) else ""
    print(f"{shard}/{part}: {len(mine)} records, {len(different)} differences{first}")
    return 1 if len(different) else 0


def time_pass(directory: Path, shard: str, part: str) -> int:
    sets = Sets(directory, shard)
    dataset = sets.open(part)
    present = read_header(HEADER.read_text())
    objective = fit.TableObjective(
        lambda: dataset.batches(BATCH), sets.games(part), fit.START_K, present, math.inf
    )
    started = time.perf_counter()
    objective.data(present)
    seconds = time.perf_counter() - started
    print(f"{shard}/{part}: one pass over {len(dataset)} records took {seconds:.3f} s")
    return 0


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tuner.tune")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path, metavar="DATASET")
    mode.add_argument("--check-parity", type=Path, metavar="DATASET")
    mode.add_argument("--time-pass", type=Path, metavar="DATASET")
    parser.add_argument("--shard", required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--part")
    parser.add_argument("--eval-dump", type=Path)
    args = parser.parse_args(arguments)
    if (args.run is None) != (args.out is None):
        parser.error("--out goes with --run")
    if args.fit_only and args.run is None:
        parser.error("--fit-only goes with --run")
    if (args.run is None) != (args.part is not None):
        parser.error("--part goes with --check-parity and --time-pass")
    if (args.check_parity is None) != (args.eval_dump is None):
        parser.error("--eval-dump goes with --check-parity")
    try:
        if args.run is not None:
            return run(args.run, args.shard, args.out, args.fit_only)
        if args.check_parity is not None:
            return check_parity(args.check_parity, args.shard, args.part, args.eval_dump)
        return time_pass(args.time_pass, args.shard, args.part)
    except (ValueError, OSError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
