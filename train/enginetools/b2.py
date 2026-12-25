"""Benchmark B2 (spec Section 8), extended to HCE against Material (D-023).

  python -m enginetools.b2 [--runs 20] [--record]

Runs on build-match/engine as built by `sprt/run.sh --preflight` at the current HEAD. Refuses unless
the tree is clean (run.sh check 5), BUILD_INFO's commit equals HEAD and the binary's SHA-256 equals
BUILD_INFO's. For each run: a fresh engine process, Hash 16, the evaluator under test, then for each
of the 16 positions of `engine bench`: ucinewgame, position fen, go depth <bench depth>, with nodes
and time from the last info line. Runs alternate HCE, Material, HCE, ... so that thermal drift falls
on both. Statistic: total nodes over total time per run; median and IQR per evaluator, and the
ratio of the medians. Each HCE node count must equal the matching `engine bench` line (same depth,
table size and cleared table); a mismatch stops the driver.

With --record, writes bench/results/YYYY-MM-DD-b2-evaluator-nps.txt, or -2, -3, ... if that exists
(needs ALLOW_PROTECTED=1), and
refuses if `pmset -g batt` reports Battery Power before or after the runs: spec Section 8 asks for
wall power, and on battery macOS may lower clocks, which moves nps but not node counts.
"""

from __future__ import annotations

import argparse
import datetime
import re
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from enginetools.common import (
    REPO,
    head_commit,
    require_protected,
    sha256_file,
    tree_problems,
    write_new,
)

BENCH_LINE = re.compile(r"^bench (\d+)/(\d+) depth (\d+) nodes (\d+) .* fen (.+)$")
HASH_MIB = 16


@dataclass(frozen=True)
class BenchPosition:
    fen: str
    depth: int
    nodes: int


def repository_relative(text: str, repo: Path, home: Path | None = None) -> str:
    """`text` with the repository's absolute path made relative: "." for the repository itself.

    sprt/run.sh writes BUILD_INFO's configure line with absolute paths, which name the home
    directory; the stored record keeps paths repository-relative. Only whole paths match: one that
    starts after a space or "=" and ends at a "/", a space or the end, so a sibling such as
    <repo>-runs is left as it is. Any home path still left (another spelling of the repository, as
    through a symlink, or a path outside it) becomes "~".
    """
    start = r"(?<![^\s=])"
    root = re.escape(str(repo))
    text = re.sub(start + root + r"/(?=\S)", "", text)
    text = re.sub(start + root + r"(?=\s|$)", ".", text)
    home = Path.home() if home is None else home
    return re.sub(start + re.escape(str(home)) + r"(?=/|\s|$)", "~", text)


def read_build_info(path: Path) -> dict[str, str]:
    info = {}
    for line in path.read_text().splitlines():
        key, _, value = line.partition(": ")
        info[key] = value
    return info


def verify_build(build_dir: Path, head: str) -> dict[str, str]:
    """The binary must be the one run.sh built at HEAD (by commit and by hash)."""
    info_path = build_dir / "BUILD_INFO"
    if not info_path.exists():
        raise SystemExit(f"refused: {info_path} missing; run sprt/run.sh --preflight first")
    info = read_build_info(info_path)
    if info.get("commit") != head:
        raise SystemExit(f"refused: BUILD_INFO commit {info.get('commit')} is not HEAD {head}")
    actual = sha256_file(build_dir / "engine")
    if info.get("binary_sha256") != actual:
        raise SystemExit(
            f"refused: engine SHA-256 {actual} differs from BUILD_INFO's {info.get('binary_sha256')}"
        )
    return info


def parse_bench(text: str) -> list[BenchPosition]:
    out = []
    for line in text.splitlines():
        m = BENCH_LINE.match(line)
        if m:
            out.append(BenchPosition(m.group(5), int(m.group(3)), int(m.group(4))))
    return out


def bench_positions(engine: Path) -> list[BenchPosition]:
    """The 16 positions, depths and node counts of `engine bench` (a seam for the main() tests)."""
    bench_out = subprocess.run([str(engine), "bench"], capture_output=True, text=True, check=True)
    positions = parse_bench(bench_out.stdout)
    if len(positions) != 16:
        raise SystemExit(f"expected 16 bench positions, found {len(positions)}")
    return positions


def parse_info(line: str) -> tuple[int, int] | None:
    """(nodes, time in ms) from a UCI info line, or None if it has neither."""
    tokens = line.split()
    if not tokens or tokens[0] != "info":
        return None
    values = {}
    for key in ("nodes", "time"):
        if key in tokens:
            values[key] = int(tokens[tokens.index(key) + 1])
    if len(values) != 2:
        return None
    return values["nodes"], values["time"]


class Engine:
    def __init__(self, path: Path):
        self.proc = subprocess.Popen(
            [str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )

    def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def until(self, prefix: str) -> list[str]:
        assert self.proc.stdout is not None
        lines = []
        for raw in self.proc.stdout:
            line = raw.strip()
            lines.append(line)
            if line.startswith(prefix):
                return lines
        raise RuntimeError(f"engine exited before {prefix!r}")

    def close(self) -> None:
        self.send("quit")
        self.proc.wait(timeout=10)


def one_run(
    engine_path: Path, evaluator: str, positions: list[BenchPosition]
) -> list[tuple[int, int]]:
    engine = Engine(engine_path)
    try:
        engine.send("uci")
        engine.until("uciok")
        engine.send(f"setoption name Hash value {HASH_MIB}")
        engine.send(f"setoption name Evaluator value {evaluator}")
        engine.send("isready")
        for line in engine.until("readyok"):
            if line.startswith("info string error"):
                raise RuntimeError(line)
        results = []
        for pos in positions:
            engine.send("ucinewgame")
            engine.send("isready")
            engine.until("readyok")
            engine.send(f"position fen {pos.fen}")
            engine.send(f"go depth {pos.depth}")
            last = None
            for line in engine.until("bestmove"):
                parsed = parse_info(line)
                if parsed:
                    last = parsed
            if last is None:
                raise RuntimeError(f"no info line for {pos.fen}")
            results.append(last)
        return results
    finally:
        engine.close()


def nps(results: list[tuple[int, int]]) -> float:
    nodes = sum(n for n, _ in results)
    ms = sum(t for _, t in results)
    return nodes * 1000.0 / ms


def summary(values: list[float]) -> tuple[float, float, float, float]:
    """Median, first and third quartile ("inclusive" method), IQR."""
    q1, med, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return med, q1, q3, q3 - q1


def power_source(pmset_batt: str) -> str:
    """The source named on pmset's first line ("Now drawing from 'AC Power'"), or "unknown"."""
    m = re.search(r"Now drawing from '([^']+)'", pmset_batt)
    return m.group(1) if m else "unknown"


def refuse_on_battery(pmset_batt: str, when: str) -> None:
    if power_source(pmset_batt) == "Battery Power":
        raise SystemExit(
            f"refused: pmset -g batt reports Battery Power {when}; B2 needs wall power"
        )


def shell(cmd: list[str]) -> str:
    done = subprocess.run(cmd, check=False, capture_output=True, text=True)
    return (done.stdout + done.stderr).rstrip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="enginetools.b2")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--build-dir", type=Path, default=REPO / "build-match")
    args = parser.parse_args(argv)
    if args.runs < 20 or args.runs % 2:
        raise SystemExit("refused: at least 20 runs, an even number (10 or more per evaluator)")
    out_path = (
        REPO / "bench" / "results" / f"{datetime.date.today().isoformat()}-b2-evaluator-nps.txt"
    )
    if args.record:
        require_protected(str(out_path))
    problems = tree_problems()
    if problems:
        raise SystemExit("refused: the tree is not clean:\n" + "\n".join(problems))
    head = head_commit()
    info = verify_build(args.build_dir, head)
    engine = args.build_dir / "engine"

    positions = bench_positions(engine)

    pmset_before = shell(["pmset", "-g", "batt"])
    if args.record:
        refuse_on_battery(pmset_before, "before the runs")

    command = "uv run --frozen --no-sync --offline python -m enginetools.b2 --runs " + str(
        args.runs
    )
    if args.record:
        command += " --record"
    header = [
        f"# date: {datetime.datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"# commit: {head}",
        f"# binary: {engine.relative_to(REPO)} SHA-256 {info['binary_sha256']} (equals BUILD_INFO)",
        (
            f"# machine: {shell(['sysctl', '-n', 'hw.model'])}, "
            f"{shell(['sysctl', '-n', 'machdep.cpu.brand_string'])}"
        ),
        "# os: " + " ".join(shell(["sw_vers"]).split()),
        f"# compiler: {info.get('compiler_version', '?')} ({info.get('compiler', '?')})",
        f"# configure: {repository_relative(info.get('configure', '?'), REPO)}",
        (
            f"# options: Hash {HASH_MIB} MiB; Evaluator alternated HCE, Material, ... ; "
            f"positions and depth from `engine bench` ({len(positions)} positions, depth "
            f"{positions[0].depth})"
        ),
        f"# command (from train/): {command}",
        (
            "# statistic: per run, total nodes * 1000 / total engine-reported time in ms over the "
            "16 positions; median and IQR (quartiles, inclusive method) per evaluator"
        ),
        f"# power: {power_source(pmset_before)} (pmset -g batt before the runs)",
        "# pmset -g batt (before): " + " | ".join(pmset_before.splitlines()),
        "# uptime (before): " + shell(["uptime"]),
    ]
    print("\n".join(header), flush=True)

    body = []
    per_eval: dict[str, list[float]] = {"HCE": [], "Material": []}
    for i in range(args.runs):
        evaluator = "HCE" if i % 2 == 0 else "Material"
        results = one_run(engine, evaluator, positions)
        if evaluator == "HCE":
            for pos, (nodes, _) in zip(positions, results):
                if nodes != pos.nodes:
                    raise SystemExit(
                        f"HCE node count {nodes} differs from bench's {pos.nodes} for {pos.fen}"
                    )
        value = nps(results)
        per_eval[evaluator].append(value)
        nodes = sum(n for n, _ in results)
        ms = sum(t for _, t in results)
        detail = " ".join(f"{n}/{t}" for n, t in results)
        line = (
            f"run {i + 1:2d} {evaluator:8s} nodes {nodes} time_ms {ms} nps {value:.0f} | {detail}"
        )
        body.append(line)
        print(line, flush=True)

    pmset_after = shell(["pmset", "-g", "batt"])
    footer = [
        "# HCE node counts equal the engine bench lines in every HCE run: yes",
        f"# power: {power_source(pmset_after)} (pmset -g batt after the runs)",
        "# pmset -g batt (after): " + " | ".join(pmset_after.splitlines()),
        "# uptime (after): " + shell(["uptime"]),
    ]
    medians = {}
    for evaluator, values in per_eval.items():
        med, q1, q3, iqr = summary(values)
        medians[evaluator] = med
        footer.append(
            f"# {evaluator}: runs {len(values)}, median nps {med:.0f}, Q1 {q1:.0f}, Q3 {q3:.0f}, "
            f"IQR {iqr:.0f}"
        )
    ratio = medians["HCE"] / medians["Material"]
    footer.append(f"# ratio of medians, HCE / Material: {ratio:.3f}")
    print("\n".join(footer))
    if args.record:
        refuse_on_battery(pmset_after, "after the runs")
        written = write_new(out_path, "\n".join(header + body + footer) + "\n")
        print(f"recorded {written.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
