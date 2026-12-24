"""Machine description for SPRT and benchmark records.

  python -m enginetools.machine [--record]

With --record, writes sprt/results/YYYY-MM-DD-machine.txt, or -2, -3, ... if that exists (needs
ALLOW_PROTECTED=1).
"""

from __future__ import annotations

import argparse
import datetime
import subprocess
import sys

from enginetools.common import REPO, head_commit, require_protected, write_new

SYSCTL_KEYS = [
    "hw.model",
    "machdep.cpu.brand_string",
    "hw.memsize",
    "hw.nperflevels",
    "hw.perflevel0.name",
    "hw.perflevel0.physicalcpu",
    "hw.perflevel1.name",
    "hw.perflevel1.physicalcpu",
]


def run(cmd: list[str]) -> str:
    done = subprocess.run(cmd, check=False, capture_output=True, text=True)
    return (done.stdout + done.stderr).rstrip()


def describe() -> str:
    lines = [
        f"# date: {datetime.datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"# commit: {head_commit()}",
        "# command: uv run --frozen --no-sync --offline python -m enginetools.machine --record",
        f"$ sysctl {' '.join(SYSCTL_KEYS)}",
    ]
    for key in SYSCTL_KEYS:
        lines.append(run(["sysctl", key]))
    lines.append("$ sw_vers")
    lines.append(run(["sw_vers"]))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="enginetools.machine")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args(argv)
    text = describe()
    print(text, end="")
    if args.record:
        out = REPO / "sprt" / "results" / f"{datetime.date.today().isoformat()}-machine.txt"
        require_protected(str(out))
        out.parent.mkdir(parents=True, exist_ok=True)
        written = write_new(out, text)
        print(f"recorded {written.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
