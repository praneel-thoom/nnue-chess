"""Opening book: seeded shuffle and checks (run.sh check 2, D-023).

  python -m enginetools.book shuffle --book PINNED --seed N --out SHUFFLED
  python -m enginetools.book check --book PINNED --shuffled SHUFFLED --lock LOCK --pairs-max N

The shuffled copy is played in sequential order, so round k plays line k and no opening repeats
while the number of pairs stays within the line count.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from enginetools.common import read_key_values, sha256_file


def read_lines(path: Path) -> list[bytes]:
    data = path.read_bytes()
    lines = data.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    return lines


def position_key(line: bytes) -> bytes:
    """Board, side to move, castling and en passant: the first four FEN fields.

    Move counters and EPD opcodes are left out, so two lines that differ only there count as the
    same position.
    """
    fields = line.split()
    if len(fields) < 4:
        raise ValueError(f"not an EPD line: {line[:80]!r}")
    return b" ".join(fields[:4])


def randbelow(rng: random.Random, n: int) -> int:
    """Uniform integer in [0, n) by rejection sampling on getrandbits.

    Written out instead of calling random.shuffle or randrange, whose internals are not part of
    Python's compatibility promise. getrandbits on an integer-seeded Mersenne Twister is, so the
    same book and seed give the same file on any Python 3 version.
    """
    bits = n.bit_length()
    while True:
        r = rng.getrandbits(bits)
        if r < n:
            return r


def shuffled(lines: list[bytes], seed: int) -> list[bytes]:
    """Fisher-Yates (Durstenfeld) permutation driven by random.Random(seed)."""
    rng = random.Random(seed)
    out = list(lines)
    for i in range(len(out) - 1, 0, -1):
        j = randbelow(rng, i + 1)
        out[i], out[j] = out[j], out[i]
    return out


def duplicate_count(lines: list[bytes]) -> int:
    seen: set[bytes] = set()
    dups = 0
    for line in lines:
        key = position_key(line)
        if key in seen:
            dups += 1
        else:
            seen.add(key)
    return dups


def cmd_shuffle(args: argparse.Namespace) -> int:
    lines = read_lines(args.book)
    out = shuffled(lines, args.seed)
    args.out.write_bytes(b"\n".join(out) + b"\n")
    print(f"lines={len(out)}")
    print(f"shuffled_sha256={sha256_file(args.out)}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    lock = read_key_values(args.lock)
    failures = []
    book_sha = sha256_file(args.book)
    if book_sha != lock["book_sha256"]:
        failures.append(
            f"book SHA-256 {book_sha} differs from the lock file's {lock['book_sha256']}"
        )
    lines = read_lines(args.book)
    print(f"book_positions={len(lines)}")
    if str(len(lines)) != lock["book_positions"]:
        failures.append(f"book has {len(lines)} lines, the lock file says {lock['book_positions']}")
    if "count" not in args.skip and len(lines) < args.pairs_max:
        failures.append(f"book has {len(lines)} lines, fewer than pairs_max {args.pairs_max}")
    dups = duplicate_count(lines)
    print(f"duplicate_positions={dups}")
    if dups:
        failures.append(f"book has {dups} duplicate positions (first four FEN fields)")
    shuffled_sha = sha256_file(args.shuffled)
    if shuffled_sha != lock.get("shuffled_sha256"):
        failures.append(
            f"shuffled book SHA-256 {shuffled_sha} differs from the lock file's "
            f"{lock.get('shuffled_sha256')}"
        )
    for failure in failures:
        print(f"FAIL: {failure}", file=sys.stderr)
    if not failures:
        print("book check passed")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="enginetools.book")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("shuffle")
    p.add_argument("--book", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_shuffle)
    c = sub.add_parser("check")
    c.add_argument("--book", type=Path, required=True)
    c.add_argument("--shuffled", type=Path, required=True)
    c.add_argument("--lock", type=Path, required=True)
    c.add_argument("--pairs-max", type=int, required=True)
    c.add_argument("--skip", action="append", default=[], choices=["count"])
    c.set_defaults(func=cmd_check)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
