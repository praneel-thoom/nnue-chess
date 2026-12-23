import random

import pytest

from enginetools import book

LINES = [
    b"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    b"rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    b"rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1",
    b"rnbqkbnr/ppp1pppp/8/3p4/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2",
    b"rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq - 0 1",
]


def write_lock(path, book_path, shuffled_path, positions):
    path.write_text(
        f"book_sha256={book.sha256_file(book_path)}\n"
        f"book_positions={positions}\n"
        f"shuffled_sha256={book.sha256_file(shuffled_path)}\n"
    )


def test_same_seed_same_permutation():
    lines = [f"line {i}".encode() for i in range(1000)]
    a = book.shuffled(lines, 20261223)
    b = book.shuffled(lines, 20261223)
    assert a == b
    assert sorted(a) == sorted(lines)
    assert a != lines
    assert book.shuffled(lines, 1) != a


def test_shuffle_pinned_values():
    # Pins the algorithm itself: a change to randbelow or the loop changes this order, and with it
    # every shuffled book hash recorded in a lock file.
    lines = [bytes([65 + i]) for i in range(8)]
    assert b"".join(book.shuffled(lines, 20261223)) == b"HCDGAFEB"
    rng = random.Random(7)
    assert [book.randbelow(rng, 10) for _ in range(5)] == [5, 2, 6, 0, 1]


def test_duplicate_differing_only_in_counters_or_opcodes():
    dup = LINES[0].rsplit(b" ", 2)[0] + b' 3 9 c0 "x";'
    assert book.duplicate_count(LINES) == 0
    assert book.duplicate_count([*LINES, dup]) == 1
    assert book.position_key(dup) == book.position_key(LINES[0])


def test_short_line_rejected():
    with pytest.raises(ValueError):
        book.position_key(b"8/8/8 w")


def test_check_passes_and_fails(tmp_path, capsys):
    src = tmp_path / "book.epd"
    src.write_bytes(b"\n".join(LINES) + b"\n")
    out = tmp_path / "shuffled.epd"
    assert book.main(["shuffle", "--book", str(src), "--seed", "5", "--out", str(out)]) == 0
    lock = tmp_path / "lock"
    write_lock(lock, src, out, len(LINES))
    args = ["check", "--book", str(src), "--shuffled", str(out), "--lock", str(lock)]
    assert book.main([*args, "--pairs-max", "5"]) == 0
    assert book.main([*args, "--pairs-max", "6"]) == 1
    assert book.main([*args, "--pairs-max", "6", "--skip", "count"]) == 0

    dup = tmp_path / "dup.epd"
    dup.write_bytes(b"\n".join([*LINES, LINES[1].replace(b" 0 2", b" 5 7")]) + b"\n")
    write_lock(lock, dup, out, len(LINES) + 1)
    assert (
        book.main(
            [
                "check",
                "--book",
                str(dup),
                "--shuffled",
                str(out),
                "--lock",
                str(lock),
                "--pairs-max",
                "1",
            ]
        )
        == 1
    )
    assert "duplicate" in capsys.readouterr().err

    write_lock(lock, src, src, len(LINES))
    assert book.main([*args, "--pairs-max", "1"]) == 1
