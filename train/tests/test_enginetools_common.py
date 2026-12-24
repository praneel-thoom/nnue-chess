import pytest

from enginetools import common, determinism, machine


def test_write_new_never_overwrites(tmp_path):
    dest = tmp_path / "2026-12-23-x.txt"
    assert common.write_new(dest, "one\n") == dest
    assert common.write_new(dest, "two\n") == tmp_path / "2026-12-23-x-2.txt"
    assert common.write_new(dest, "three\n") == tmp_path / "2026-12-23-x-3.txt"
    assert dest.read_text() == "one\n"
    assert (tmp_path / "2026-12-23-x-2.txt").read_text() == "two\n"


def test_machine_record_twice_keeps_both(tmp_path, monkeypatch):
    monkeypatch.setenv("ALLOW_PROTECTED", "1")
    monkeypatch.setattr(machine, "REPO", tmp_path)
    monkeypatch.setattr(machine, "describe", lambda: "# machine\n")
    machine.main(["--record"])
    machine.main(["--record"])
    written = {p.name for p in (tmp_path / "sprt" / "results").iterdir()}
    assert len(written) == 2
    assert {name.removeprefix(name[:11]) for name in written} == {"machine.txt", "machine-2.txt"}


def test_determinism_record_does_not_overwrite(tmp_path, monkeypatch):
    dest = tmp_path / "2026-12-23-determinism.txt"
    dest.write_text("stored\n")
    monkeypatch.setenv("ALLOW_PROTECTED", "1")
    out = determinism.record(dest, "new\n")
    assert out == tmp_path / "2026-12-23-determinism-2.txt"
    assert dest.read_text() == "stored\n"


def test_write_new_needs_a_suffix(tmp_path):
    with pytest.raises(ValueError):
        common.write_new(tmp_path / "noext", "x")
