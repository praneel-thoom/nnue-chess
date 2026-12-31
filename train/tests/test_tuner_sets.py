"""Which data the tuner reads, and when: never the held-out set, and the test part once in all, after
the tables are final."""

import json
import re
import shutil

import numpy as np
import pytest
from tuner_samples import HEADER, game_lengths, play, random_records, write_dataset

from data.loader import make_batch
from tuner import hce, sets, tune
from tuner.tables import read_header, table_hash

COMMIT = "c" * 40


@pytest.fixture(autouse=True)
def committed_source(monkeypatch):
    """A run refuses changed source files, which would stop these tests during every edit."""
    monkeypatch.setattr(tune, "source_commit", lambda: COMMIT)


@pytest.fixture(autouse=True)
def reads(tmp_path, monkeypatch):
    """The marker directory. Every test has its own, never the one of real runs."""
    monkeypatch.setattr(sets, "READS", tmp_path / "reads")
    return tmp_path / "reads"


@pytest.fixture
def directory(tmp_path):
    rng = np.random.default_rng(1)
    parts = {name: random_records(rng, 40) for name in ("train", "val", "test")}
    return write_dataset(tmp_path / "set", parts)


@pytest.fixture
def opened(monkeypatch):
    """The names of all sets opened, in order."""
    names = []

    class Spy(sets.Dataset):
        def __init__(self, directory, name, part, equal_size=None):
            names.append(f"{name}/{part}")
            super().__init__(directory, name, part, equal_size)

    monkeypatch.setattr(sets, "Dataset", Spy)
    return names


def test_opens_train_and_val_with_their_games(directory, opened):
    chosen = sets.Sets(directory, "shard-n10")
    assert len(chosen.open("train")) == len(chosen.open("val")) == 40
    assert chosen.games("train") == len(game_lengths(40)) == 9
    assert opened == ["shard-n10/train", "shard-n10/val"]


@pytest.mark.parametrize("shard", ["heldout", "Heldout", "shard-n10/../heldout", "", "shard-n11"])
def test_the_heldout_set_and_unknown_shards_are_refused(directory, opened, shard):
    with pytest.raises(ValueError, match="not a shard"):
        sets.Sets(directory, shard)
    assert opened == []


@pytest.mark.parametrize("part", ["heldout", "full", "common", "../heldout/common"])
def test_heldout_as_a_part_is_refused(directory, opened, part):
    with pytest.raises(ValueError):
        sets.Sets(directory, "shard-n10").open(part)
    assert opened == []


@pytest.mark.parametrize(
    "mode",
    [["--run"], ["--time-pass"], ["--check-parity"]],
    ids=lambda mode: mode[0].strip("-"),
)
def test_every_command_refuses_the_heldout_set(directory, opened, tmp_path, capsys, mode):
    extra = {"--run": ["--out", str(tmp_path / "out")]}.get(mode[0], ["--part", "val"])
    if mode[0] == "--check-parity":
        extra += ["--eval-dump", "unused"]
    assert tune.main([*mode, str(directory), "--shard", "heldout", *extra]) == 2
    assert re.search("heldout.*not a shard", capsys.readouterr().err)
    assert opened == [] and not (tmp_path / "out").exists()


def test_the_test_part_needs_final_tables_and_opens_once(directory, opened, tmp_path):
    chosen = sets.Sets(directory, "shard-n10")
    with pytest.raises(ValueError, match="final"):
        chosen.open("test")
    weights = tmp_path / "weights.json"
    with pytest.raises(ValueError, match="final"):
        chosen.open_test(weights, "ab12", COMMIT)
    assert opened == [] and not chosen.marker.exists()
    weights.write_text("{}")
    dataset, lengths = chosen.open_test(weights, "ab12", COMMIT)
    assert len(dataset) == 40 and lengths.tolist() == game_lengths(40).tolist()
    # Another process has another object. The file is what both see.
    for later in (chosen, sets.Sets(directory, "shard-n10")):
        with pytest.raises(ValueError, match="already read"):
            later.open_test(weights, "ab12", COMMIT)
        with pytest.raises(ValueError, match="already read"):
            later.require_test_unread()
    assert opened == ["shard-n10/test"]


def test_a_copy_of_a_read_test_part_is_refused(directory, opened, tmp_path):
    """The marker belongs to the bytes, not to the directory they are in."""
    copy = tmp_path / "copy"
    shutil.copytree(directory, copy)
    weights = tmp_path / "weights.json"
    weights.write_text("{}")
    sets.Sets(directory, "shard-n10").open_test(weights, "ab12", COMMIT)
    opened.clear()
    copied = sets.Sets(copy, "shard-n10")
    with pytest.raises(ValueError, match="already read"):
        copied.require_test_unread()
    with pytest.raises(ValueError, match="already read"):
        copied.open_test(weights, "ab12", COMMIT)
    assert opened == []


def test_another_test_part_is_not_refused(directory, tmp_path):
    other = write_dataset(
        tmp_path / "other",
        {name: random_records(np.random.default_rng(9), 40) for name in ("train", "val", "test")},
    )
    weights = tmp_path / "weights.json"
    weights.write_text("{}")
    sets.Sets(directory, "shard-n10").open_test(weights, "ab12", COMMIT)
    sets.Sets(other, "shard-n10").require_test_unread()


def test_the_marker_says_what_read_the_test_part(directory, reads, tmp_path):
    chosen = sets.Sets(directory, "shard-n10")
    assert chosen.marker == reads / f"{chosen.sha256('test')}.json"
    (tmp_path / "weights.json").write_text("{}")
    chosen.open_test(tmp_path / "weights.json", "ab12", COMMIT)
    marker = json.loads(chosen.marker.read_text())
    assert marker["test_sha256"] == chosen.sha256("test")
    assert (marker["table_hash"], marker["tuner_commit"]) == ("ab12", COMMIT)
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", marker["time"])


def test_the_marker_is_there_before_the_test_part_is_read(directory, tmp_path, monkeypatch):
    """A crash while reading leaves it, so the next read needs a decision."""

    def crash(*_):
        raise OSError("disk")

    monkeypatch.setattr(sets, "Dataset", crash)
    chosen = sets.Sets(directory, "shard-n10")
    (tmp_path / "weights.json").write_text("{}")
    with pytest.raises(OSError, match="disk"):
        chosen.open_test(tmp_path / "weights.json", "ab12", COMMIT)
    assert chosen.marker.exists()


def test_a_changed_games_table_is_refused(directory, tmp_path):
    path = directory / "shard-n10" / "test.games.npy"
    table = np.load(path)
    table[0, 2] += 1
    np.save(path, table)
    (tmp_path / "weights.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        sets.Sets(directory, "shard-n10").open_test(tmp_path / "weights.json", "ab12", COMMIT)


def test_side_commands_refuse_the_test_part(directory, opened, capsys):
    for mode in (["--time-pass"], ["--check-parity"]):
        dump = ["--eval-dump", "unused"] if mode == ["--check-parity"] else []
        code = tune.main([*mode, str(directory), "--shard", "shard-n10", "--part", "test", *dump])
        assert code == 2 and "final" in capsys.readouterr().err
    assert opened == []


@pytest.fixture
def played(tmp_path):
    """The other tests have draws only, for which no K exists. Here the results follow the scores."""
    rng, parts = np.random.default_rng(2), {}
    present = read_header(HEADER.read_text())
    for name in ("train", "val", "test"):
        records = random_records(rng, 400)
        score = hce.evaluate(make_batch(records), present)
        parts[name] = play(rng, records, 1 / (1 + np.exp(-score / 250)))
    return write_dataset(tmp_path / "played", parts)


def command(directory, out, *more) -> list[str]:
    return ["--run", str(directory), "--shard", "shard-n10", "--out", str(out), *more]


def test_a_run_opens_the_test_part_after_the_tables_are_written(played, tmp_path, monkeypatch):
    out = tmp_path / "out"
    marker = sets.Sets(played, "shard-n10").marker
    seen = []

    class Spy(sets.Dataset):
        def __init__(self, directory, name, part, equal_size=None):
            written = (out / "weights.json").exists() and (out / "weights.json").read_text()
            seen.append((name, part, equal_size, written, marker.exists()))
            super().__init__(directory, name, part, equal_size)

    monkeypatch.setattr(sets, "Dataset", Spy)
    assert tune.main(command(played, out)) in (0, 1)
    assert [entry[:3] for entry in seen] == [
        ("shard-n10", "train", False),
        ("shard-n10", "val", None),
        ("shard-n10", "test", None),
    ]
    assert [entry[3:] for entry in seen[:2]] == [(False, False), (False, False)]
    # What was on disk when the test part was opened is what is there at the end.
    assert seen[2][3] == (out / "weights.json").read_text()
    assert seen[2][4] is True
    rounded = np.array(json.loads(seen[2][3])["rounded"])
    assert rounded.shape == (2, 6, 64)
    assert json.loads(marker.read_text())["table_hash"] == table_hash(rounded)


def test_after_one_read_only_fits_are_possible(played, tmp_path, opened, capsys):
    assert tune.main(command(played, tmp_path / "one")) in (0, 1)
    marker = sets.Sets(played, "shard-n10").marker
    before = marker.read_text()
    opened.clear()
    capsys.readouterr()

    assert tune.main(command(played, tmp_path / "two")) == 2
    assert str(marker) in capsys.readouterr().err
    # Refused before any data was read, so before any fitting.
    assert opened == [] and not (tmp_path / "two").exists()

    assert tune.main(command(played, tmp_path / "three", "--fit-only")) == 0
    assert opened == ["shard-n10/train", "shard-n10/val"]
    assert marker.read_text() == before


def test_a_fit_alone_never_reads_the_test_part(played, reads, tmp_path, opened):
    out = tmp_path / "out"
    for part in ("test.bin", "test.games.npy"):
        (played / "shard-n10" / part).unlink()  # it is not even needed
    assert tune.main(command(played, out, "--fit-only")) == 0
    assert opened == ["shard-n10/train", "shard-n10/val"]
    assert not reads.exists()
    assert sorted(p.name for p in out.iterdir()) == ["report.txt", "weights.json"]
    report = (out / "report.txt").read_text().splitlines()
    assert "held-out check: not run (--fit-only)" in report
    assert not any("PASS" in line or "FAIL" in line or "loss test" in line for line in report)


def test_an_existing_output_directory_is_refused_before_any_data_is_read(
    directory, opened, tmp_path, capsys
):
    out = tmp_path / "out"
    out.mkdir()
    assert tune.main(command(directory, out)) == 2
    assert "exists" in capsys.readouterr().err
    assert opened == [] and list(out.iterdir()) == []
