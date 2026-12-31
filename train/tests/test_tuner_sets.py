"""Which data the tuner reads, and when: never the held-out set, and the test part once, after the
tables are final."""

import json

import numpy as np
import pytest
from tuner_samples import HEADER, play, random_records, write_dataset

from data.loader import make_batch
from tuner import hce, sets, tune
from tuner.tables import read_header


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
    assert chosen.games("train") == 4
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
def test_every_command_refuses_the_heldout_set(directory, opened, tmp_path, mode):
    extra = {"--run": ["--out", str(tmp_path / "out")]}.get(mode[0], ["--part", "val"])
    if mode[0] == "--check-parity":
        extra += ["--eval-dump", "unused"]
    with pytest.raises(SystemExit, match="heldout.*not a shard"):
        tune.main([*mode, str(directory), "--shard", "heldout", *extra])
    assert opened == [] and not (tmp_path / "out").exists()


def test_the_test_part_needs_final_tables_and_opens_once(directory, opened, tmp_path):
    chosen = sets.Sets(directory, "shard-n10")
    with pytest.raises(ValueError, match="final"):
        chosen.open("test")
    weights = tmp_path / "weights.json"
    with pytest.raises(ValueError, match="final"):
        chosen.open_test(weights)
    assert opened == []
    weights.write_text("{}")
    dataset, lengths = chosen.open_test(weights)
    assert len(dataset) == 40 and lengths.tolist() == [10, 10, 10, 10]
    with pytest.raises(ValueError, match="already"):
        chosen.open_test(weights)
    assert opened == ["shard-n10/test"]


def test_a_changed_games_table_is_refused(directory, tmp_path):
    path = directory / "shard-n10" / "test.games.npy"
    table = np.load(path)
    table[0, 2], table[1, 2] = 11, 9
    np.save(path, table)
    (tmp_path / "weights.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        sets.Sets(directory, "shard-n10").open_test(tmp_path / "weights.json")


def test_side_commands_refuse_the_test_part(directory, opened):
    for mode in (["--time-pass"], ["--check-parity"]):
        dump = ["--eval-dump", "unused"] if mode == ["--check-parity"] else []
        with pytest.raises(SystemExit, match="final"):
            tune.main([*mode, str(directory), "--shard", "shard-n10", "--part", "test", *dump])
    assert opened == []


def test_a_run_opens_the_test_part_after_the_tables_are_written(tmp_path, monkeypatch):
    # The other tests have draws only, for which no K exists. Here the results follow the scores.
    rng, parts = np.random.default_rng(2), {}
    present = read_header(HEADER.read_text())
    for name in ("train", "val", "test"):
        records = random_records(rng, 400)
        score = hce.evaluate(make_batch(records), present)
        parts[name] = play(rng, records, 1 / (1 + np.exp(-score / 250)))
    directory = write_dataset(tmp_path / "played", parts)
    out = tmp_path / "out"
    seen = []

    class Spy(sets.Dataset):
        def __init__(self, directory, name, part, equal_size=None):
            written = (out / "weights.json").exists() and (out / "weights.json").read_text()
            seen.append((name, part, equal_size, written))
            super().__init__(directory, name, part, equal_size)

    monkeypatch.setattr(sets, "Dataset", Spy)
    tune.main(["--run", str(directory), "--shard", "shard-n10", "--out", str(out)])
    assert [entry[:3] for entry in seen] == [
        ("shard-n10", "train", False),
        ("shard-n10", "val", None),
        ("shard-n10", "test", None),
    ]
    assert [entry[3] for entry in seen[:2]] == [False, False]
    # What was on disk when the test part was opened is what is there at the end.
    assert seen[2][3] == (out / "weights.json").read_text()
    assert np.shape(json.loads(seen[2][3])["rounded"]) == (2, 6, 64)


def test_an_existing_output_directory_is_refused_before_any_data_is_read(
    directory, opened, tmp_path
):
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(SystemExit, match="exists"):
        tune.main(["--run", str(directory), "--shard", "shard-n10", "--out", str(out)])
    assert opened == [] and list(out.iterdir()) == []
