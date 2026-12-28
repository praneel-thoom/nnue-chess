"""The whole build on small shards: splits, equal size, the common held-out subset, refusals."""

import hashlib
import json

import numpy as np
import pytest
from data_samples import (
    B_OTHER_CLOCKS,
    E_BLACK,
    A,
    B,
    C,
    D,
    E,
    G,
    encode_rows,
    plain_key,
    random_position,
    random_shard,
    rows_run,
    split_records,
    write_run,
)

from data import build, split
from data.loader import Dataset
from data.records import RECORD

NAMES = ("shard-n5", "shard-n10", "shard-d3")


def run_build(root, runs, out="set", write=True):
    sources = [build.Source(name, *paths) for name, paths in runs.items()]
    return build.build(
        sources[:-1], sources[-1], root / out, root / "heldout-common.txt", write_common=write
    )


@pytest.fixture
def random_runs(tmp_path):
    """Four runs over one pool of positions, game indices crossing 65,536, each with a shard 1."""
    rng = np.random.default_rng(5)
    pool = [random_position(rng) for _ in range(9000)]
    runs, raw = {}, {}
    for name, games in zip((*NAMES, "heldout"), (420, 400, 460, 150)):
        data, index = random_shard(rng, pool, games, first_game=65300)
        overshoot = random_shard(rng, pool, 5, first_game=index[-1] + 1)
        runs[name] = write_run(tmp_path, name, [(data, index), overshoot])
        raw[name] = list(zip(index, split_records(data)))
    return tmp_path, runs, raw


def read_part(out, name, part):
    """(full game index, record) for each record, through the games table."""
    data = split_records((out / name / f"{part}.bin").read_bytes())
    rows = []
    for game, first, count in np.load(out / name / f"{part}.games.npy").tolist():
        assert first == len(rows)
        rows += [(game, r) for r in data[first : first + count]]
    assert len(rows) == len(data)
    assert all(int.from_bytes(r[30:32], "little") == game % 65536 for game, r in rows)
    return rows


def first_occurrences(rows):
    seen = {}
    for game, record in rows:
        seen.setdefault(plain_key(record), (game, record))
    return list(seen.values())


def keys_of(rows):
    return {plain_key(record) for _, record in rows}


def test_splits_share_no_game_and_no_position(random_runs):
    root, runs, raw = random_runs
    run_build(root, runs)
    for name in NAMES:
        parts = [read_part(root / "set", name, part) for part in split.SPLITS]
        assert all(parts)
        games = [{game for game, _ in rows} for rows in parts]
        # The split comes from the full index, not from the stored 16 bits.
        for number, found in enumerate(games):
            assert (split.split_of(np.array(sorted(found))) == number).all()
        assert max(max(found) for found in games) > 65536
        keys = [keys_of(rows) for rows in parts]
        for i, j in ((0, 1), (0, 2), (1, 2)):
            assert not games[i] & games[j]
            assert not keys[i] & keys[j]
        # Together they are exactly the first occurrences, each with its own bytes.
        assert sorted(row for rows in parts for row in rows) == sorted(first_occurrences(raw[name]))


def test_equal_size_uses_the_smallest_train_set(random_runs):
    root, runs, _ = random_runs
    info = run_build(root, runs)
    full = {name: read_part(root / "set", name, "train") for name in NAMES}
    target = min(len(rows) for rows in full.values())
    assert info["equal_size"]["target"] == target
    for name in NAMES:
        n = len(Dataset(root / "set", name, "train", equal_size=True))
        assert n == info["equal_size"][name]["records"] <= target
        assert info["equal_size"][name]["games"] == len({game for game, _ in full[name][:n]})
        if n < len(full[name]):
            following = full[name][n][0]
            assert full[name][n - 1][0] != following  # a game boundary
            assert n + sum(game == following for game, _ in full[name]) > target
    assert target in [info["equal_size"][name]["records"] for name in NAMES]


def test_common_subset_is_absent_from_every_whole_shard(random_runs):
    root, runs, raw = random_runs
    info = run_build(root, runs)
    whole = {name: keys_of(raw[name]) for name in NAMES}
    train_rows = {name: read_part(root / "set", name, "train") for name in NAMES}
    train = {name: keys_of(rows) for name, rows in train_rows.items()}
    equal = {
        name: keys_of(rows[: info["equal_size"][name]["records"]])
        for name, rows in train_rows.items()
    }
    full = first_occurrences(raw["heldout"])
    union, train_union = set().union(*whole.values()), set().union(*train.values())
    expected = [(game, r) for game, r in full if plain_key(r) not in union]
    # Some held-out positions occur only in validation or test parts; they are left out too.
    assert len(expected) < sum(plain_key(r) not in train_union for _, r in full)
    assert read_part(root / "set", "heldout", "full") == full
    assert read_part(root / "set", "heldout", "common") == expected
    for name in NAMES:
        for label, keys in (("shard", whole), ("train", train), ("equal_train", equal)):
            count = sum(plain_key(r) in keys[name] for _, r in full)
            assert info["overlap"][name][label]["records"] == count
    assert info["overlap"]["union"]["records"] == len(full) - len(expected)


def test_overlap_counts_by_hand(tmp_path):
    rows = {
        "shard-n5": [(0, A, 1, 1), (0, B, 5, 1), (1, D, 2, 2)],
        "shard-n10": [(0, A, 1, 1), (0, E_BLACK, 5, 1)],
        "shard-d3": [(0, B_OTHER_CLOCKS, 1, 1), (2, C, 9, 2)],
        "heldout": [
            (0, A, 3, 0),
            (0, B, 4, 0),
            (0, E, 5, 0),
            (3, B_OTHER_CLOCKS, 6, 1),
            (3, G, 7, 1),
        ],
    }
    info = run_build(tmp_path, {name: rows_run(tmp_path, name, r) for name, r in rows.items()})
    # Held out without its duplicate: A, B, E, G. E has the other side to move than in shard-n10.
    assert info["inputs"]["heldout"]["dedup"]["removed"] == 1
    overlap = info["overlap"]
    assert [overlap[name]["shard"]["records"] for name in NAMES] == [2, 1, 1]
    pieces = {"2-4": 1, "5-7": 0, "8-15": 0, "16-23": 0, "24-32": 1}
    assert overlap["shard-n5"]["shard"]["by_pieces"] == pieces
    assert overlap["union"]["records"] == 2
    assert overlap["union"]["fraction"] == "0.500000"
    common = (tmp_path / "set" / "heldout" / "common.bin").read_bytes()
    assert common == encode_rows([(0, E, 5, 0), (3, G, 7, 1)])


def test_build_is_reproducible_and_logged(random_runs):
    root, runs, _ = random_runs
    info = run_build(root, runs)
    run_build(root, runs, out="again", write=False)
    names = sorted(p.relative_to(root / "set") for p in (root / "set").rglob("*") if p.is_file())
    assert len(names) == 2 + 2 * (3 * 3 + 2)  # json, report, then bin and games per set
    for name in names:
        assert (root / "set" / name).read_bytes() == (root / "again" / name).read_bytes()
    for file, entry in info["files"].items():
        data = (root / "set" / file).read_bytes()
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()
    text = (root / "set" / "dataset.json").read_text()
    assert json.loads(text) == info
    assert str(root) not in text
    report = (root / "set" / "report.txt").read_text()
    for name in (*NAMES, "heldout"):
        removed = info["inputs"][name]["dedup"]["removed"]
        assert removed > 0
        assert f"inputs.{name}.dedup.removed {removed}\n" in report


def test_common_manifest_fixes_the_subset(random_runs):
    root, runs, _ = random_runs
    manifest = root / "heldout-common.txt"
    with pytest.raises(ValueError, match="does not exist"):
        run_build(root, runs, out="a", write=False)
    info = run_build(root, runs)
    text = manifest.read_text()
    subset = info["files"]["heldout/common.bin"]["sha256"]
    assert subset in text
    for name in (*NAMES, "heldout"):
        assert f"{name} shard-0000.bin sha256 {info['inputs'][name]['sha256']}" in text
    with pytest.raises(ValueError, match="never replaced"):
        run_build(root, runs, out="b", write=True)
    changed = text.replace(subset, "0" * 64)
    manifest.write_text(changed)
    with pytest.raises(ValueError, match="differs from"):
        run_build(root, runs, out="c", write=False)
    assert manifest.read_text() == changed
    # A refused build leaves nothing behind.
    assert sorted(p.name for p in root.iterdir()) == [
        "heldout-common.txt",
        "manifests",
        "runs",
        "set",
    ]


def test_written_splits_are_checked(tmp_path):
    def write(name, part, rows):
        records = np.frombuffer(encode_rows(rows), dtype=RECORD)
        build._write_set(tmp_path, name, part, records, np.array([row[0] for row in rows]), {})

    for name, val, test in (
        ("good", [(1, B, 0, 1)], [(2, C, 0, 1)]),
        ("game", [(0, B, 0, 1)], [(2, C, 0, 1)]),
        ("position", [(1, B, 0, 1)], [(2, A, 0, 1)]),
    ):
        write(name, "train", [(0, A, 0, 1)])
        write(name, "val", val)
        write(name, "test", test)
    build.check_splits(tmp_path, "good", 3)
    with pytest.raises(ValueError, match="3 records, expected 4"):
        build.check_splits(tmp_path, "good", 4)
    with pytest.raises(ValueError, match="a game is in more than one split"):
        build.check_splits(tmp_path, "game", 3)
    with pytest.raises(ValueError, match="1 positions are in the splits twice"):
        build.check_splits(tmp_path, "position", 3)


def test_build_stops_when_a_game_is_split(random_runs, monkeypatch):
    root, runs, _ = random_runs
    monkeypatch.setattr(build, "split_of", lambda games: np.arange(len(games)) % 3)
    with pytest.raises(ValueError, match="a game is in more than one split"):
        run_build(root, runs)
    assert sorted(p.name for p in root.iterdir()) == ["manifests", "runs"]


def test_existing_target_is_refused(random_runs):
    root, runs, _ = random_runs
    (root / "set").mkdir()
    (root / "set" / "keep").write_text("x")
    with pytest.raises(ValueError, match="exists"):
        run_build(root, runs)
    assert (root / "set" / "keep").read_text() == "x"
    assert not (root / "heldout-common.txt").exists()


def test_overshoot_shard_is_not_read(random_runs):
    root, runs, _ = random_runs
    for run, _ in runs.values():
        (run / "shard-0001.bin").write_bytes(b"garbage")
    run_build(root, runs)
    for run, _ in runs.values():
        (run / "shard-0001.bin").unlink()
    run_build(root, runs, out="again", write=False)


def test_check_mode_counts_each_shard_on_its_own(tmp_path):
    shards = (
        [(0, A, 1, 1), (0, B, 1, 1), (1, A, 1, 1)],
        # A occurs in shard 0 too, which does not count here.
        [(2, A, 1, 1), (3, A, 1, 1), (4, A, 1, 1)],
    )
    paths = write_run(tmp_path, "r", [(encode_rows(r), [row[0] for row in r]) for r in shards])
    source = build.Source("r", *paths)
    assert build.count_duplicates(source) == [1, 2]
    assert build.check_duplicates([source], {"r": 3}) == (["r 1 + 2 = 3, engine 3: equal"], True)
    lines, passed = build.check_duplicates([source], {"r": 4})
    assert not passed and "DIFFERENT" in lines[0]
