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
        assert info["inputs"][name]["file"] == "shard-0000.bin"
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


def write_parts(out, name, train, val, test, games=None):
    """Writes the three splits from (game, FEN) rows. `games` replaces the full game indices that
    the tables are made from, one list per split, while the records keep their own ids."""
    for i, (part, rows) in enumerate((("train", train), ("val", val), ("test", test))):
        records = np.frombuffer(encode_rows([(g, fen, 0, 1) for g, fen in rows]), dtype=RECORD)
        index = [g for g, _ in rows] if games is None else games[i]
        build._write_set(out, name, part, records, np.array(index), {})


def test_split_check_accepts_good_splits(tmp_path):
    # Game 65536 stores id 0, like game 0, and is another game.
    write_parts(tmp_path, "s", [(0, A), (0, D)], [(1, B)], [(65536, C)])
    build.check_splits(tmp_path, "s", 4)


@pytest.mark.parametrize("expected", [2, 4])
def test_split_check_counts_the_records(tmp_path, expected):
    write_parts(tmp_path, "s", [(0, A)], [(1, B)], [(2, C)])
    with pytest.raises(ValueError, match=f"3 records, expected {expected}"):
        build.check_splits(tmp_path, "s", expected)


@pytest.mark.parametrize("games", [(0, 0, 2), (0, 1, 0), (0, 1, 1)])
def test_split_check_finds_a_shared_game(tmp_path, games):
    write_parts(tmp_path, "s", *([(game, fen)] for game, fen in zip(games, (A, B, C))))
    with pytest.raises(ValueError, match="a game is in more than one split"):
        build.check_splits(tmp_path, "s", 3)


@pytest.mark.parametrize("fens", [(A, A, C), (A, B, A), (A, B, B)])
def test_split_check_finds_a_shared_position(tmp_path, fens):
    write_parts(tmp_path, "s", *([(game, fen)] for game, fen in enumerate(fens)))
    with pytest.raises(ValueError, match="1 positions are in the splits twice"):
        build.check_splits(tmp_path, "s", 3)


@pytest.mark.parametrize("part", [0, 1, 2])
def test_split_check_compares_tables_with_stored_ids(tmp_path, part):
    # The records of one split belong to another game than its table says, so the tables alone look
    # disjoint. For val and test the stored game is the train game: a leak.
    stored, games = [0, 1, 2], [[0], [1], [2]]
    stored[part] = 7 if part == 0 else 0
    write_parts(
        tmp_path, "s", *([(game, fen)] for game, fen in zip(stored, (A, B, C))), games=games
    )
    with pytest.raises(ValueError, match=f"{split.SPLITS[part]}.games.npy does not match"):
        build.check_splits(tmp_path, "s", 3)


@pytest.mark.parametrize(
    "table",
    [
        [],  # val.bin holds two records
        [[1, 0, 1]],  # the last record is in no game
        [[1, 0, 999]],
        [[1, 1, 2]],  # does not start at the first record
        [[1, 0, 1], [1, 0, 1]],  # the first record twice
        [[1, 0, 2], [9, 2, 0]],  # a game without records
    ],
)
def test_split_check_needs_tables_that_cover_the_records(tmp_path, table):
    write_parts(tmp_path, "s", [(0, A)], [(1, B), (1, D)], [(2, C)])
    build.check_splits(tmp_path, "s", 4)
    path = tmp_path / "s" / "val.games.npy"
    np.save(path, np.array(table, dtype=np.int64).reshape(-1, 3))
    with pytest.raises(ValueError, match="val.games.npy does not match"):
        build.check_splits(tmp_path, "s", 4)


@pytest.mark.parametrize("bad", range(3))
def test_build_checks_the_splits_of_every_shard(random_runs, monkeypatch, bad):
    """Only one shard is split wrongly, by record instead of by game."""
    root, runs, _ = random_runs
    calls = []

    def split_of(games):
        calls.append(len(games))
        good = split.split_of(games)
        return np.arange(len(games)) % 3 if len(calls) == bad + 1 else good

    monkeypatch.setattr(build, "split_of", split_of)
    with pytest.raises(ValueError, match=f"{NAMES[bad]}: a game is in more than one split"):
        run_build(root, runs)
    assert sorted(p.name for p in root.iterdir()) == ["manifests", "runs"]


def test_build_expects_the_count_from_dedup(random_runs, monkeypatch):
    # A record lost while writing is missing from the written files and from their logged counts
    # alike, so only the count that dedup gave can show it.
    root, runs, _ = random_runs
    write_set = build._write_set

    def lossy(out, name, part, records, games, files):
        end = len(records) - (part == "test")
        return write_set(out, name, part, records[:end], games[:end], files)

    monkeypatch.setattr(build, "_write_set", lossy)
    with pytest.raises(ValueError, match="shard-n5: the splits hold"):
        run_build(root, runs)


def test_interrupted_build_leaves_nothing(random_runs, monkeypatch):
    root, runs, _ = random_runs

    def interrupt(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(build, "check_splits", interrupt)
    with pytest.raises(KeyboardInterrupt):
        run_build(root, runs)
    assert sorted(p.name for p in root.iterdir()) == ["manifests", "runs"]


@pytest.fixture
def command(random_runs, monkeypatch):
    """Runs main() with the repository paths pointing at the random runs."""
    root, _, _ = random_runs
    (root / "data").mkdir()
    (root / "runs").rename(root / "data" / "runs")
    (root / "manifests").rename(root / "data-manifests")
    monkeypatch.setattr(build, "REPO", root)
    monkeypatch.setattr(build, "COMMON_MANIFEST", root / "data-manifests" / "heldout-common.txt")

    def run(*args):
        monkeypatch.setattr("sys.argv", ["data.build", *map(str, args)])
        return build.main()

    return root, run


def test_command_builds_and_checks(command, capsys, monkeypatch):
    root, run = command
    assert run("--out", root / "set", "--write-common-manifest") == 0
    assert capsys.readouterr().out == (root / "set" / "report.txt").read_text()
    # The engine totals are those of the real runs, so these small ones differ.
    assert run("--check-duplicates") == 1
    lines = capsys.readouterr().out.splitlines()
    counts = {line.split()[0]: int(line.split(" = ")[1].split(",")[0]) for line in lines}
    assert list(counts) == [*NAMES, "heldout"]
    monkeypatch.setattr(build, "ENGINE_DUPLICATES", counts)
    assert run("--check-duplicates") == 0


@pytest.mark.parametrize("mode", ["--out", "--check-duplicates"])
@pytest.mark.parametrize("problem", ["bad manifest", "missing manifest", "missing shard"])
def test_command_refuses_bad_inputs(command, mode, problem):
    root, run = command
    manifest = root / "data-manifests" / "shard-d3.txt"
    if problem == "bad manifest":
        manifest.write_text("nonsense\n")
    elif problem == "missing manifest":
        manifest.unlink()
    else:
        (root / "data" / "runs" / "shard-d3" / "shard-0000.bin").unlink()
    args = ("--out", root / "set", "--write-common-manifest") if mode == "--out" else (mode,)
    with pytest.raises(SystemExit, match="^refused: "):
        run(*args)
    assert not (root / "set").exists()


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
