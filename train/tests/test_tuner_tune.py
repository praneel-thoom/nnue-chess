"""The command as a whole, on a synthetic dataset."""

import json
import subprocess
import sys

import numpy as np
import pytest
from tuner_samples import HEADER, as_records, play, random_records, write_dataset

from data.loader import make_batch
from tuner import fit, hce, sets, tables, tune
from tuner.check import heldout_check

PRESENT = tables.read_header(HEADER.read_text())
COMMIT = "c" * 40
REAL_SOURCE_COMMIT = tune.source_commit


@pytest.fixture(scope="module", autouse=True)
def committed_source(tmp_path_factory):
    """A run refuses changed source files, which would stop these tests during every edit. The marker
    directory is for the fixtures that run once for this file, and never the one of real runs."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tune, "source_commit", lambda: COMMIT)
        patch.setattr(sets, "READS", tmp_path_factory.mktemp("module") / "reads")
        yield


@pytest.fixture(autouse=True)
def reads(tmp_path, monkeypatch):
    """A marker directory for each test. The sets here share their test part, so the first run would
    otherwise stop the others."""
    monkeypatch.setattr(sets, "READS", tmp_path / "reads")
    return tmp_path / "reads"


def parts(better: bool = True) -> dict[str, np.ndarray]:
    """Results drawn from the present tables plus a random shift. With `better` false the results of
    the test part come from the present tables minus that shift. Size of the shift and of the parts
    were picked so that neither end of the grid of prior widths wins on val."""
    rng = np.random.default_rng(23)
    shift = rng.normal(0, 60, tables.SHAPE)
    out = {}
    for name, count in (("train", 12000), ("val", 4000), ("test", 6000)):
        records = random_records(rng, count)
        truth = PRESENT + (shift if better or name != "test" else -shift)
        evaluation = hce.features(make_batch(records)).evaluate(truth)
        out[name] = play(rng, records, 1 / (1 + np.exp(-evaluation / 250)))
    return out


@pytest.fixture(scope="module")
def make_set(tmp_path_factory):
    def make(better: bool = True):
        return write_dataset(tmp_path_factory.mktemp("tune") / "set", parts(better))

    return make


@pytest.fixture(scope="module")
def directory(make_set):
    return make_set()


def run(directory, out, *more) -> int:
    arguments = ["--run", str(directory), "--shard", "shard-n10", "--out", str(out), *more]
    return tune.main(arguments)


@pytest.fixture(scope="module")
def result(directory, tmp_path_factory):
    out = tmp_path_factory.mktemp("result") / "tuning" / "one"
    return run(directory, out), out


def read_weights(out) -> dict:
    return json.loads((out / "weights.json").read_text())


def test_a_run_writes_weights_header_and_report(result, directory):
    code, out = result
    assert code == 0
    assert sorted(p.name for p in out.iterdir()) == ["pst_tables.hpp", "report.txt", "weights.json"]
    weights = read_weights(out)
    header = (out / "pst_tables.hpp").read_text()
    tuned = tables.read_header(header)
    assert tuned.tolist() == weights["rounded"]
    np.testing.assert_array_equal(tuned, np.rint(weights["fitted"]))
    assert weights["table_hash"] == tables.table_hash(tuned)

    info = json.loads((directory / "dataset.json").read_text())
    report = (out / "report.txt").read_text()
    for text in (header, report):
        assert "tuner.tune --run" in text and "--shard shard-n10" in text
        assert f"tuner commit {COMMIT}" in text
        assert f"table hash {tables.table_hash(tuned)}" in text
        for name in ("train", "val", "test"):
            assert info["files"][f"shard-n10/{name}.bin"]["sha256"] in text
        assert f"K_hce {weights['k_hce']:.4f}" in text
        assert f"prior width {weights['prior_width']:g}" in text


def test_every_number_of_a_run_is_the_one_its_rule_gives(result, directory):
    """Repeats the run with the functions that have tests of their own, so that a run that hands them
    the wrong data, K, weight or tables shows."""
    batches, lengths = {}, {}
    for name in ("train", "val", "test"):
        records = as_records((directory / "shard-n10" / f"{name}.bin").read_bytes())
        batches[name] = make_batch(records)
        # Counted from the game ids in the records, not from the games table.
        lengths[name] = np.unique(records["game_id"], return_counts=True)[1]
    games = len(lengths["train"])

    def loss(name, entries, k):
        batch = batches[name]
        return fit.cross_entropy(hce.evaluate(batch, entries), batch.result.astype(np.float64), k)

    k = fit.fit_k(hce.evaluate(batches["train"], PRESENT), batches["train"].result, games)
    fits, rounded, val, train = {}, {}, {}, {}
    for width in (10, 30, 100, 300):
        fits[width] = fit.fit_tables(lambda: iter([batches["train"]]), games, k, PRESENT, width)
        rounded[width] = np.rint(fits[width].tables).astype(np.int64)
        val[width] = loss("val", rounded[width], k).mean()
        train[width] = loss("train", rounded[width], k).mean()
    best = min(val, key=val.get)
    # The set tells a choice on val from one on train, and from the last fit.
    assert best == 100 and min(train, key=train.get) == 300

    weights = read_weights(result[1])
    assert weights["k_hce"] == pytest.approx(k, abs=1e-6)
    assert weights["prior_width"] == best
    assert weights["rounded"] == rounded[best].tolist()
    np.testing.assert_allclose(weights["fitted"], fits[best].tables, rtol=0, atol=1e-6)

    report = (result[1] / "report.txt").read_text().splitlines()
    for width, val_loss in val.items():
        start = f"fit with prior width {width}: {fits[width].iterations} iterations,"
        numbers = f" objective {fits[width].objective:.6f}, val cross-entropy {val_loss:.6f},"
        assert sum(line.startswith(start + numbers) for line in report) == 1
    before, after = loss("test", PRESENT, k), loss("test", rounded[best], k)
    check = heldout_check(after - before, lengths["test"])
    # Wrong lengths, or the right ones in another order, give another error.
    for wrong in (np.ones(len(after), dtype=np.int64), lengths["test"][::-1]):
        assert f"{heldout_check(after - before, wrong).standard_error:.8f}" != (
            f"{check.standard_error:.8f}"
        )
    assert (
        f"held-out check: games {len(lengths['test'])} records 6000 d {check.mean:.8f}"
        f" SE {check.standard_error:.8f} d + 2 * SE {check.bound:.8f}"
    ) in report
    assert check.passed and "held-out check: PASS" in report
    for name, tuned_loss in (("train", train[best]), ("val", val[best]), ("test", after.mean())):
        present_loss = loss(name, PRESENT, k).mean()
        assert (
            f"loss {name}, cross-entropy: present {present_loss:.6f} tuned {tuned_loss:.6f}"
            f" change {tuned_loss - present_loss:+.6f}"
        ) in report


def test_a_repeated_fit_gives_the_same_tables(result, directory, tmp_path):
    assert run(directory, tmp_path / "two", "--fit-only") == 0
    one, two = read_weights(result[1]), read_weights(tmp_path / "two")
    assert one["table_hash"] == two["table_hash"] and one["rounded"] == two["rounded"]


def test_a_failed_check_gives_no_header_and_changes_no_table(result, make_set, tmp_path, capsys):
    assert run(make_set(better=False), tmp_path / "out") == 1
    assert "held-out check: FAIL" in capsys.readouterr().out.splitlines()
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["report.txt", "weights.json"]
    one, two = read_weights(result[1]), read_weights(tmp_path / "out")
    # The test part differs between the two runs and nothing that was chosen does. Sums over threads
    # may differ in the last bits, so only the integers must be equal.
    for key in ("prior_width", "rounded", "table_hash"):
        assert one[key] == two[key]
    assert one["k_hce"] == pytest.approx(two["k_hce"], abs=1e-6)
    np.testing.assert_allclose(one["fitted"], two["fitted"], rtol=0, atol=1e-6)


def test_a_fit_that_does_not_converge_writes_nothing(
    make_set, reads, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(fit, "MAX_ITERATIONS", 1)
    directory = make_set()
    assert run(directory, tmp_path / "out") == 2
    assert "not converged" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
    assert not reads.exists()


def test_tables_above_the_entry_limit_write_nothing(make_set, reads, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tables, "LARGEST_ENTRY", 20)
    directory = make_set()
    assert run(directory, tmp_path / "out") == 2
    assert "above the engine's limit" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
    assert not reads.exists()


def test_the_lowest_validation_loss_wins_and_a_tie_goes_to_the_smaller_width():
    assert tune.PRIOR_WIDTHS == (10, 30, 100, 300)
    assert tune.choose({10: 0.6, 30: 0.5, 100: 0.55, 300: 0.7}) == 30
    assert tune.choose({300: 0.5, 100: 0.5, 30: 0.6, 10: 0.6}) == 100


def git(root, *arguments):
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]
    subprocess.run(["git", "-C", str(root), *identity, *arguments], check=True, capture_output=True)


@pytest.fixture
def repository(tmp_path, monkeypatch):
    root = tmp_path / "repository"
    (root / "train" / "tuner").mkdir(parents=True)
    (root / "train" / "tuner" / "fit.py").write_text("one\n")
    (root / "README").write_text("one\n")
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "first")
    monkeypatch.setattr(tune, "REPO", root)
    return root


def test_the_source_commit_is_named_when_nothing_differs_from_it(repository):
    head = (repository / ".git" / "HEAD").read_text().split()[1]
    commit = (repository / ".git" / head).read_text().strip()
    (repository / "notes.txt").write_text("not part of the tuner\n")
    assert REAL_SOURCE_COMMIT() == commit


@pytest.mark.parametrize("file", ["README", "train/tuner/fit.py", "train/tuner/new.py"])
def test_a_run_refuses_source_that_no_commit_has(
    repository, directory, tmp_path, monkeypatch, capsys, file
):
    monkeypatch.setattr(tune, "source_commit", REAL_SOURCE_COMMIT)
    (repository / file).write_text("two\n")
    assert run(directory, tmp_path / "out", "--fit-only") == 2
    assert file in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_a_git_failure_is_a_refusal(directory, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tune, "source_commit", REAL_SOURCE_COMMIT)
    monkeypatch.setattr(tune, "REPO", tmp_path)  # not a repository
    assert run(directory, tmp_path / "out", "--fit-only") == 2
    assert "git" in capsys.readouterr().err


def fake_dump(path, scores):
    """A program that prints these scores whatever file it is given."""
    path.write_text(f"#!{sys.executable}\nprint({chr(10).join(map(str, scores))!r})\n")
    path.chmod(0o755)
    return str(path)


def test_parity_counts_every_difference(directory, tmp_path, capsys):
    records = as_records((directory / "shard-n10" / "val.bin").read_bytes())
    scores = hce.evaluate(make_batch(records), PRESENT).tolist()
    command = ["--check-parity", str(directory), "--shard", "shard-n10", "--part", "val"]

    assert tune.main([*command, "--eval-dump", fake_dump(tmp_path / "same", scores)]) == 0
    assert capsys.readouterr().out == "shard-n10/val: 4000 records, 0 differences\n"

    changed = scores.copy()
    changed[3] += 1
    changed[3999] -= 1
    assert tune.main([*command, "--eval-dump", fake_dump(tmp_path / "two", changed)]) == 1
    assert "4000 records, 2 differences, the first at record 3\n" in capsys.readouterr().out

    assert tune.main([*command, "--eval-dump", fake_dump(tmp_path / "short", scores[:-1])]) == 2
    assert "3999 scores for 4000 records" in capsys.readouterr().err


def test_the_timing_pass_writes_nothing_and_fits_nothing(directory, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fit, "minimise", None)
    monkeypatch.chdir(tmp_path)
    before = sorted(directory.rglob("*"))
    code = tune.main(["--time-pass", str(directory), "--shard", "shard-n10", "--part", "val"])
    assert code == 0
    assert "one pass over 4000 records" in capsys.readouterr().out
    assert sorted(directory.rglob("*")) == before and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "arguments",
    [
        ["--run", "d", "--shard", "shard-n10"],
        ["--check-parity", "d", "--shard", "shard-n10", "--part", "val"],
        ["--time-pass", "d", "--shard", "shard-n10"],
        ["--run", "d", "--shard", "shard-n10", "--out", "o", "--part", "val"],
        ["--time-pass", "d", "--shard", "shard-n10", "--part", "val", "--fit-only"],
    ],
)
def test_incomplete_commands_are_refused(arguments):
    with pytest.raises(SystemExit) as error:
        tune.main(arguments)
    assert error.value.code == 2
