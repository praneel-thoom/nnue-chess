"""The command as a whole, on a synthetic dataset."""

import json
import sys

import numpy as np
import pytest
from tuner_samples import HEADER, as_records, play, random_records, write_dataset

from data.loader import make_batch
from tuner import fit, hce, tables, tune

PRESENT = tables.read_header(HEADER.read_text())
KNIGHT = 1


def parts(better: bool = True) -> dict[str, np.ndarray]:
    """Results drawn from tables in which a knight is worth 200 more than now. With `better` false the
    results of the test part come from tables in which it is worth 200 less."""
    rng = np.random.default_rng(23)
    out = {}
    for name, count in (("train", 12000), ("val", 2000), ("test", 2000)):
        records = random_records(rng, count)
        truth = PRESENT.copy()
        truth[:, KNIGHT] += 200 if better or name != "test" else -200
        evaluation = hce.features(make_batch(records)).evaluate(truth)
        out[name] = play(rng, records, 1 / (1 + np.exp(-evaluation / 250)))
    return out


@pytest.fixture(scope="module")
def directory(tmp_path_factory):
    return write_dataset(tmp_path_factory.mktemp("tune") / "set", parts())


def run(directory, out) -> int:
    return tune.main(["--run", str(directory), "--shard", "shard-n10", "--out", str(out)])


@pytest.fixture(scope="module")
def result(directory, tmp_path_factory):
    out = tmp_path_factory.mktemp("result") / "tuning" / "one"
    return run(directory, out), out


def test_a_run_writes_weights_header_and_report(result, directory):
    code, out = result
    assert code == 0
    assert sorted(p.name for p in out.iterdir()) == ["pst_tables.hpp", "report.txt", "weights.json"]
    weights = json.loads((out / "weights.json").read_text())
    header = (out / "pst_tables.hpp").read_text()
    tuned = tables.read_header(header)
    assert tuned.tolist() == weights["rounded"]
    np.testing.assert_array_equal(tuned, np.rint(weights["fitted"]))
    assert (tuned - PRESENT)[:, KNIGHT].mean() > 50

    info = json.loads((directory / "dataset.json").read_text())
    report = (out / "report.txt").read_text()
    for text in (header, report):
        assert "tuner.tune --run" in text and "--shard shard-n10" in text
        assert f"table hash {tables.table_hash(tuned)}" in text
        for name in ("train", "val", "test"):
            assert info["files"][f"shard-n10/{name}.bin"]["sha256"] in text
        assert f"K_hce {weights['k_hce']:.4f}" in text
        assert f"prior width {weights['prior_width']:g}" in text
    assert "held-out check: PASS" in report
    assert "games 200" in report


def test_the_same_run_gives_the_same_header_bytes(result, directory, tmp_path):
    assert run(directory, tmp_path / "two") == 0
    again = (tmp_path / "two" / "pst_tables.hpp").read_bytes()
    assert again == (result[1] / "pst_tables.hpp").read_bytes()


def test_a_failed_check_gives_no_header_and_changes_no_table(result, tmp_path, capsys):
    other = write_dataset(tmp_path / "set", parts(better=False))
    assert run(other, tmp_path / "out") == 1
    assert "held-out check: FAIL" in capsys.readouterr().out
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["report.txt", "weights.json"]
    one, two = (
        json.loads((out / "weights.json").read_text()) for out in (result[1], tmp_path / "out")
    )
    # The test part differs between the two runs and nothing that was chosen does.
    for key in ("k_hce", "prior_width", "fitted", "rounded"):
        assert one[key] == two[key]


def test_a_fit_that_does_not_converge_writes_nothing(directory, tmp_path, monkeypatch):
    monkeypatch.setattr(fit, "MAX_ITERATIONS", 1)
    with pytest.raises(SystemExit, match="not converged"):
        run(directory, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_tables_above_the_entry_limit_write_nothing(directory, tmp_path, monkeypatch):
    monkeypatch.setattr(tables, "LARGEST_ENTRY", 20)
    with pytest.raises(SystemExit, match="above the engine's limit"):
        run(directory, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_lowest_validation_loss_wins_and_a_tie_goes_to_the_smaller_width():
    assert tune.PRIOR_WIDTHS == (10, 30, 100, 300)
    assert tune.choose({10: 0.6, 30: 0.5, 100: 0.55, 300: 0.7}) == 30
    assert tune.choose({300: 0.5, 100: 0.5, 30: 0.6, 10: 0.6}) == 100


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
    assert "2000 records, 0 differences" in capsys.readouterr().out

    changed = scores.copy()
    changed[3] += 1
    changed[1999] -= 1
    assert tune.main([*command, "--eval-dump", fake_dump(tmp_path / "two", changed)]) == 1
    assert "2000 records, 2 differences, the first at record 3" in capsys.readouterr().out

    with pytest.raises(SystemExit, match="1999 scores for 2000 records"):
        tune.main([*command, "--eval-dump", fake_dump(tmp_path / "short", scores[:-1])])


def test_the_timing_pass_writes_nothing_and_fits_nothing(directory, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fit, "minimise", None)
    monkeypatch.chdir(tmp_path)
    before = sorted(directory.rglob("*"))
    code = tune.main(["--time-pass", str(directory), "--shard", "shard-n10", "--part", "val"])
    assert code == 0
    assert "one pass over 2000 records" in capsys.readouterr().out
    assert sorted(directory.rglob("*")) == before and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "arguments",
    [
        ["--run", "d", "--shard", "shard-n10"],
        ["--check-parity", "d", "--shard", "shard-n10", "--part", "val"],
        ["--time-pass", "d", "--shard", "shard-n10"],
        ["--run", "d", "--shard", "shard-n10", "--out", "o", "--part", "val"],
    ],
)
def test_incomplete_commands_are_refused(arguments):
    with pytest.raises(SystemExit) as error:
        tune.main(arguments)
    assert error.value.code == 2
