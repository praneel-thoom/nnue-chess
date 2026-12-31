"""The linear form that the fit uses, against the integer evaluation."""

import numpy as np
from tuner_samples import HEADER, fixture, random_records, records_of, slow_evaluation

from data import format as fmt
from data.loader import make_batch
from tuner import hce, tables

ENGINE = tables.read_header(HEADER.read_text())
PAWN, ROOK = 0, 3


def test_linear_form_is_the_evaluation_before_rounding():
    rng = np.random.default_rng(5)
    entries = rng.integers(-300, 301, size=tables.SHAPE)
    records = np.concatenate([records_of(fixture()[0]), random_records(rng, 400)])
    batch = make_batch(records)
    linear = hce.features(batch).evaluate(entries)
    slow = [slow_evaluation(fmt.decode(r.tobytes()).fen, entries)[1] for r in records]
    np.testing.assert_allclose(linear, slow, rtol=0, atol=1e-9)
    gap = np.abs(linear - hce.evaluate(batch, entries))
    assert gap.max() < 1
    assert gap.max() > 0.5  # The rounding is there, so the bound above says something.


def test_each_piece_reads_the_entry_of_its_own_side():
    # White rook a1, black pawn e5, black king e8, white king e1. Black's squares are mirrored:
    # e5 is 36 and reads 36 ^ 56 = 28, e8 is 60 and reads 4, where White's king cancels it.
    board = "4k3/8/8/4p3/8/8/8/R3K3"
    batch = make_batch(records_of([f"{board} w - - 0 1", f"{board} b - - 0 1"]))
    found = hce.features(batch)
    expected = np.zeros((6, 64))
    expected[ROOK, 0] = 1
    expected[PAWN, 28] = -1
    np.testing.assert_array_equal(found.signs[0].reshape(6, 64), expected)
    np.testing.assert_array_equal(found.signs[1].reshape(6, 64), -expected)
    assert found.material.tolist() == [400, -400]
    assert found.phase.tolist() == [2, 2]
