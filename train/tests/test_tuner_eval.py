"""The tuner's integer evaluation against the engine's scores in tests/data/hce_fixture.txt, which
tests/unit/hce_test.cpp checks too (Hce.MatchesTheSharedFixture)."""

import numpy as np
from tuner_samples import HEADER, fixture, random_records, records_of, slow_evaluation

from data import format as fmt
from data.loader import make_batch
from tuner import hce, tables

ENGINE = tables.read_header(HEADER.read_text())


def scores(fens, entries=ENGINE) -> list[int]:
    return hce.evaluate(make_batch(records_of(fens)), entries).tolist()


def test_equals_the_shared_fixture():
    fens, expected = fixture()
    assert len(fens) >= 30
    assert scores(fens) == expected
    # The slow version that the other tests lean on. It can also rebuild the file after an edit.
    assert [slow_evaluation(fen, ENGINE)[0] for fen in fens] == expected


def test_literals_worked_out_by_hand():
    # Kings only: phase 0, the endgame entry of e4 is 30, that of e1 is 0.
    assert scores(["4k3/8/8/8/4K3/8/8/8 w - - 0 1", "4k3/8/8/8/4K3/8/8/8 b - - 0 1"]) == [30, -30]
    # A black pawn on e5 stands on its own 4th rank: 100 + 16.
    assert scores(["4k3/8/8/4p3/8/8/8/4K3 b - - 0 1"]) == [116]
    # Phase 24 after 1. e4: 18 for White in the midgame table, seen by Black.
    assert scores(["rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"]) == [-18]


def test_division_truncates_toward_zero():
    # Phase 1, knight on c6 (its third rank), pawn on e5, both black. Kings on e1 and e8 cancel.
    # Midgame 5 + 18 = 23, endgame 2 + 16 = 18: (23 + 18 * 23) / 24 = 437 / 24 = 18.2.
    fens = ["4k3/8/2n5/4p3/8/8/8/4K3 b - - 0 1", "4k3/8/2n5/4p3/8/8/8/4K3 w - - 0 1"]
    # Floor division would give -439 for the second.
    assert scores(fens) == [420 + 18, -(420 + 18)]


def test_phase_is_capped_after_promotions():
    # Three extra white queens on a2, b2 and c2 give 24 + 12 = 36 before the cap. At phase 24 only
    # the midgame tables count: queens 0 + 2 + 2, less the pawns' 0. Material 2700 - 300.
    fen = "rnbqkbnr/pppppppp/8/8/8/8/QQQPPPPP/RNBQKBNR w KQkq - 0 1"
    batch = make_batch(records_of([fen]))
    assert hce.features(batch).phase.tolist() == [24]
    assert scores([fen]) == [2404]


def test_agrees_with_the_slow_version_on_random_tables():
    rng = np.random.default_rng(3)
    entries = rng.integers(-574, 575, size=tables.SHAPE)
    records = random_records(rng, 400)
    fens = [fmt.decode(r.tobytes()).fen for r in records]
    assert hce.evaluate(make_batch(records), entries).tolist() == [
        slow_evaluation(fen, entries)[0] for fen in fens
    ]
