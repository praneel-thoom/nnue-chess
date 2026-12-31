"""The fits of K and of the tables, on synthetic positions only."""

import numpy as np
import pytest
from tuner_samples import HEADER, play, random_records

from data.loader import make_batch
from tuner import fit, hce, tables

ENGINE = tables.read_header(HEADER.read_text()).astype(np.float64)
KNIGHT, ROOK, KING = 1, 3, 5
K = 250.0
GAMES = 2000


def chance(centipawns, k=K):
    return 1 / (1 + np.exp(-centipawns / k))


@pytest.fixture(scope="module")
def records():
    return random_records(np.random.default_rng(17), 20000)


def batches_of(records, size=4096):
    parts = [make_batch(records[i : i + size]) for i in range(0, len(records), size)]
    return lambda: iter(parts)


def without_noise(records, true_tables):
    """The label of each position is its expected result, so the fit has an exact answer."""
    batch = make_batch(records)
    expected = chance(hce.features(batch).evaluate(true_tables))
    return lambda: iter([batch._replace(result=expected)])


def test_derivatives_equal_finite_differences(records):
    rng = np.random.default_rng(2)
    objective = fit.TableObjective(batches_of(records[:300]), 30, K, ENGINE, 40.0)
    point = ENGINE.ravel() + rng.normal(0, 30, 768)
    at = objective(point)
    for _ in range(5):
        direction = rng.normal(size=768)
        step = 1e-3 * direction
        up, down = objective(point + step), objective(point - step)
        slope = (up.value - down.value) / 2e-3
        assert at.gradient @ direction == pytest.approx(slope, rel=1e-6)
        bend = (up.gradient - down.gradient) / 2e-3
        np.testing.assert_allclose(
            at.hessian @ direction, bend, rtol=0, atol=1e-6 * abs(bend).max()
        )


def test_objective_by_hand():
    """Two records of one game, one table entry moved: the cross-entropies divided by the records per
    game, plus the pull of the prior."""
    records = random_records(np.random.default_rng(1), 2)
    batch = make_batch(records)
    moved = ENGINE.copy()
    moved[0, KNIGHT, 9] += 12
    e = hce.features(batch).evaluate(moved)
    p, r = chance(e), batch.result
    entropy = -(r * np.log(p) + (1 - r) * np.log(1 - p)).sum()
    objective = fit.TableObjective(batches_of(records), 1, K, ENGINE, 30.0)
    assert objective(moved.ravel()).value == pytest.approx(entropy / 2 + 12**2 / (2 * 30**2))


def test_known_tables_are_recovered(records):
    rng = np.random.default_rng(4)
    truth = ENGINE + rng.normal(0, 40, tables.SHAPE)
    truth[:, 0, :8] = truth[:, 0, 56:] = 0
    found = fit.fit_tables(without_noise(records, truth), GAMES, K, ENGINE, 1e4)
    difference = found.tables - truth
    # Adding the same to all king entries of a phase changes no evaluation, so it cannot be found.
    difference[:, KING] -= difference[:, KING].mean(axis=1, keepdims=True)
    # In centipawns. The weak prior still pulls a little.
    assert np.abs(difference).max() < 1


def test_drawn_results_move_the_tables_the_right_way():
    """The results go through the stored form, White's side, so one that is not turned to the side
    to move shows here."""
    records = random_records(np.random.default_rng(17), 80000)
    truth = ENGINE.copy()
    truth[:, KNIGHT] += 150
    truth[:, ROOK] -= 150
    win = chance(hce.features(make_batch(records)).evaluate(truth))
    played = play(np.random.default_rng(8), records, win)
    # Each result is drawn on its own here, so every record counts as a game.
    found = fit.fit_tables(batches_of(played), len(played), K, ENGINE, 300.0)
    shift = (found.tables - ENGINE).mean(axis=2)
    # Mean over the 64 squares, in centipawns. Over 12 seeds of the results these means had a
    # standard deviation of 4 to 9 and were off by up to 13 on average: a fit of 736 entries to noisy
    # results overshoots a little, and the prior pulls back. test_known_tables_are_recovered is the
    # precise one.
    np.testing.assert_allclose(shift[:, KNIGHT], 150, atol=40)
    np.testing.assert_allclose(shift[:, ROOK], -150, atol=40)


def test_two_starting_points_give_one_optimum(records):
    truth = ENGINE + np.random.default_rng(6).normal(0, 40, tables.SHAPE)
    batches = without_noise(records[:4000], truth)
    one = fit.fit_tables(batches, 4000, K, ENGINE, 100.0)
    # Also moves the king entries by a constant, which no result can pull back. Only the prior can.
    start = ENGINE + np.random.default_rng(7).normal(0, 60, tables.SHAPE)
    start[:, KING] += 100
    start[:, 0, :8] = start[:, 0, 56:] = 0
    two = fit.fit_tables(batches, 4000, K, ENGINE, 100.0, start=start)
    np.testing.assert_allclose(one.tables, two.tables, rtol=0, atol=0.02)
    for found in (one, two):
        np.testing.assert_allclose((found.tables - ENGINE)[:, KING].sum(axis=1), 0, atol=0.5)
    assert np.abs(one.tables - ENGINE).max() > 5


def test_first_and_last_pawn_rank_do_not_move(records):
    # The random positions have pawns there, so data alone would move them.
    truth = ENGINE + 80
    found = fit.fit_tables(without_noise(records[:4000], truth), 400, K, ENGINE, 100.0).tables
    assert (found[:, 0, :8] == 0).all() and (found[:, 0, 56:] == 0).all()
    assert (found[:, 0, 8:56] != ENGINE[:, 0, 8:56]).all()


def test_a_smaller_prior_width_stays_closer_to_the_start(records):
    batches = without_noise(records[:4000], ENGINE + 30)
    moved = [
        np.linalg.norm(fit.fit_tables(batches, 400, K, ENGINE, s).tables - ENGINE)
        for s in (10.0, 30.0, 100.0)
    ]
    assert moved[0] < moved[1] < moved[2]


def test_the_order_of_chunks_and_their_size_do_not_matter(records):
    played = play(np.random.default_rng(1), records[:3000], np.full(3000, 0.6))
    one = fit.fit_tables(batches_of(played, 3000), 300, K, ENGINE, 30.0)
    two = fit.fit_tables(batches_of(played, 700), 300, K, ENGINE, 30.0)
    np.testing.assert_allclose(one.tables, two.tables, rtol=0, atol=1e-6)


def test_k_is_recovered():
    rng = np.random.default_rng(3)
    evaluations = rng.integers(-900, 901, size=50000)
    exact = fit.fit_k(evaluations, chance(evaluations, 173.0), 5000)
    assert exact == pytest.approx(173, abs=0.01)
    drawn = (rng.random(50000) < chance(evaluations, 173.0)).astype(np.float64)
    # The standard error of K here is about 1.5 cp (K^2 over the root of the sum of p (1 - p) e^2).
    assert fit.fit_k(evaluations, drawn, 5000) == pytest.approx(173, abs=4)


@pytest.mark.parametrize(
    ("evaluations", "results"),
    [
        ([1, -1], [1, 0]),  # the better side always wins: K would be 0
        ([100, -100, 50, -50], [1, 0, 1, 0]),
        ([100, -100, 0], [1, 0, 0.5]),  # an evaluation of 0 has the same loss for every K
        ([100, -100, 50, -50], [0, 1, 0, 1]),  # the better side always loses
        ([100, -100, 50], [0, 1, 1]),  # it loses more than it wins: K would be negative
        ([100, -100], [1, 1]),  # the evaluation says nothing: K would be infinite
        ([100, 50], [0.5, 0.5]),
        ([0, 0], [1, 0]),
    ],
)
def test_k_that_does_not_exist_is_refused(evaluations, results):
    with pytest.raises(fit.FitError, match="no K"):
        fit.fit_k(np.array(evaluations), np.array(results, dtype=np.float64), len(results))


def test_one_result_against_the_evaluation_is_enough_for_k():
    # Four of five decided the way of the evaluation: sigmoid(100 / K) = 4 / 5, K = 100 / log(4).
    found = fit.fit_k(np.full(5, 100), np.array([1.0, 1, 1, 1, 0]), 5)
    assert found == pytest.approx(100 / np.log(4), abs=0.01)
    # A draw also keeps K above 0: (1 + 1 + 0.5) / 3 = 5 / 6.
    found = fit.fit_k(np.full(3, 100), np.array([1.0, 1, 0.5]), 3)
    assert found == pytest.approx(100 / np.log(5), abs=0.01)


def test_the_limits_of_the_stop_rule():
    """Fixed in docs/decisions.md D-047 before any run on real data."""
    assert fit.DECREASE_PER_GAME == 1e-9
    assert fit.LARGEST_CHANGE == 0.01
    assert fit.MAX_ITERATIONS == 50
    assert fit.MAX_HALVINGS == 20


def quadratic(point):
    return fit.Derivatives(float(point @ point), 2 * point, 2 * np.eye(len(point)))


def largest(point, step):
    return float(np.abs(step).max())


def test_newton_stops_at_the_optimum_after_one_step():
    found = fit.minimise(quadratic, np.array([3.0, -8.0]), 1, largest)
    assert found.point.tolist() == [0, 0]
    assert found.iterations == 1


def test_both_conditions_of_the_stop_rule_are_needed():
    # A tiny gain per game, but the entry would still move by 1: not converged.
    def flat(point):
        return fit.Derivatives(1e-12 * float(point @ point), 2e-12 * point, np.eye(1) * 2e-12)

    assert fit.minimise(flat, np.array([1.0]), 1, largest).iterations == 1

    # A step of 0.001, but a large gain: not converged.
    def steep(point):
        return fit.Derivatives(1e6 * float(point @ point), 2e6 * point, np.eye(1) * 2e6)

    assert fit.minimise(steep, np.array([0.001]), 1, largest).iterations == 1
    # The gain counts per game.
    assert fit.minimise(steep, np.array([0.001]), 10**10, largest).iterations == 0


def test_failures_raise():
    def slow(point):  # each Newton step covers a tenth of the way
        return fit.Derivatives(float(point @ point), 2 * point, 20 * np.eye(1))

    with pytest.raises(fit.FitError, match="50 iterations"):
        fit.minimise(slow, np.array([1e9]), 1, largest)

    def uphill(point):  # the gradient has the wrong sign, so no step lowers the value
        return fit.Derivatives(float(point @ point), -2 * point, 2 * np.eye(1))

    with pytest.raises(fit.FitError, match="20 halvings"):
        fit.minimise(uphill, np.array([1.0]), 1, largest)

    def broken(point):
        return fit.Derivatives(float("nan"), point, np.eye(1))

    with pytest.raises(fit.FitError, match="finite"):
        fit.minimise(broken, np.array([1.0]), 1, largest)


def test_a_step_that_overshoots_is_halved():
    def far(point):  # the full step lands four times as far on the other side
        return fit.Derivatives(float(point @ point), 2 * point, 0.4 * np.eye(1))

    assert abs(fit.minimise(far, np.array([1.0]), 1, largest).point[0]) < 0.01
