"""The pass threshold of the held-out check: d + 2 * SE < 0, with the standard error over games."""

import numpy as np
import pytest

from tuner.check import heldout_check

# Three games of 1, 2 and 3 records. Sums per game -3, -2 and -7, so d = -12 / 6 = -2. What each
# game's sum differs from d times its length: -1, 2 and -1. SE = sqrt(3 / 2 * 6) / 6 = 0.5.
DIFFERENCE = np.array([-3.0, -2.5, 0.5, -7.0, 1.0, -1.0])
LENGTHS = np.array([1, 2, 3])


def test_hand_worked_example_with_games_of_unequal_length():
    result = heldout_check(DIFFERENCE, LENGTHS)
    assert (result.games, result.records) == (3, 6)
    assert result.mean == -2
    assert result.standard_error == 0.5
    assert result.bound == -1
    assert result.passed is True


def test_copying_the_records_within_each_game_does_not_shrink_the_error():
    copied = np.concatenate([np.tile(g, 50) for g in np.split(DIFFERENCE, [1, 3])])
    result = heldout_check(copied, LENGTHS * 50)
    assert result.mean == pytest.approx(-2, abs=1e-12)
    assert result.standard_error == pytest.approx(0.5, abs=1e-12)


def test_equality_fails():
    # Two games of one record: d = -2, SE = sqrt(2 * (1 + 1)) / 2 = 1.
    result = heldout_check(np.array([-3.0, -1.0]), np.array([1, 1]))
    assert (result.mean, result.standard_error, result.bound) == (-2, 1, 0)
    assert result.passed is False
    assert heldout_check(np.array([-3.0, -1.001]), np.array([1, 1])).passed is True


def test_no_change_and_a_worse_loss_fail():
    assert heldout_check(np.zeros(6), LENGTHS).passed is False
    assert heldout_check(-DIFFERENCE, LENGTHS).passed is False


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_a_value_that_is_not_finite_fails(value):
    changed = DIFFERENCE.copy()
    changed[4] = value
    assert heldout_check(changed, LENGTHS).passed is False


def test_fewer_than_two_games_fail():
    assert heldout_check(np.array([-3.0, -3.0]), np.array([2])).passed is False
    assert heldout_check(np.array([]), np.array([], dtype=np.int64)).passed is False


@pytest.mark.parametrize("lengths", [[1, 2], [1, 2, 4], [0, 3, 3]])
def test_lengths_that_do_not_fit_the_records_are_refused(lengths):
    with pytest.raises(ValueError, match="games"):
        heldout_check(DIFFERENCE, np.array(lengths))
