import math

import pytest

from enginetools.llr import Penta, bounds, llr, llr_exact, verdict

# Expected values were computed by fastchess v1.8.3-alpha's own SPRT code (sprt.o from the pinned
# build, linked into a one-line driver calling SPRT(0.05, 0.05, 0, 10, "logistic").getLLR(stats,
# true)), printed with %.17g. Outside the repository; the driver is described in D-023.
CASES = [
    # balanced: symmetric around one half, a small negative LLR
    (Penta(ll=5, ld=10, wl=15, dd=15, wd=10, ww=5), -0.099192144453817965),
    # all 2-0: the four empty cells are regularised to 1e-3, so 27 straight pair wins give only 0.77
    (Penta(ww=27), 0.76599616670016191),
    # task 06's pattern: 27 pairs 2-0, 2 at 1.5-0.5, 3 at 1-1
    (Penta(dd=3, wd=2, ww=27), 0.90772720580130672),
    (Penta(wd=1, ww=1), 0.056749213354164177),
    (Penta(), -4.1409187398200345e-06),
    (Penta(dd=4), -0.11153362759280847),
    (Penta(ll=3), -0.087648563903932594),
    (Penta(ll=2, ld=9, wl=25, wd=10, ww=4), 0.24137975429395575),
    (Penta(ww=400), 11.347319865389906),
    (Penta(ll=120, ld=800, wl=2000, dd=1500, wd=900, ww=200), 10.849230126620627),
    (Penta(wl=7), -0.19856321830708032),
]


@pytest.mark.parametrize("penta,expected", CASES)
def test_matches_runner(penta, expected):
    value = llr(penta, 0.0, 10.0)
    assert value == pytest.approx(expected, abs=1e-9)
    assert f"{value:.2f}" == f"{expected:.2f}"


@pytest.mark.parametrize("penta,expected", CASES)
def test_exact_root_close(penta, expected):
    # The runner stops its root search at theta tolerance 1e-3; the exact root differs by far less
    # than the printed precision on these vectors.
    assert llr_exact(penta, 0.0, 10.0) == pytest.approx(expected, abs=1e-3)


def test_wl_and_dd_merge():
    assert llr(Penta(wl=3, dd=4), 0, 10) == pytest.approx(llr(Penta(wl=7), 0, 10), abs=1e-12)
    assert Penta(wl=3, dd=4, ww=1).printed() == [0, 0, 7, 0, 1]


def test_mirror_changes_sign_of_direction():
    assert llr(Penta(ww=50, wd=20), 0, 10) > 0
    assert llr(Penta(ll=50, ld=20), 0, 10) < 0


def test_bounds_and_verdict():
    lower, upper = bounds(0.05, 0.05)
    assert lower == pytest.approx(math.log(0.05 / 0.95))
    assert upper == pytest.approx(2.9444389791664403)
    assert verdict(2.95, 0.05, 0.05) == "H1"
    assert verdict(-2.95, 0.05, 0.05) == "H0"
    assert verdict(2.9, 0.05, 0.05) == "continue"
