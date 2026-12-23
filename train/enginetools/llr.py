"""Logistic pentanomial log-likelihood ratio, recomputed independently of the runner (D-023).

The statistic is the generalized LLR of a multinomial distribution: for each hypothesis score s,
the maximum likelihood distribution with expectation s is found from the empirical distribution
(Van den Bergh, "Comparing the approximations for the generalized log likelihood ratio of a
multinomial distribution", Proposition 1.1, equations 1.2 and 1.3), and
LLR = N * sum_i phat_i * log(p1_i / p0_i).

Matching fastchess v1.8.3-alpha (matchmaking/sprt/sprt.cpp) to its printed precision needs its
exact numerics, so three of its choices are reproduced:

- pentanomial cells LL, LD, WL+DD, WD, WW with scores 0, 1/4, 1/2, 3/4, 1 (WL and DD merged);
- a zero count becomes 1e-3 before normalising, and N includes those 1e-3 terms;
- theta in equation 1.3 is found by the ITP method (Oliveira and Takahashi, ACM TOMS 47(1), 2021)
  with k1 = 0.1, k2 = 2, n0 = 0.99 and epsilon 1e-3, started from f(a) = +inf, f(b) = -inf.

`itp` below follows fastchess's routine step for step, including its handling of the infinite
starting values and of a reversed interval; the rest is written from the paper. The routine is
derived from fastchess, MIT License, Copyright (c) 2023 disservin.

`llr_exact` solves for theta to machine precision instead; it is reported beside the matching value
so that any effect of the runner's tolerance is visible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SCORES = (0.0, 0.25, 0.5, 0.75, 1.0)


@dataclass(frozen=True)
class Penta:
    """Pair outcomes from the first engine's point of view."""

    ll: int = 0
    ld: int = 0
    wl: int = 0
    dd: int = 0
    wd: int = 0
    ww: int = 0

    def pairs(self) -> int:
        return self.ll + self.ld + self.wl + self.dd + self.wd + self.ww

    def printed(self) -> list[int]:
        """The five numbers fastchess prints as Ptnml(0-2)."""
        return [self.ll, self.ld, self.wl + self.dd, self.wd, self.ww]


def logistic_score(elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def bounds(alpha: float, beta: float) -> tuple[float, float]:
    return math.log(beta / (1.0 - alpha)), math.log((1.0 - beta) / alpha)


def _regularize(count: int) -> float:
    return 1e-3 if count == 0 else float(count)


def _empirical(p: Penta) -> tuple[float, list[float]]:
    cells = [_regularize(c) for c in (p.ll, p.ld, p.dd + p.wl, p.wd, p.ww)]
    total = sum(cells)
    return total, [c / total for c in cells]


def itp(
    f, a: float, b: float, f_a: float, f_b: float, k1: float, k2: float, n0: float, eps: float
) -> float:
    if f_a > 0:
        a, b = b, a
        f_a, f_b = f_b, f_a
    n_half = math.ceil(math.log2(abs(b - a) / (2.0 * eps)))
    n_max = n_half + n0
    i = 0
    while abs(b - a) > 2.0 * eps:
        x_half = (a + b) / 2.0
        r = eps * 2.0 ** (n_max - i) - (b - a) / 2.0
        delta = k1 * (b - a) ** k2
        # With infinite f_a and f_b the regula falsi point is NaN; every comparison with NaN is
        # false, so the step falls back to bisection, as it does in C++.
        if math.isinf(f_a) or math.isinf(f_b):
            x_f = math.nan
        else:
            x_f = (f_b * a - f_a * b) / (f_b - f_a)
        diff = x_half - x_f
        sigma = diff / abs(diff) if diff != 0 and not math.isnan(diff) else math.nan
        x_t = x_f + sigma * delta if delta <= abs(diff) else x_half
        x_itp = x_t if abs(x_t - x_half) <= r else x_half - sigma * r
        f_itp = f(x_itp)
        if f_itp == 0.0:
            a = b = x_itp
        elif math.copysign(1.0, f_itp) < 0:
            a, f_a = x_itp, f_itp
        else:
            b, f_b = x_itp, f_itp
        i += 1
    return (a + b) / 2.0


def _theta_equation(probs: list[float], s: float):
    def f(x: float) -> float:
        return sum(ph * (a - s) / (1.0 + x * (a - s)) for a, ph in zip(SCORES, probs))

    return f


def _mle(probs: list[float], s: float, solve) -> list[float]:
    lo = -1.0 / (SCORES[-1] - s)
    hi = -1.0 / (SCORES[0] - s)
    theta = solve(_theta_equation(probs, s), lo, hi)
    return [ph / (1.0 + theta * (a - s)) for a, ph in zip(SCORES, probs)]


def _solve_itp(f, lo: float, hi: float) -> float:
    return itp(f, lo, hi, math.inf, -math.inf, 0.1, 2.0, 0.99, 1e-3)


def _solve_bisect(f, lo: float, hi: float) -> float:
    # f is decreasing in theta on (lo, hi): positive near lo, negative near hi.
    a, b = lo, hi
    for _ in range(200):
        m = (a + b) / 2.0
        if m in (a, b):
            break
        if f(m) > 0:
            a = m
        else:
            b = m
    return (a + b) / 2.0


def _llr(p: Penta, elo0: float, elo1: float, solve) -> float:
    total, probs = _empirical(p)
    p0 = _mle(probs, logistic_score(elo0), solve)
    p1 = _mle(probs, logistic_score(elo1), solve)
    return total * sum(ph * (math.log(b) - math.log(a)) for ph, a, b in zip(probs, p0, p1))


def llr(p: Penta, elo0: float, elo1: float) -> float:
    """The LLR as fastchess computes it (ITP tolerance included)."""
    return _llr(p, elo0, elo1, _solve_itp)


def llr_exact(p: Penta, elo0: float, elo1: float) -> float:
    """The same statistic with theta solved to machine precision."""
    return _llr(p, elo0, elo1, _solve_bisect)


def verdict(value: float, alpha: float, beta: float) -> str:
    lower, upper = bounds(alpha, beta)
    if value >= upper:
        return "H1"
    if value <= lower:
        return "H0"
    return "continue"
