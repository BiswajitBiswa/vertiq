"""Comparing two message variants (e.g. "usual": stick to what they buy, vs "explore": suggest
something new), each against the other and against a control group kept out on purpose."""
from __future__ import annotations

import math

from .learn import two_proportion_p

MIN_ARM = 30
ARMS = ("usual", "explore")


def compare(tally: dict[str, list[int]], window_days: int, *, a: str = "usual", b: str = "explore",
            min_arm: int = MIN_ARM, alpha: float = 0.05) -> dict:
    """`tally`: {arm: [returned, sent]} for both arms (and optionally "control")."""
    rate = {k: (round(x / n, 4) if n else None) for k, (x, n) in tally.items()}
    out = {"window_days": window_days, "arms": {k: {"sent": n, "returned": x, "rate": rate[k]} for k, (x, n) in tally.items()}}
    (xa, na), (xb, nb) = tally.get(a, [0, 0]), tally.get(b, [0, 0])
    if na < min_arm or nb < min_arm:
        out.update(status="learning", verdict=f"needs {min_arm} finished sends in each arm")
        return out
    p = two_proportion_p(xb, nb, xa, na)
    winner = b if rate[b] > rate[a] else a
    out.update(status="ok", p_value=round(p, 5), winner=winner if p < alpha else None,
               verdict=(("Suggesting something new brings more people back" if winner == b
                         else "Their usual brings more people back") if p < alpha else "No clear difference yet"))
    return out


def chance_better(x_a: int, n_a: int, x_b: int, n_b: int) -> float:
    """P(rate B > rate A) from tallies (x successes of n), with flat Beta(1, 1) priors: "the chance messaging beats
    the control group". Exact (a finite sum over B's successes), not simulated. 0.5 when nothing is known."""
    if min(x_a, n_a, x_b, n_b) < 0 or x_a > n_a or x_b > n_b:
        raise ValueError("tallies need 0 <= x <= n")
    a1, b1, a2, b2 = x_a + 1, n_a - x_a + 1, x_b + 1, n_b - x_b + 1

    def lbeta(p: float, q: float) -> float:
        return math.lgamma(p) + math.lgamma(q) - math.lgamma(p + q)
    total = sum(math.exp(lbeta(a1 + i, b1 + b2) - math.log(b2 + i) - lbeta(1 + i, b2) - lbeta(a1, b1)) for i in range(a2))
    return min(1.0, max(0.0, total))
