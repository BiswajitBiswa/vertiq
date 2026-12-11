"""chance_better: the exact chance one rate beats another, checked against simulation and symmetry."""
import random

import pytest

from vertiq.experiments import chance_better


def test_chance_better_matches_simulation_and_symmetry():
    rnd = random.Random(1)
    for x_a, n_a, x_b, n_b in [(10, 100, 15, 100), (3, 40, 1, 40), (50, 400, 70, 420)]:
        sim = sum(rnd.betavariate(x_b + 1, n_b - x_b + 1) > rnd.betavariate(x_a + 1, n_a - x_a + 1) for _ in range(40000)) / 40000
        exact = chance_better(x_a, n_a, x_b, n_b)
        assert abs(exact - sim) < 0.01
        assert abs(exact + chance_better(x_b, n_b, x_a, n_a) - 1) < 1e-9       # B beats A, or A beats B
    assert chance_better(0, 0, 0, 0) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        chance_better(5, 3, 1, 2)
