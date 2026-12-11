"""First-visit insights compare like with like: first visits with no amount (a check-in) are in no bill-size band, so
they never make every band look better than "the rest"."""
import random
from datetime import datetime, timedelta

from vertiq import affinity, insights
from vertiq.features import Visit

NOW = datetime(2026, 12, 1)


def test_bill_size_bands_are_compared_with_each_other_only():
    """Bill size has no effect among billed first visits; 150 first visits with no amount (check-ins) almost never
    return. Before the fix every band was 'more' than a rest diluted by those check-ins."""
    rnd = random.Random(7)
    hist = {}
    for i in range(300):                                     # billed first visits: 40% return, whatever the size
        t = NOW - timedelta(days=rnd.randint(60, 200))
        vs = [Visit(t, rnd.choice([150.0, 300.0, 600.0]) + rnd.random())]
        if rnd.random() < 0.4:
            vs.append(Visit(t + timedelta(days=rnd.randint(3, 20)), 300.0))
        hist[f"B{i}"] = vs
    for i in range(150):                                     # check-in first visits, no amount: 2% return
        t = NOW - timedelta(days=rnd.randint(60, 200))
        vs = [Visit(t, 0.0)] + ([Visit(t + timedelta(days=5), 200.0)] if rnd.random() < 0.02 else [])
        hist[f"Q{i}"] = vs
    found = insights._first_visit_drivers(hist, NOW, 30, {})
    more = [c for c in found if c.get("key", "").startswith("first_bill") and "more" in c["title"]]
    assert len(more) < 3
    assert all(c["evidence"]["group"] + c["evidence"]["others"] == 300 for c in found if c["key"].startswith("first_bill"))


def test_refill_cycles_can_ask_for_fewer_repeat_buyers():
    lines = []
    for c in range(3):                                       # three buyers of Tea, each every 7 days
        for k in range(4):
            lines.append((f"C{c}", f"C{c}-{k}", NOW - timedelta(days=7 * k), "Tea"))
    for b in range(40):                                      # enough other bills for affinity to run
        lines.append((f"X{b}", f"X{b}", NOW - timedelta(days=b), "Bun"))
    assert "Tea" not in affinity.analyse(lines)["_cycles"]                       # default: 5 repeat buyers
    assert affinity.analyse(lines, min_buyers=3)["_cycles"]["Tea"] == 7.0
