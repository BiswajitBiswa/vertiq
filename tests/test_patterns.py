import random
from datetime import datetime, timedelta

from vertiq import patterns
from vertiq.contract import Dataset, Entity, Event

NOW = datetime(2026, 9, 30)
MENU = {"Margherita": "Pizza", "Farmhouse": "Pizza", "Cola": "Drinks", "Lemonade": "Drinks", "Fries": "Sides", "Salad": "Sides"}


def _orders(n=400, seed=5, planted=True):
    """Orders with a channel, a payment method, a time and line items, each drawn independently. Planted (only
    when `planted`): online orders rarely include a drink (10% against 60%), and orders with pizza are worth
    more. Everything else is unrelated."""
    rnd = random.Random(seed)
    events = []
    for i in range(n):
        online = rnd.random() < 0.4
        items = []
        pizza = rnd.random() < 0.5
        if pizza:
            items.append(rnd.choice(["Margherita", "Farmhouse"]))
        if rnd.random() < ((0.1 if online else 0.6) if planted else 0.4):
            items.append(rnd.choice(["Cola", "Lemonade"]))
        if rnd.random() < 0.5:
            items.append(rnd.choice(["Fries", "Salad"]))
        value = (300 if (pizza and planted) else 200) + rnd.gauss(0, 40)
        at = (NOW - timedelta(days=rnd.randint(0, 60))).replace(hour=rnd.randint(9, 21), minute=rnd.randint(0, 59))
        events.append(Event(f"C{rnd.randint(1, 300)}", at, "order", value,
                            {"channel": "online" if online else "store", "payment": rnd.choice(["card", "cash", "wallet"])},
                            tuple((x, 1) for x in items)))
    return Dataset([Entity(f"C{i}") for i in range(1, 301)], events)


def test_planted_patterns_are_found_and_described():
    r = patterns.find(_orders(), item_groups=MENU, noun="orders", currency="₹")
    texts = " | ".join(f["text"] for f in r["found"])
    assert any(f["kind"] == "rate" and {f["feature"], f["outcome"]} == {"channel = online", "includes Drinks"} for f in r["found"])
    assert "of orders where channel is online include Drinks" in texts or "of orders that include Drinks have channel online" in texts
    assert any(f["kind"] == "value" and f["feature"] == "includes Pizza" and f["with"] > f["without"] for f in r["found"])
    assert "payment" not in texts                                   # noise stays out
    assert r["tested"] > r["features"]


def test_nothing_is_found_in_random_data():
    false = sum(len(patterns.find(_orders(seed=s, planted=False), item_groups=MENU)["found"]) for s in range(10))
    assert false <= 2


def test_small_data_waits():
    assert patterns.find(_orders(n=12))["status"] == "learning"


def test_column_names_and_yes_no_flags_read_as_words():
    assert patterns._where("payment_mode = Cash") == "where payment mode is Cash"
    assert patterns._where("is_return = True") == "marked return"
    assert patterns._where("no_guest = False") == "not marked no guest"
    assert patterns._does("no_guest = True") == "are marked no guest"
    assert patterns._does("PaymentMode = Card") == "have payment mode Card"


def test_records_without_a_time_of_day_get_no_part_of_day():
    ds = _orders(n=100)
    dated = [Event(e.entity, e.at.replace(hour=0, minute=0, second=0), e.type, e.value, e.attrs, e.items) for e in ds.events[:50]]
    _feats, per_event = patterns.features(Dataset(ds.entities, dated + ds.events[50:]))
    assert not any(src == "part_of_day" for s in per_event[:50] for src, _label in s)
    assert all(any(src == "part_of_day" for src, _label in s) for s in per_event[50:])


def test_two_files_report_patterns_not_how_they_were_exported():
    """Bills carry an amount and an in-store channel; check-ins carry neither an amount nor that channel. Neither fact
    is a pattern: amounts are compared among bills only, and features of one file are not compared with the other."""
    bills = _orders(n=300).events
    rnd = random.Random(3)
    checkins = [Event(f"C{rnd.randint(1, 300)}", NOW - timedelta(days=rnd.randint(0, 60), hours=rnd.randint(0, 9)), "check-in",
                      0.0, {"channel": "qr"}) for _ in range(150)]
    ds = Dataset([Entity(f"C{i}") for i in range(1, 301)],
                 [Event(e.entity, e.at, "bill", e.value, e.attrs, e.items) for e in bills] + checkins)
    found = patterns.find(ds, item_groups=MENU, noun="visits", currency="₹")["found"]
    texts = " | ".join(f["text"] for f in found)
    assert "type is bill average" not in texts and "channel is qr" not in texts and "have type bill" not in texts
    assert any(f["kind"] == "value" and f["feature"] == "includes Pizza" for f in found)       # bills still compared


def test_records_missing_a_column_are_left_out_of_its_comparisons():
    """Half the records come from a file with no channel, payment or items. Among the rest nothing is related, so
    "store orders include pizza more than the rest" must not come from comparing against records with no items."""
    ds = _orders(n=300, planted=False)
    rnd = random.Random(9)
    bare = [Event(f"C{rnd.randint(1, 300)}", e.at - timedelta(days=61), "order", e.value) for e in ds.events]
    found = patterns.find(Dataset(ds.entities, ds.events + bare), item_groups=MENU)["found"]
    assert [f["text"] for f in found if f["kind"] == "rate"] == []
