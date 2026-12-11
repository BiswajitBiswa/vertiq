import random

from vertiq import affinity


def _shop(seed=3):
    """Coffee buyers also take pastries; some pastry people never had coffee (the lookalikes); the rest eat
    burgers. Everyone buys about as much, so 'most active first' cannot tell them apart."""
    rnd = random.Random(seed)
    baskets = {}
    for n in range(90):
        baskets[f"c{n}"] = ["Cold Coffee", rnd.choice(["Brownie", "Croissant"]), "Muffin", rnd.choice(["Water", "Fries"])]
    for n in range(60):
        baskets[f"p{n}"] = ["Brownie", "Croissant", "Muffin", rnd.choice(["Water", "Fries"])]
    for n in range(150):
        baskets[f"b{n}"] = ["Burger", "Fries", rnd.choice(["Cola", "Water"]), rnd.choice(["Wings", "Nachos"])]
    return baskets


def test_buyers_first_then_lookalikes_when_they_beat_the_rule():
    r = affinity.theme(_shop(), ["coffee"])
    assert r["status"] == "ok" and r["picked"] == "lookalikes"
    assert r["check"]["wins"] and r["check"]["auc"] > r["check"]["rule_auc"]
    ids = [e for e, _ in r["entities"]]
    assert set(ids[:90]) == {f"c{n}" for n in range(90)}                   # buyers first, score 1.0
    assert all(s == 1.0 for _, s in r["entities"][:90])
    more = ids[90:]
    assert more and all(e.startswith("p") for e in more)                 # then pastry people, no burger eaters
    assert all(0 <= s < 1 for _, s in r["entities"][90:])
    assert r["items"][0]["item"] == "Cold Coffee"
    assert {x["item"] for x in r["related"]} >= {"Muffin"}


def test_no_shared_taste_means_buyers_only():
    rnd = random.Random(5)
    menu = [f"Dish {i}" for i in range(30)]
    baskets = {f"g{n}": rnd.sample(menu, 4) + (["Masala Tea"] if n % 3 == 0 else []) for n in range(300)}
    r = affinity.theme(baskets, ["tea"])
    assert r["picked"] == "buyers" and not r["check"]["wins"]
    assert len(r["entities"]) == r["buyers"] == 100


def test_few_buyers_learning_and_known_count_as_buyers():
    baskets = {"a": ["Tea"], "b": ["Coffee"], "c": ["Fries"]}
    r = affinity.theme(baskets, ["tea"], known=["c", "zz"])
    assert r["status"] == "learning" and r["picked"] == "buyers"
    assert [e for e, _ in r["entities"]] == ["a", "c", "zz"]
    assert affinity.theme(baskets, [])["entities"] == []


def test_whole_words_only():
    r = affinity.theme({"a": ["Steak"], "b": ["Tea Latte"]}, ["tea"])
    assert [e for e, _ in r["entities"]] == ["b"]
