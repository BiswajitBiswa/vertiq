"""Customer choices from line items: what sells together (combos), what a customer would likely
try next (cross-sell), and items people buy again on a cycle (refills).

  combos       two items on the same bill far more often than chance (lift), for combo offers
  cross_sell   people who buy A tend to buy B too; the people with A and never B are the audience
  next_items   per customer: what they haven't tried that people like them buy
  refills      items bought again on a steady cycle, and who is due now
  theme        who would like a theme ("coffee", "christmas"): its buyers, then non-buyers who shop like them,
               only when that beats picking the most active non-buyers on buyers it was not shown

Lift = how many times more often two things go together than if choices were independent:
1.0 is chance, 2.0 is twice as often. Only pairs seen at least MIN_PAIR times, and on at least 1 in 1,000
bills (or customers) in large data, count, so a single big order or two rare items never make a pattern.
Combos rank by how often the pair occurs times log2 of its lift: frequent strong pairs first, not the
rarest. Plain data in: [(customer id, bill id, when, item name)].
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from itertools import combinations
from statistics import median

from . import harness
from .learn import auc

MIN_PAIR = 5
MIN_BASKETS = 30
MAX_ITEMS_PER_BILL = 30
THEME_MIN_BUYERS = 20     # buyers a theme needs before non-buyers are ranked (fewer: its buyers only)
THEME_MIN_HIDDEN = 10     # buyers the check hides and must find again, in all
THEME_FOLDS = 3


def clean_item(name) -> str:
    """An item name as it should be compared: spaces collapsed, placeholders ("item") dropped."""
    n = " ".join(str(name or "").split())[:60]
    return "" if n.lower() in ("", "item") else n


def analyse(lines, min_pair: int = MIN_PAIR, min_buyers: int = 5) -> dict:
    """Everything affinity knows from [(customer id, bill id, when, item name)]. `min_buyers`: repeat buyers an
    item needs before its refill cycle is given (fewer suits a small shop, at the cost of noisier cycles)."""
    bills: dict[str, set] = defaultdict(set)
    owner: dict[str, str] = {}
    bought: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))   # cid -> item -> [dates]
    for cid, tid, at, item in lines:
        bills[tid].add(item)
        owner[tid] = cid
        bought[cid][item].append(at)
    n_bills = len(bills)
    result = {"bills": n_bills, "customers": len(bought), "status": "ok", "combos": [], "cross_sell": [],
              "refills": [], "top_items": [], "_lifts": {}, "_bought": {}, "_cycles": {}}
    if n_bills < MIN_BASKETS:
        result["status"] = "learning"
        return result
    item_bills: Counter = Counter()
    pair_bills: Counter = Counter()
    for items in bills.values():
        items = sorted(items)[:MAX_ITEMS_PER_BILL]
        item_bills.update(items)
        pair_bills.update(combinations(items, 2))
    n_cust = len(bought)
    item_cust = Counter(i for items in bought.values() for i in items)
    pair_cust: Counter = Counter()
    for items in bought.values():
        pair_cust.update(combinations(sorted(items)[:MAX_ITEMS_PER_BILL * 3], 2))
    result["top_items"] = [{"item": i, "customers": c, "share": round(100 * c / n_cust, 1)}
                           for i, c in item_cust.most_common(8)]
    result["combos"] = _combos(pair_bills, item_bills, n_bills, max(min_pair, math.ceil(n_bills / 1000)))
    lifts, cross = _cross_sell(pair_cust, item_cust, n_cust, bought, max(min_pair, math.ceil(n_cust / 1000)))
    result["cross_sell"], result["_lifts"] = cross, lifts
    result["_bought"] = {cid: {i: max(ds) for i, ds in items.items()} for cid, items in bought.items()}
    result["refills"], result["_cycles"] = _refills(bought, min_buyers)
    return result


def _combos(pair_bills: Counter, item_bills: Counter, n: int, min_pair: int = 5) -> list[dict]:
    out = []
    for (a, b), together in pair_bills.items():
        if together < min_pair:
            continue
        lift = together * n / (item_bills[a] * item_bills[b])
        if lift < 1.3:
            continue
        out.append({"items": [a, b], "bills_together": together, "lift": round(lift, 2),
                    "a_then_b": round(100 * together / item_bills[a], 1),
                    "b_then_a": round(100 * together / item_bills[b], 1)})
    out.sort(key=lambda c: (-c["bills_together"] * math.log2(c["lift"]), c["items"]))
    return out[:10]


def _cross_sell(pair_cust: Counter, item_cust: Counter, n: int, bought: dict, min_pair: int = 5):
    lifts: dict[str, dict[str, float]] = defaultdict(dict)
    pairs = []
    for (a, b), both in pair_cust.items():
        if both < min_pair:
            continue
        lift = both * n / (item_cust[a] * item_cust[b])
        if lift < 1.2:
            continue
        lifts[a][b] = lifts[b][a] = round(lift, 3)
        for x, y in ((a, b), (b, a)):
            pairs.append({"from": x, "to": y, "lift": round(lift, 2),
                          "also_buy_pct": round(100 * both / item_cust[x], 1),
                          "audience": item_cust[x] - both})
    pairs.sort(key=lambda p: (-(p["lift"] * min(p["audience"], 100)), p["from"], p["to"]))
    return {k: dict(v) for k, v in lifts.items()}, pairs[:10]


def _refills(bought: dict, min_buyers: int = 5):
    """Items people buy again on a steady cycle: each repeat buyer's median gap, then the median
    across buyers. Needs `min_buyers` repeat buyers (5 by default). Returns (summary, {item: cycle days})."""
    gaps_by_item: dict[str, list] = defaultdict(list)
    for items in bought.values():
        for item, dates in items.items():
            days = sorted({d.date() for d in dates})
            gaps = [(days[i] - days[i - 1]).days for i in range(1, len(days))]
            if gaps:
                gaps_by_item[item].append(median(gaps))
    cycles = {i: float(median(g)) for i, g in gaps_by_item.items() if len(g) >= min_buyers and median(g) >= 3}
    summary = sorted(({"item": i, "cycle_days": round(c), "repeat_buyers": len(gaps_by_item[i])}
                      for i, c in cycles.items()), key=lambda r: -r["repeat_buyers"])
    return summary[:10], cycles


def next_items(a: dict, customer_id: str, limit: int = 3) -> list[dict]:
    """What this customer hasn't tried, ranked by how strongly their own items point to it."""
    mine = a["_bought"].get(customer_id) or {}
    scores: dict[str, float] = {}
    because: dict[str, str] = {}
    for item in mine:
        for other, lift in (a["_lifts"].get(item) or {}).items():
            if other in mine:
                continue
            if lift > scores.get(other, 0):
                scores[other], because[other] = lift, item
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    return [{"item": i, "lift": round(s, 2), "because": because[i], "confident": s >= 1.5} for i, s in ranked]


def due_refills(a: dict, customer_id: str, today: datetime, early: int = 3, late: int = 10) -> list[dict]:
    """Items on a cycle this customer is due to buy again (from `early` days before to `late` after)."""
    out = []
    for item, last in (a["_bought"].get(customer_id) or {}).items():
        cycle = a["_cycles"].get(item)
        if not cycle:
            continue
        due = last + timedelta(days=cycle)
        off = (today - due).days
        if -early <= off <= late:
            out.append({"item": item, "cycle_days": round(cycle), "days_from_due": off})
    return sorted(out, key=lambda r: abs(r["days_from_due"]))


def theme(baskets: dict, words, known=(), min_pair: int = MIN_PAIR, reach: float = 1.0,
          level: float = harness.CONFIDENCE) -> dict:
    """Who would like a theme, from what each entity bought. `baskets`: {entity id: [item names]};
    `words`: the theme's words, matched as whole words in item names ("coffee" finds "Cold Coffee");
    `known`: ids already known to like it (they count as buyers even with no matching item).

    Theme items are the items whose names match. Buyers come first (score 1.0, most theme items first).
    Then up to `reach` x buyers non-buyers who shop like them: each item's weight is how much more often
    buyers have it than non-buyers (log ratio, items held by at least `min_pair` entities), and an entity's
    score is the sum of its items' weights (a mean loses to plain activity: someone who buys a lot is
    likely to buy any theme, and a sum keeps that). That ranking is used only when it beats the rule "most active
    non-buyers first" on buyers it was not shown: the check hides a third of the buyers at a time, removes
    their theme items, and measures how high each ranking puts them among all non-buyers (AUC, gain clear
    at `level` by a bootstrap over entities). Otherwise the answer is the buyers only.

    Returns {"status": "ok" | "learning", "picked": "lookalikes" | "buyers", "entities": [(id, score)],
    "items": theme items, "related": items buyers have far more often, "buyers", "relevance", "check"}.
    A lookalike's score is the share of non-buyers ranked below it."""
    words = [w.strip() for w in (words or []) if str(w).strip()]
    ents = {str(e): {c for c in map(clean_item, items or []) if c} for e, items in (baskets or {}).items()}
    ents = {e: s for e, s in ents.items() if s}
    out = {"status": "learning", "picked": "buyers", "entities": [], "items": [], "related": [], "buyers": 0,
           "relevance": {}, "check": {}}
    if not words:
        return out
    pat = re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b", re.I)
    catalogue = {i for s in ents.values() for i in s}
    themed = {i for i in catalogue if pat.search(i)}
    hits = Counter()
    for e, items in (baskets or {}).items():
        hits[str(e)] += sum(1 for i in items or [] if clean_item(i) in themed)
    known = {str(k) for k in known or ()}
    buyers = {e for e, s in ents.items() if s & themed} | (known & ents.keys())
    ranked_buyers = sorted(buyers | known, key=lambda e: (-hits[e], e))
    out["entities"] = [(e, 1.0) for e in ranked_buyers]
    out["buyers"] = len(ranked_buyers)
    out["items"] = [{"item": i, "buyers": c} for i, c in
                    Counter(i for e in buyers for i in ents[e] & themed).most_common(10)]
    out["relevance"] = {"catalogue_share": round(100 * len(themed) / len(catalogue), 1) if catalogue else 0.0,
                        "entity_share": round(100 * len(buyers) / len(ents), 1) if ents else 0.0}
    others = [e for e in ents if e not in buyers]
    if len(buyers) < THEME_MIN_BUYERS or not others:
        return out
    out["status"] = "ok"
    weights, lifts = _theme_weights(ents, buyers, themed, min_pair)
    out["related"] = [{"item": i, "lift": round(lifts[i][0], 2), "buyers": lifts[i][1]}
                      for i in sorted(lifts, key=lambda i: (-weights[i], i)) if lifts[i][0] >= 1.3][:10]
    out["check"] = check = _theme_check(ents, buyers, themed, min_pair, level)
    if not check.get("wins"):
        return out
    scores = {e: _theme_score(ents[e], weights) for e in others}
    order = sorted(others, key=lambda e: (-scores[e], -len(ents[e]), e))
    n = len(order)
    take = [e for e in order[:max(1, round(reach * len(buyers)))] if scores[e] > 0]
    out["entities"] += [(e, round(1 - (r + 1) / n, 3)) for r, e in enumerate(take)]
    out["picked"] = "lookalikes"
    return out


def _theme_weights(ents: dict, buyers: set, themed: set, min_pair: int):
    """{item: log ratio of buyers' share to non-buyers' share}, and {item: (lift, buyers with it)}."""
    b, o = Counter(), Counter()
    for e, items in ents.items():
        (b if e in buyers else o).update(items - themed)
    nb, no = len(buyers), len(ents) - len(buyers)
    weights, lifts = {}, {}
    for i in b.keys() | o.keys():
        if b[i] + o[i] < min_pair:
            continue
        weights[i] = math.log(((b[i] + 0.5) / (nb + 1)) / ((o[i] + 0.5) / (no + 1)))
        lifts[i] = ((b[i] / nb) / ((b[i] + o[i]) / len(ents)), b[i])
    return weights, lifts


def _theme_score(items: set, weights: dict) -> float:
    return sum(weights[i] for i in items if i in weights)


def _theme_fold(key: str) -> int:
    return int(hashlib.md5(key.encode(), usedforsecurity=False).hexdigest(), 16) % THEME_FOLDS


def _theme_check(ents: dict, buyers: set, themed: set, min_pair: int, level: float) -> dict:
    """Hide each third of the buyers in turn (their theme items removed, so they look like everyone else),
    rank all non-buyers, and see how high the hidden buyers land: the lookalike ranking against the
    rule (most items first)."""
    keys, pred, base, y = [], [], [], []
    for f in range(THEME_FOLDS):
        hidden = {e for e in buyers if _theme_fold(e) == f and ents[e] - themed}
        if not hidden:
            continue
        seen = {e: (s - themed if e in hidden else s) for e, s in ents.items()
                if e in hidden or e not in buyers or _theme_fold(e) != f}
        weights, _ = _theme_weights(seen, buyers - hidden, themed, min_pair)
        for e, s in seen.items():
            if e in buyers and e not in hidden:
                continue
            keys.append(e)
            pred.append(_theme_score(s, weights))
            base.append(float(len(s)))
            y.append(1 if e in hidden else 0)
    n_hidden = sum(y)
    if n_hidden < THEME_MIN_HIDDEN or n_hidden == len(y):
        return {"hidden": n_hidden, "wins": False, "reason": "too few buyers to check"}
    a, r = auc(pred, y), auc(base, y)
    ci = harness.bootstrap(keys, pred, base, y, "classify", level=level)
    wins = bool(ci) and ci["gain_ci"][0] > 0
    return {"hidden": n_hidden, "auc": round(a, 3), "rule_auc": round(r, 3), "gain_ci": ci.get("gain_ci"),
            "level": level, "wins": wins}


def public(a: dict) -> dict:
    """The analysis without its private lookup tables, for the API."""
    return {k: v for k, v in a.items() if not k.startswith("_")}
