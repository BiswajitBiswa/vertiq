"""Generic tasks: the questions any domain can ask of its own history.

  predict_event   will an event of a given type happen to an entity within N days?
                  (a customer returns, a machine breaks down, a patient is readmitted, an invoice is paid late)
  predict_value   how much will the next event of a given type be worth?
  predict_uplift  how much does an action (from Dataset.actions, with a held-out control group) change
                  the chance of the event, and for which entities?
                  (next bill, repair cost, length of stay, order value)

Both build examples at several past cutoffs from only what was known at each one, add the pack's
plugin features, run the evaluation gate against the obvious baseline, and return a Task you can
score entities with, each score explained in words.
"""
from __future__ import annotations

import math
from collections import Counter
from datetime import datetime, timedelta

from . import harness, plugins, survival
from .contract import Dataset, Event
from .features import Visit, cohort_cadence, snapshot

TOP_TYPES = 8


def _visits(events: list[Event]) -> list[Visit]:
    return [Visit(e.at, float(e.value or 0)) for e in events]


class _Builder:
    """Turns a dataset into feature rows at a cutoff: generic features + per-type counts + plugins."""

    def __init__(self, ds: Dataset, target: str, history: set | None, pack: str | None, use_survival: bool = False,
                 cache: dict | None = None, train: set | None = None):
        self.ds, self.target, self.history, self.pack = ds, target, history, pack
        self.train = set(train) if train is not None else None
        # rows without plugin features and cohort cadences, shared by tasks built on the same dataset
        # (vertiq.autotune's trials); plugin features are added fresh to a copy every time
        self.cache = cache
        self.use_survival, self.window, self._km = use_survival, 30, {}
        self.by = ds.by_entity()
        # cohort statistics (the business's cadence, survival curve and size) come from entities that may train:
        # an entity outside `train` is scored, but its records never shape the model or the inputs it learns from
        self.cohort = self.by if self.train is None else {k: v for k, v in self.by.items() if k in self.train}
        self.groups = ds.groups()
        self.ents = {e.id: e for e in ds.entities}
        self.types = [t for t, _n in Counter(e.type for e in ds.events).most_common(TOP_TYPES)]
        self.feature_fns = plugins.features_for(pack)
        # segment dimensions for the gate's segment check, read from the data: entity groups and entity-table
        # labels with 2 to 12 values
        labels: dict[str, set] = {}
        for e in ds.entities:
            for k, v in (e.attrs or {}).items():
                if isinstance(v, str) and v.strip() not in ("", "-"):
                    labels.setdefault(k, set()).add(v.strip())
        self.seg_attrs = sorted(k for k, vs in labels.items() if 2 <= len(vs) <= 12)
        self.seg_group = 2 <= len({g for g in self.groups.values() if g}) <= 12

    def segments(self, eid: str, f: dict) -> dict:
        """The row's segment labels: its group, its entity-table labels, and how much history it had."""
        n = round(math.expm1(f.get("log_freq", 0.0)))
        seg = {"history": "one record" if n <= 1 else "2 to 5 records" if n <= 5 else "more than 5 records"}
        if self.seg_group and self.groups.get(eid):
            seg["group"] = self.groups[eid]
        attrs = (self.ents.get(eid).attrs or {}) if self.ents.get(eid) else {}
        for k in self.seg_attrs:
            v = attrs.get(k)
            if isinstance(v, str) and v.strip():
                seg[k] = v.strip()
        return seg

    def hist(self, eid: str, cut: datetime) -> list[Event]:
        return [e for e in self.by.get(eid, []) if e.at < cut and (self.history is None or e.type in self.history)]

    def _key(self, *rest) -> tuple:
        return (self.target, frozenset(self.history) if self.history is not None else None, self.use_survival,
                self.window, frozenset(self.train) if self.train is not None else None) + rest

    def row(self, eid: str, cut: datetime, cadence: float) -> dict | None:
        if self.cache is None:
            return self._row(eid, cut, cadence)
        key = self._key("row", cut, cadence, eid)
        if key not in self.cache:
            self.cache[key] = self._row(eid, cut, cadence, plugins_too=False)
        base = self.cache[key]
        if base is None:
            return None
        f = dict(base)
        if self.feature_fns:
            before = [e for e in self.by.get(eid, []) if e.at < cut]
            ent = self.ents.get(eid)
            for fn in self.feature_fns:
                f.update({str(k): float(v) for k, v in (fn(ent, before, cut) or {}).items()})
        return f

    def _row(self, eid: str, cut: datetime, cadence: float, plugins_too: bool = True) -> dict | None:
        before = [e for e in self.by.get(eid, []) if e.at < cut]
        h = [e for e in before if self.history is None or e.type in self.history]
        f = snapshot(_visits(h), cut, cadence, self.groups.get(eid, ""), len(self.cohort)) if h else None
        if f is None:
            return None
        tgt = [e for e in before if e.type == self.target]
        f["n_target"] = math.log1p(len(tgt))
        f["since_target"] = math.log1p((cut - tgt[-1].at).days) if tgt else math.log1p(3650)
        for t in self.types:
            f[f"n90:{t}"] = sum(1 for e in before if e.type == t and e.at >= cut - timedelta(days=90))
        if self.use_survival:
            f["km_within"] = self.km_within(eid, before, cut)
        if plugins_too:
            ent = self.ents.get(eid)
            for fn in self.feature_fns:
                f.update({str(k): float(v) for k, v in (fn(ent, before, cut) or {}).items()})
        return f

    def km_within(self, eid: str, before: list[Event], cut: datetime) -> float:
        """P(target within the window | time since the last target event), from the cohort's survival
        curve at this cutoff, rescaled by the entity's own rhythm (vertiq.survival)."""
        typ = self.target if self.target else None
        if cut not in self._km:
            d, o = survival.gaps(self.cohort, cut, typ)
            obs = sorted(x for x, ok in zip(d, o) if ok and x > 0)
            self._km[cut] = (survival.kaplan_meier(d, o), obs[len(obs) // 2] if obs else float(self.window))
        curve, cohort = self._km[cut]
        ts = [e.at for e in before if typ is None or e.type == typ]
        if not ts:
            return 0.0
        scale = survival.rhythm(before, cut, typ, cohort) / max(cohort, 1.0)
        return round(survival.within(curve, (cut - max(ts)).days, self.window, scale), 6)

    def cadence(self, cut: datetime, window: int) -> float:
        key = self._key("cadence", cut, window)
        if self.cache is not None and key in self.cache:
            return self.cache[key]
        hist = {eid: _visits(self.hist(eid, cut)) for eid in self.cohort}
        c = cohort_cadence(hist, cut, float(window))
        if self.cache is not None:
            self.cache[key] = c
        return c

    def cutoffs(self, window: int, n: int) -> list[datetime]:
        evs = [e for v in self.cohort.values() for e in v]          # placed by the training entities' own records
        if not evs:
            return []
        ref = Dataset([], evs).reference_now() if self.train is not None else self.ds.reference_now()
        first = min(e.at for e in evs)
        out = []
        for k in range(1, n + 1):
            cut = ref - timedelta(days=window * k)
            if cut <= first + timedelta(days=window):
                break
            out.append(cut)
        return out


def _baseline_event(row: dict, window: int) -> float:
    """The obvious rule: the more recently this event last happened, the likelier it happens again."""
    days = math.expm1(row["since_target"])
    return 1.0 / (1.0 + days / max(1, window))


_WORDS = {"log_recency": "time since the last event", "log_due": "overdue against its own rhythm",
          "trend": "events this quarter vs last", "log_freq": "number of past events", "one_visit": "only one event so far",
          "log_avg_bill": "average value", "spend_trend": "value trend", "gap_cv": "irregular timing",
          "weekend_share": "share on weekends", "log_tenure": "time since the first event", "rel_recency": "quiet vs the group"}


def _label(name: str, target: str) -> str:
    if name == "since_target":
        return f"time since the last {target}"
    if name == "n_target":
        return f"number of past {target} events"
    if name.startswith("n90:"):
        return f"{name[4:] or 'untyped'} events in the last 90 days"
    if name.startswith("sector:"):
        return f"being in group {name[7:]}"
    if name.split(":", 1)[0] in ("count", "since", "share", "sum", "group_rate", "attr"):
        from .menu import words
        return words(name)
    return _WORDS.get(name, name.replace("_", " "))


class Task:
    def __init__(self, kind: str, builder: _Builder, window: int, learner: str, result: dict):
        self.kind, self.b, self.window, self.learner_name, self.result = kind, builder, window, learner, result
        self.model = result.get("model")

    @property
    def status(self) -> str:
        return self.result["status"]

    def report(self) -> dict:
        return {k: v for k, v in self.result.items() if k != "model"} | {"task": self.kind, "target": self.b.target,
                                                                         "window_days": self.window}

    def rows_at(self, at: datetime) -> dict[str, dict]:
        """Every entity's feature row at a moment, for drift checks (vertiq.drift) between two moments."""
        cad = self.b.cadence(at, self.window)
        return {eid: r for eid in self.b.by if (r := self.b.row(eid, at, cad)) is not None}

    def score(self, entity_id: str, at: datetime | None = None, top: int = 3) -> dict | None:
        """The prediction for one entity now (or at `at`), with the strongest reasons either way."""
        if self.model is None:
            return None
        if at is None and "_now" not in self.__dict__:
            self._now = self.b.ds.reference_now() + timedelta(seconds=1)        # the data's "today", once
        cut = at or self._now
        # the cohort's cadence is the same for every entity at one moment: computed once, not once per entity
        cad = self.__dict__.setdefault("_cadence", {})
        if cut not in cad:
            cad[cut] = self.b.cadence(cut, self.window)
        f = self.b.row(entity_id, cut, cad[cut])
        if f is None:
            return None
        raw = self.model.predict(f, self.b.groups.get(entity_id))
        out = {"entity": entity_id}
        if self.kind == "event":
            out["chance"] = round(raw, 4)
        else:
            out["value"] = round(math.expm1(raw), 2)
        contrib = self.model.contributions(f) if hasattr(self.model, "contributions") else []   # optional for custom learners
        pushes = [(k, c) for k, c in contrib if abs(c) >= 0.05][: top * 2]
        out["raises"] = [_label(k, self.b.target) for k, c in pushes if c > 0][:top]
        out["lowers"] = [_label(k, self.b.target) for k, c in pushes if c < 0][:top]
        return out


def predict_event(ds: Dataset, *, target: str, window_days: int, history: set | None = None, pack: str | None = None,
                  learner: str = "logistic", cutoffs: int = 4, previous=None, min_gain: float = 0.0,
                  confidence: float | None = harness.CONFIDENCE, survival: bool = False, evidence: dict | None = None,
                  holdout=None, diagnostics: bool = True, row_cache: dict | None = None, baseline=None,
                  train_entities: set | None = None) -> Task:
    """Will an event of type `target` happen to each entity within `window_days`? `min_gain`: the AUC margin a
    candidate must win by over the baseline and `previous` (see harness.evaluate). `survival` adds the
    time-to-event feature "km_within" (vertiq.survival); the gate decides whether it helps. `baseline`: the rule
    in use, as a function (entity id, its events before the cutoff, cutoff) -> score, higher = likelier; the
    model must beat it instead of the default recency rule. `train_entities`: only these entities' rows are fitted and
    tested (consent), and only their records make the cohort statistics; Task.score still scores any entity."""
    b = _Builder(ds, target, history, pack, use_survival=survival, cache=row_cache, train=train_entities)
    b.window = window_days
    rows, y, keys, groups, base, segs = [], [], [], [], [], []
    for cut in b.cutoffs(window_days, cutoffs):
        cad = b.cadence(cut, window_days)
        for eid, evs in b.cohort.items():
            f = b.row(eid, cut, cad)
            if f is None:
                continue
            rows.append(f)
            y.append(1 if any(e.type == target and cut <= e.at < cut + timedelta(days=window_days) for e in evs) else 0)
            keys.append(eid)
            groups.append(b.groups.get(eid, ""))
            base.append(baseline(eid, [e for e in evs if e.at < cut], cut) if baseline else _baseline_event(f, window_days))
            segs.append(b.segments(eid, f))
    res = harness.evaluate(rows, y, keys, groups, base, plugins.learner(learner, "classify"), kind="classify", previous=previous,
                           min_gain=min_gain, confidence=confidence, evidence=evidence, holdout=holdout, segments=segs,
                           diagnostics=diagnostics)
    return Task("event", b, window_days, learner, res)


def predict_value(ds: Dataset, *, target: str, window_days: int, history: set | None = None, pack: str | None = None,
                  learner: str = "linear", cutoffs: int = 4, previous=None, min_gain: float = 0.0,
                  confidence: float | None = harness.CONFIDENCE, holdout=None, diagnostics: bool = True,
                  row_cache: dict | None = None, train_entities: set | None = None) -> Task:
    """How much will the next `target` event (within `window_days`) be worth? Entities with no such
    event in the window teach nothing here (predict_event answers whether it happens). `train_entities` as in
    predict_event."""
    b = _Builder(ds, target, history, pack, cache=row_cache, train=train_entities)
    rows, y, keys, groups, base, segs = [], [], [], [], [], []
    overall = [e.value for evs in b.cohort.values() for e in evs if e.type == target and e.value > 0]
    mean_all = math.log1p(sum(overall) / len(overall)) if overall else 0.0
    for cut in b.cutoffs(window_days, cutoffs):
        cad = b.cadence(cut, window_days)
        for eid, evs in b.cohort.items():
            nxt = next((e for e in evs if e.type == target and cut <= e.at < cut + timedelta(days=window_days) and e.value > 0), None)
            if nxt is None:
                continue
            f = b.row(eid, cut, cad)
            if f is None:
                continue
            past = [e.value for e in evs if e.type == target and e.at < cut and e.value > 0]
            rows.append(f)
            y.append(math.log1p(nxt.value))
            keys.append(eid)
            groups.append(b.groups.get(eid, ""))
            base.append(math.log1p(sum(past) / len(past)) if past else mean_all)   # the obvious rule: same as before
            segs.append(b.segments(eid, f))
    res = harness.evaluate(rows, y, keys, groups, base, plugins.learner(learner, "regress"), kind="regress", previous=previous, min_gain=min_gain, confidence=confidence,
                           fit_kw={"epochs": 30}, holdout=holdout, segments=segs, diagnostics=diagnostics)
    return Task("value", b, window_days, learner, res)


# ---- interventions -------------------------------------------------------------------------------
MIN_TREATED, MIN_CONTROL, MIN_EVENTS = 100, 40, 20
FOLDS = 5


class _UpliftModel:
    """Estimated effect of an action on one entity's features.
    "two_model" (default): one model on treated actions and one on the control group (a T-learner);
    the effect is the difference of their predictions. Robust with a few hundred actions.
    "boosted": one boosted-tree model with the treatment as a feature (an S-learner); it captures
    effects that depend on combinations of features and needs more data."""

    def __init__(self, method: str):
        self.method, self.treated, self.control, self.single = method, None, None, None

    def fit(self, feats: list[dict], y: list[int], treated: list[bool]) -> "_UpliftModel":
        from .boost import BoostedClassifier
        from .learn import Logistic
        if self.method == "boosted":
            self.single = BoostedClassifier(min_leaf=15).fit([{**f, "treated": float(t)} for f, t in zip(feats, treated)], y)
        else:
            self.treated = Logistic().fit([f for f, t in zip(feats, treated) if t], [v for v, t in zip(y, treated) if t], l2=1e-2)
            self.control = Logistic().fit([f for f, t in zip(feats, treated) if not t], [v for v, t in zip(y, treated) if not t], l2=1e-2)
        return self

    def both(self, f: dict) -> tuple[float, float]:
        if self.single is not None:
            return self.single.predict({**f, "treated": 1.0}), self.single.predict({**f, "treated": 0.0})
        return self.treated.predict(f), self.control.predict(f)


class UpliftTask:
    """The estimated effect of an action on each entity: how much more (or less) likely the target event
    becomes within the window if the action is taken, compared with not taking it."""

    def __init__(self, builder: _Builder, window: int, result: dict):
        self.b, self.window, self.result = builder, window, result
        self.model = result.get("model")

    @property
    def status(self) -> str:
        return self.result["status"]

    def report(self) -> dict:
        return {k: v for k, v in self.result.items() if k != "model"} | {"task": "uplift", "target": self.b.target,
                                                                         "window_days": self.window}

    def score(self, entity_id: str, at: datetime | None = None) -> dict | None:
        """{"uplift", "with_action", "without_action"} for one entity now (or at `at`)."""
        if self.model is None:
            return None
        if at is None and "_now" not in self.__dict__:
            self._now = self.b.ds.reference_now() + timedelta(seconds=1)        # the data's "today", once
        cut = at or self._now
        # the cohort's cadence is the same for every entity at one moment: computed once, not once per entity
        cad = self.__dict__.setdefault("_cadence", {})
        if cut not in cad:
            cad[cut] = self.b.cadence(cut, self.window)
        f = self.b.row(entity_id, cut, cad[cut])
        if f is None:
            return None
        p1, p0 = self.model.both(f)
        return {"entity": entity_id, "uplift": round(p1 - p0, 4), "with_action": round(p1, 4), "without_action": round(p0, 4)}

    def rank(self, entity_ids: list[str], at: datetime | None = None, *, reduce: bool = False) -> list[dict]:
        """Entities ordered by estimated effect: largest increase first, or with `reduce=True` largest
        decrease first (for actions meant to prevent the event, such as maintenance or outreach)."""
        scored = [s for s in (self.score(e, at) for e in entity_ids) if s]
        return sorted(scored, key=lambda s: s["uplift"] if reduce else -s["uplift"])


def predict_uplift(ds: Dataset, *, target: str, window_days: int, history: set | None = None, pack: str | None = None,
                   kind: str | None = None, method: str = "two_model") -> UpliftTask:
    """Learn the effect of an action from `ds.actions`, which records each time the action was taken
    (treated=True) or deliberately withheld (treated=False, the control group). Outcome: whether a
    `target` event followed within `window_days`. `kind` limits to one kind of action; `method` is
    "two_model" or "boosted" (see _UpliftModel).

    The gate for an uplift model differs from a prediction model. Effects are estimated by cross-fitting
    (five folds by entity, each scored by a model that never saw it); actions are ranked by estimated
    effect, and the observed treated-minus-control gap must be larger in the top half than in the bottom
    half. Otherwise the report gives the average effect only."""
    from .learn import two_proportion_p
    b = _Builder(ds, target, history, pack)
    b.window = window_days
    acts = [a for a in ds.actions if kind is None or a.kind == kind]
    feats, y, treated, keys = [], [], [], []
    for a in acts:
        f = b.row(a.entity, a.at, b.cadence(a.at, window_days))
        if f is None:
            continue
        evs = b.by.get(a.entity, [])
        y.append(1 if any(e.type == target and a.at <= e.at < a.at + timedelta(days=window_days) for e in evs) else 0)
        feats.append(f)
        treated.append(a.treated)
        keys.append(a.entity)
    nt, nc = sum(treated), len(treated) - sum(treated)
    xt = sum(v for v, t in zip(y, treated) if t)
    xc = sum(v for v, t in zip(y, treated) if not t)
    counts = {"treated": nt, "control": nc, "events": sum(y), "method": method}
    if nt < MIN_TREATED or nc < MIN_CONTROL or sum(y) < MIN_EVENTS:
        return UpliftTask(b, window_days, {"status": "learning", **counts,
                                           "need": {"treated": MIN_TREATED, "control": MIN_CONTROL, "events": MIN_EVENTS}})
    ate = {"effect": round(xt / nt - xc / nc, 4), "p_value": round(two_proportion_p(xt, nt, xc, nc), 5),
           "treated_rate": round(xt / nt, 4), "control_rate": round(xc / nc, 4)}
    # cross-fitting: every action is scored by a model trained without its entity, so the check uses all
    # actions (and all of the control group) instead of a small held-out slice
    fold = [int(harness.hashlib.md5(k.encode(), usedforsecurity=False).hexdigest(), 16) % FOLDS for k in keys]
    est = {}
    for f in range(FOLDS):
        tr = [i for i in range(len(y)) if fold[i] != f]
        te = [i for i in range(len(y)) if fold[i] == f]
        if not te or sum(treated[i] for i in tr) < 2 or sum(not treated[i] for i in tr) < 2:
            continue
        model = _UpliftModel(method).fit([feats[i] for i in tr], [y[i] for i in tr], [treated[i] for i in tr])
        for i in te:
            p1, p0 = model.both(feats[i])
            est[i] = p1 - p0
    scored = sorted(est, key=lambda i: -est[i])
    half = len(scored) // 2

    def gap(part):
        t = [y[i] for i in part if treated[i]]
        c = [y[i] for i in part if not treated[i]]
        return round(sum(t) / len(t) - sum(c) / len(c), 4) if t and c else None
    top, bottom = gap(scored[:half]), gap(scored[half:])
    metrics = {**counts, "average_effect": ate, "out_of_fold": len(scored), "folds": FOLDS,
               "lift_top_half": top, "lift_bottom_half": bottom}
    from .design import next_step
    metrics["next_step"] = next_step(ate, nt, nc)
    if top is None or bottom is None or top <= bottom:
        return UpliftTask(b, window_days, {"status": "kept", "metrics": metrics,
                                           "reason": "ranking by estimated effect does not separate the observed effect "
                                                     "out of fold; use the average effect"})
    final = _UpliftModel(method).fit(feats, y, treated)
    return UpliftTask(b, window_days, {"status": "trained", "metrics": metrics, "model": final})
