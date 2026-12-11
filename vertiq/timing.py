"""When things happen: busy and quiet hours and days, each customer group's usual time, the gap between visits and
when to send a message, from any records with dates (and times of day, where the data has them).

Times are read as written in the data (export them in the business's local time). A record at exactly midnight is
taken as a date without a time: it counts for days and gaps, never for hours. An entity's records within
`visit_hours` of each other are one visit (a bill and a check-in at the same sitting). Days are averaged over the days
each kind of record covers, so a missing upload reads as missing, never as a quiet day.

Groups, by the windows given (a business's own settings, or the defaults below):
  new           one visit, within `first_timer_days`
  regular       two or more visits, seen within `at_risk_days`
  top           a regular whose spend is in the top `top_share` of repeat entities
  slipping      two or more visits, quiet past `at_risk_days`
  lost          quiet past `lost_days` with two or more visits, or one visit past `first_timer_days`
"""
from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timedelta

from .contract import Dataset

DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
GROUPS = ("new", "regular", "top", "slipping", "lost")
NAMES = {"new": "New", "regular": "Regular", "top": "Top spenders", "slipping": "Slipping", "lost": "Lost"}
STUCK_SHARE, STUCK_MIN = 0.1, 20   # one exact clock time holding this share of timed records is no real time
DEFAULTS = {"visit_hours": 3, "first_timer_days": 45, "at_risk_days": 45, "lost_days": 90, "top_share": 0.2,
            "send_lead_hours": 1, "visits_column": None}
MIN_TIMED = 30                 # timed records needed before hours are described


def _timed(t: datetime) -> bool:
    return bool(t.hour or t.minute or t.second)


def _window(hours: list[int], width: int = 2) -> tuple[int, float] | None:
    """The `width`-hour window holding most of these hours: (start hour, share)."""
    if not hours:
        return None
    c = Counter(hours)
    best = max(range(24), key=lambda h: (sum(c[(h + k) % 24] for k in range(width)), -h))
    return best, sum(c[(best + k) % 24] for k in range(width)) / len(hours)


def _span(h: int, width: int = 2) -> str:
    return f"{h:02d}:00–{(h + width) % 24:02d}:00"


def visits(ds: Dataset, visit_hours: float = 3) -> dict[str, list[tuple[datetime, float]]]:
    """Each entity's visits (start, value): its records within `visit_hours` of the previous one are one visit."""
    by = defaultdict(list)
    for e in ds.events:
        if not e.entity.startswith("anonymous:"):
            by[e.entity].append((e.at, float(e.value or 0)))
    gap = timedelta(hours=visit_hours)
    out = {}
    for ent, evs in by.items():
        evs.sort()
        vs, last = [], None
        for t, v in (x for x in evs if _timed(x[0])):
            if vs and t - last <= gap:
                vs[-1] = (vs[-1][0], vs[-1][1] + v)
            else:
                vs.append((t, v))
            last = t
        for t, v in (x for x in evs if not _timed(x[0])):   # a date without a time joins that day's visit, if any
            same = next((k for k, (s, _v) in enumerate(vs) if s.date() == t.date()), None)
            if same is None:
                vs.append((t, v))
            else:
                vs[same] = (vs[same][0], vs[same][1] + v)
        out[ent] = sorted(vs)
    return out


def groups(ds: Dataset, vis: dict, cfg: dict) -> dict[str, str]:
    """Each entity's group (see the module docstring), as of the latest record."""
    now = max(e.at for e in ds.events)
    prior = {}
    if cfg.get("visits_column"):
        for ent in ds.entities:
            try:
                prior[ent.id] = int(float((ent.attrs or {}).get(cfg["visits_column"]) or 0))
            except ValueError:
                pass
    rows = {}
    for ent, vs in vis.items():
        rows[ent] = (max(len(vs), prior.get(ent, 0)), (now - vs[-1][0]).days, sum(v for _t, v in vs))
    repeat = sorted(s for f, _r, s in rows.values() if f >= 2)
    top = repeat[int(len(repeat) * (1 - cfg["top_share"]))] if repeat and cfg["top_share"] else None
    out = {}
    for ent, (f, rec, spend) in rows.items():
        if f <= 1:
            out[ent] = "new" if rec <= cfg["first_timer_days"] else "lost"
        elif rec > cfg["lost_days"]:
            out[ent] = "lost"
        elif rec > cfg["at_risk_days"]:
            out[ent] = "slipping"
        else:
            out[ent] = "top" if top is not None and spend >= top and spend > 0 else "regular"
    return out


def stuck_clocks(ds: Dataset, named=()) -> set[str]:
    """Clock times ("HH:MM:SS") that stand for "time unknown": the ones named, and any one exact time holding at
    least STUCK_SHARE of timed records (and STUCK_MIN of them). Records imported with a day but no time often land
    on one instant (midnight UTC, read as 05:30 in India); real visits never pile onto one second like that."""
    clocks = Counter(e.at.strftime("%H:%M:%S") for e in ds.events if _timed(e.at))
    n = sum(clocks.values())
    return set(named) | {c for c, k in clocks.items() if k >= STUCK_MIN and k >= STUCK_SHARE * n}


def analyse(ds: Dataset, config: dict | None = None) -> dict:
    """{"status", "hours", "days", "peak", "quiet", "groups", "gaps", "send", ...}; "learning" when too few records
    have a time of day to describe hours (days and gaps are still given). Records at a stuck clock time
    (stuck_clocks; config "untimed_clocks" names more) are read as dates without a time, and "untimed" says how many."""
    cfg = {**DEFAULTS, **(config or {})}
    stuck = stuck_clocks(ds, cfg.get("untimed_clocks") or ())
    moved = sum(1 for e in ds.events if _timed(e.at) and e.at.strftime("%H:%M:%S") in stuck)
    if moved:
        ds = Dataset(ds.entities, [replace(e, at=e.at.replace(hour=0, minute=0, second=0, microsecond=0))
                                   if _timed(e.at) and e.at.strftime("%H:%M:%S") in stuck else e for e in ds.events], ds.actions)
    events = ds.events
    if not events:
        return {"status": "learning", "timed": 0}
    timed = [e for e in events if _timed(e.at)]
    types = sorted({e.type for e in events})
    vis = visits(ds, cfg["visit_hours"])
    anon = [e for e in timed if e.entity.startswith("anonymous:")]
    starts = [t for vs in vis.values() for t, _v in vs if _timed(t)] + [e.at for e in anon]
    out: dict = {"status": "ok" if len(timed) >= MIN_TIMED else "learning", "timed": len(timed), "records": len(events),
                 "types": types, "first": min(e.at for e in events), "last": max(e.at for e in events),
                 "timed_days": ((max(e.at for e in timed) - min(e.at for e in timed)).days + 1) if timed else 0,
                 "untimed": {"clocks": sorted(stuck), "records": moved}}
    # hours: visits, each kind of record, value
    hours: dict[int, dict] = {}
    for h in range(24):
        row = {"visits": sum(1 for t in starts if t.hour == h), "value": 0.0}
        for ty in types:
            row[ty] = 0
        hours[h] = row
    for e in timed:
        hours[e.at.hour][e.type] += 1
        hours[e.at.hour]["value"] += float(e.value or 0)
    out["hours"] = hours
    peak = _window([t.hour for t in starts])
    if peak:
        out["peak"] = {"start": peak[0], "share": peak[1]}
        value_h = {h: r["value"] for h, r in hours.items()}
        if any(value_h.values()):
            vb = max(range(24), key=lambda h: (value_h[h] + value_h[(h + 1) % 24], -h))
            out["peak_value"] = {"start": vb, "share": (value_h[vb] + value_h[(vb + 1) % 24]) / sum(value_h.values())}
    # quiet: the longest stretch with no record at all, and the quietest hour while open
    busy = [h for h in range(24) if sum(hours[h][ty] for ty in types)]
    if busy:
        empty = [h not in busy for h in range(24)]
        best, run, start = (0, None), 0, None
        for k in range(48):
            h = k % 24
            if empty[h]:
                run += 1
                start = h if run == 1 else start
                if run > best[0] and run <= 24:
                    best = (run, start)
            else:
                run = 0
        load = {h: sum(hours[h][ty] for ty in types) for h in range(24)}
        top_load = max(load.values())
        open_hours = [h for h in range(24) if load[h] >= 0.1 * top_load]
        quiet_open = min(open_hours, key=lambda h: (load[h], h)) if open_hours else None
        out["quiet"] = {"empty_start": best[1], "empty_hours": best[0], "open_from": min(open_hours) if open_hours else None,
                        "open_to": max(open_hours) + 1 if open_hours else None,
                        "quietest_open_hour": quiet_open, "quietest_open_load": load.get(quiet_open, 0) if quiet_open is not None else 0}
    # days: each kind of record per day it covers
    days = {}
    for ty in types:
        evs = [e for e in events if e.type == ty]
        if any(_timed(e.at) for e in evs):          # a date-only summary row among timed records is not a day's trade
            evs = [e for e in evs if _timed(e.at)]
        covered = {e.at.date() for e in evs}
        per = Counter(e.at.weekday() for e in evs)
        val = Counter()
        for e in evs:
            val[e.at.weekday()] += float(e.value or 0)
        cov = Counter(d.weekday() for d in covered)
        days[ty] = {"days_covered": len(covered),
                    "per_day": {DAYS[d]: (per[d] / cov[d] if cov[d] else None) for d in range(7)},
                    "value_per_day": {DAYS[d]: (val[d] / cov[d] if cov[d] else None) for d in range(7)},
                    "covered": {DAYS[d]: cov[d] for d in range(7)}}
    out["days"] = days
    # groups: size, usual time, usual days, spend
    grp = groups(ds, vis, cfg)
    names = {**NAMES, **(cfg.get("group_names") or {})}
    gout = {}
    for g in GROUPS:
        ents = [e for e, x in grp.items() if x == g]
        hrs = [t.hour for e in ents for t, _v in vis[e] if _timed(t)]
        wds = Counter(t.weekday() for e in ents for t, _v in vis[e])
        w = _window(hrs)
        gout[g] = {"name": names[g], "entities": len(ents), "timed_visits": len(hrs),
                   "usual": {"start": w[0], "share": w[1]} if w and len(hrs) >= 10 else None,
                   "days": [DAYS[d] for d, _n in wds.most_common(2)] if sum(wds.values()) >= 10 else [],
                   "spend": statistics.mean(sum(v for _t, v in vis[e]) for e in ents) if ents else 0.0}
    out["groups"] = gout
    # gaps between visits
    gaps = [(b[0] - a[0]).total_seconds() / 86400 for vs in vis.values() for a, b in zip(vs, vs[1:])]
    if gaps:
        out["gaps"] = {"pairs": len(gaps), "entities": sum(1 for vs in vis.values() if len(vs) >= 2),
                       "median_days": statistics.median(gaps), "within_7": sum(g <= 7 for g in gaps) / len(gaps),
                       "span_days": out["timed_days"] or (out["last"] - out["first"]).days + 1}
    # send time: an hour (send_lead_hours) before the window guests usually come in
    lead = cfg["send_lead_hours"]
    if peak:
        out["send"] = {"all": (peak[0] - lead) % 24}
        for g, r in gout.items():
            if r["usual"]:
                out["send"][g] = (r["usual"]["start"] - lead) % 24
    return out


def describe(t: dict, *, noun: str = "records", entities: str = "entities", currency: str = "") -> list[str]:
    """The report's lines (Markdown) for analyse()'s result."""
    if not t.get("timed") and not t.get("days"):
        return ["No dated records."]
    lines = []
    ty = t["types"]
    u = t.get("untimed") or {}
    if u.get("records"):
        lines.append(f"{u['records']:,} {noun} all at {', '.join(u['clocks'])} were read as dates without a time of day "
                     "(no real clock piles that many onto one second).")
    if t["status"] == "learning":
        lines.append(f"Only {t['timed']} {noun} have a time of day ({MIN_TIMED} needed), so hours are not described.")
    else:
        p = t.get("peak")
        lines.append(f"{t['timed']:,} of {t['records']:,} {noun} have a time of day.")
        if p:
            lines.append(f"- Busiest: {_span(p['start'])}, with {p['share']:.0%} of visits.")
        pv = t.get("peak_value")
        if pv:
            lines.append(f"- Most value: {_span(pv['start'])}, with {pv['share']:.0%} of the value.")
        q = t.get("quiet") or {}
        if q.get("empty_hours"):
            lines.append(f"- Quiet: no {noun} at all from {q['empty_start']:02d}:00 to {(q['empty_start'] + q['empty_hours']) % 24:02d}:00 "
                         f"in the {t['timed_days']} days with times.")
        if q.get("quietest_open_hour") is not None:
            lines.append(f"- Quietest hour while open ({q['open_from']:02d}:00–{q['open_to'] % 24:02d}:00): "
                         f"{q['quietest_open_hour']:02d}:00, with {q['quietest_open_load']} {noun} in the period.")
        s = t.get("send", {})
        if "all" in s:
            lines.append(f"- To reach {entities} before they usually come in, send around {s['all']:02d}:00.")
        lines += ["", "| Hour | Visits | " + " | ".join(x.capitalize() for x in ty) + (" | Value |" if any(r['value'] for r in t['hours'].values()) else " |"),
                  "|---|---|" + "---|" * len(ty) + ("---|" if any(r['value'] for r in t['hours'].values()) else "")]
        show_value = any(r["value"] for r in t["hours"].values())
        for h, r in t["hours"].items():
            if r["visits"] or any(r[x] for x in ty):
                lines.append(f"| {h:02d}:00 | {r['visits']} | " + " | ".join(str(r[x]) for x in ty)
                             + (f" | {currency}{r['value']:,.0f} |" if show_value else " |"))
    lines += ["", "By day of the week, per day each kind of record covers:", "",
              "| Day | " + " | ".join(f"{x.capitalize()} per day" for x in ty) + " |", "|---|" + "---|" * len(ty)]
    for d in DAYS:
        cells = []
        for x in ty:
            v, n = t["days"][x]["per_day"][d], t["days"][x]["covered"][d]
            cells.append("no data" if v is None else f"{v:.1f} ({n} day{'s' if n != 1 else ''})")
        lines.append(f"| {d} | " + " | ".join(cells) + " |")
    lines += ["", f"{entities.capitalize()} by group, when they usually come:", ""]
    for g in GROUPS:
        r = t["groups"][g]
        if not r["entities"]:
            lines.append(f"- {r['name']}: none.")
            continue
        when = f"usually {_span(r['usual']['start'])} ({r['usual']['share']:.0%} of their timed visits)" if r["usual"] \
            else "too few timed visits to say when"
        days = f"; most often on {' and '.join(r['days'])}" if r["days"] else ""
        send = f"; send around {t['send'][g]:02d}:00" if g in t.get("send", {}) else ""
        lines.append(f"- {r['name']}: {r['entities']:,} {entities}, {when}{days}; average spend {currency}{r['spend']:,.0f}{send}.")
    g = t.get("gaps")
    if g:
        lines += ["", f"Between visits: a median of {g['median_days']:.1f} days, and {g['within_7']:.0%} of returns within 7 days "
                      f"({g['pairs']:,} returns by {g['entities']:,} {entities}). Most records cover {g['span_days']} days, so longer gaps are under-counted."]
    return lines
