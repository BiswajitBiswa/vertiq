"""Timing is read from the records as they are: planted busy hours, groups and gaps come back, a date without a time
never counts as midnight, and a day with no upload is missing, not quiet."""
import random
from datetime import datetime, timedelta

from vertiq import timing
from vertiq.contract import Dataset, Entity, Event

END = datetime(2026, 11, 4, 20, 0)


def _cafe(seed=4):
    """28 days. Evening regulars come every ~3 days at 18:00–20:00 and spend more; first-timers come once in the
    afternoon; one guest checks in by QR 20 minutes before each bill (the same visit). Old one-visit guests appear
    only as date-only history rows. No bills are uploaded on Tuesdays; check-ins still are."""
    rnd = random.Random(seed)
    ev = []
    start = END - timedelta(days=27)
    for g in range(20):                                       # regulars
        day = start + timedelta(days=rnd.randint(0, 2))
        while day < END - timedelta(days=1):
            t = day.replace(hour=rnd.choice([18, 18, 19, 19, 17]), minute=rnd.randint(1, 59))
            if t.weekday() != 1:
                ev.append(Event(f"R{g}", t, "bill", 900 + rnd.random() * 100))
            ev.append(Event(f"R{g}", t - timedelta(minutes=20), "check-in", 0.0))
            day += timedelta(days=3)
    for g in range(60):                                       # first-timers, recent
        t = (END - timedelta(days=rnd.randint(1, 20))).replace(hour=rnd.choice([14, 15]), minute=rnd.randint(1, 59))
        if t.weekday() != 1:
            ev.append(Event(f"N{g}", t, "bill", 250.0))
    for g in range(30):                                       # old guests, date-only history rows
        ev.append(Event(f"L{g}", datetime(2025, 5, 1 + g % 28), "bill", 300.0))
    for g in range(5):                                        # a regular's history row on the day of a timed visit
        same_day = next(e for e in ev if e.entity == f"R{g}").at
        ev.append(Event(f"R{g}", same_day.replace(hour=0, minute=0), "bill", 0.0))
    ents = [Entity(e) for e in sorted({x.entity for x in ev})]
    return Dataset(ents, ev)


def test_planted_hours_groups_and_gaps_come_back():
    ds = _cafe()
    t = timing.analyse(ds, {"first_timer_days": 30, "at_risk_days": 30, "lost_days": 60, "group_names": {"top": "VIP"}})
    assert t["status"] == "ok"
    assert t["peak"]["start"] in (17, 18)                       # regulars' check-in and bill are one visit
    assert t["peak_value"]["start"] in (17, 18, 19)
    g = t["groups"]
    first_timers = len({e.entity for e in ds.events if e.entity.startswith("N")})      # none on bill-less Tuesdays
    assert g["new"]["entities"] == first_timers and g["new"]["usual"]["start"] == 14
    assert g["lost"]["entities"] == 30 and g["lost"]["usual"] is None   # date-only rows give no hour
    assert g["top"]["name"] == "VIP" and g["top"]["entities"] + g["regular"]["entities"] == 20
    assert 2.5 <= t["gaps"]["median_days"] <= 3.5
    assert t["send"]["all"] == (t["peak"]["start"] - 1) % 24


def test_a_date_without_a_time_is_never_midnight_and_a_missing_upload_is_not_a_quiet_day():
    t = timing.analyse(_cafe())
    assert t["hours"][0]["bill"] == 0
    assert t["days"]["bill"]["per_day"]["Tuesday"] is None           # no bills uploaded on Tuesdays: no data
    assert t["days"]["check-in"]["per_day"]["Tuesday"] > 0
    text = "\n".join(timing.describe(t, noun="visits", entities="guests", currency="₹"))
    assert "| Tuesday | no data |" in text and "send around" in text


def test_too_few_times_of_day_say_so():
    ds = Dataset([Entity("A")], [Event("A", datetime(2026, 10, d), "bill", 100.0) for d in range(1, 20)])
    t = timing.analyse(ds)
    assert t["status"] == "learning" and "peak" not in t
    assert "have a time of day" in timing.describe(t)[0]


def test_a_clock_time_that_holds_a_pile_of_records_is_read_as_no_time():
    """Date-only records moved to 05:30:00 by a time-zone conversion are dates without a time, not a 5 am rush."""
    ds = _cafe()
    stuck = [Event(f"S{i}", (END - timedelta(days=i % 25)).replace(hour=5, minute=30, second=0), "bill", 200.0)
             for i in range(60)]
    t = timing.analyse(Dataset(ds.entities, ds.events + stuck))
    assert t["untimed"] == {"clocks": ["05:30:00"], "records": 60}
    assert t["hours"][5]["bill"] == 0 and t["peak"]["start"] in (17, 18)
    assert "were read as dates without a time of day" in "\n".join(timing.describe(t))
    named = timing.analyse(ds, {"untimed_clocks": ["18:00:00"]})        # a caller can name one too
    assert named["untimed"]["clocks"] == ["18:00:00"]
