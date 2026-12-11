"""End to end on generated exports: an orders table and an order-lines table, no mapping given."""
import csv
import json
import random

import pytest

from vertiq import report
from vertiq.tables import find_join, propose


@pytest.fixture(autouse=True)
def _no_search(monkeypatch):
    """The input search is slow and is tested on its own below; these tests check what the report says."""
    monkeypatch.setattr(report, "TUNE", False)

MENU = {"Margherita": "Pizza", "Farmhouse": "Pizza", "Cola": "Drinks", "Lemonade": "Drinks", "Fries": "Sides", "Salad": "Sides"}


def _write(tmp_path, n=300, seed=4, repeat=True):
    rnd = random.Random(seed)
    orders, lines = [], []
    for i in range(n):
        online = rnd.random() < 0.4
        items = [rnd.choice(["Margherita", "Farmhouse"])] if rnd.random() < 0.5 else []
        if rnd.random() < (0.1 if online else 0.6):
            items.append(rnd.choice(["Cola", "Lemonade"]))
        items.append(rnd.choice(["Fries", "Salad"]))
        no = f"ORD-{5000 + i}"
        total = 0
        for it in items:
            q = rnd.choice([1, 1, 2])
            price = 250 if MENU[it] == "Pizza" else 60
            lines.append({"Order No": no, "Store Group": rnd.choice(["Services", ""]), "Item": it, "Category": MENU[it], "Qty": q,
                          "Unit Price": price, "Amount": price * q})
            total += price * q
        phones = ["-", f"98{rnd.randint(10000000, 99999999)}"] + ([f"97{rnd.randint(100, 140):08d}"] if repeat else [])
        orders.append({"Order No": no, "Phone": rnd.choice(phones),
                       "Date": f"{rnd.randint(1, 28):02d}/{rnd.randint(1, 9):02d}/2026", "Time": f"{rnd.randint(1, 11)}:{rnd.randint(10, 59)} PM",
                       "Channel": "Online" if online else "Store", "Payment": rnd.choice(["Card", "Cash", "Wallet"]), "Subtotal": total,
                       "Total": total})
    orders.append({"Order No": "Total", "Phone": "", "Date": "", "Time": "", "Channel": "", "Payment": "",
                   "Subtotal": sum(o["Total"] for o in orders), "Total": sum(o["Total"] for o in orders)})
    for name, rows in (("orders.csv", orders), ("lines.csv", lines)):
        with open(tmp_path / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return orders, lines


def test_propose_and_join_from_values(tmp_path):
    orders, lines = _write(tmp_path)
    rows = report.read_table(tmp_path / "orders.csv")
    m, notes = propose(rows)
    assert m.entity == "Phone" and m.time == "Date" and m.clock == "Time" and m.value in ("Total", "Subtotal")
    assert "Channel" in m.attrs and "Order No" in m.attrs
    j, _ = find_join(rows, report.read_table(tmp_path / "lines.csv"))
    assert (j["event_key"], j["key"], j["item"], j["item_group"]) == ("Order No", "Order No", "Item", "Category")


def test_report_runs_from_file_names_only(tmp_path):
    _write(tmp_path)
    cfg = {"records": {"file": "orders.csv"}, "items": {"file": "lines.csv"}, "noun": "orders", "currency": "₹", "event": "order"}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    text = report.run(cfg, tmp_path)
    assert "## Patterns" in text and "include Drinks" in text and "where channel is Online" in text
    assert "a summary row" in text and "placeholder entity" in text
    assert "## Predictions" in text


def test_the_join_key_names_the_record_not_the_customer(tmp_path):
    _write(tmp_path, n=80, repeat=False)              # nobody orders twice: phone and order number are both unique
    cfg = {"records": {"file": "orders.csv"}, "items": {"file": "lines.csv"}, "noun": "orders"}
    ds, groups, log = report.build(cfg, tmp_path)
    used = next(x for x in log if x.startswith("Mapping used"))
    assert '"entity": "Phone"' in used and "Order No" in used
    assert any("80 of 80 records got line items" in x for x in log) and groups


def test_a_single_line_item_table_becomes_records(tmp_path):
    rnd = random.Random(9)
    rows = []
    for i in range(120):
        inv, cust, when = f"{700000 + i}", f"{12000 + rnd.randint(0, 40)}", f"{rnd.randint(1, 28):02d}/{rnd.randint(1, 9):02d}/2026 {rnd.randint(9, 20)}:15"
        for _ in range(rnd.randint(1, 4)):
            item = rnd.choice(list(MENU))
            rows.append({"Invoice": inv, "Description": item + f" {rnd.randint(1, 4)}", "Quantity": rnd.choice([1, 2, 3, 6]),
                         "InvoiceDate": when, "Price": rnd.choice(["2.55", "4.95", "1.25", "3.75"]), "Customer ID": cust, "Country": rnd.choice(["UK", "France", "Spain"])})
    with open(tmp_path / "lines.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ds, groups, log = report.build({"records": {"file": "lines.csv"}, "noun": "invoices"}, tmp_path)
    assert any("one row per item: records keyed by 'Invoice'" in x for x in log)
    assert len(ds.events) == 120 and all(e.items for e in ds.events)
    assert '"entity": "Customer ID"' in next(x for x in log if x.startswith("Mapping used"))


def test_repeating_names_are_the_entity_and_full_totals_rows_are_skipped(tmp_path):
    rnd = random.Random(2)
    names = [f"{rnd.choice(['ASHA', 'RAVI', 'MEERA', 'JOHN', 'LI', 'SARA'])} {rnd.choice(['K', 'M', 'P', 'S', 'T'])}{i}" for i in range(40)]
    rows = [{"Date": f"{rnd.randint(1, 28):02d}-{rnd.randint(1, 9):02d}-2026 12:{rnd.randint(10, 59)}:00", "Doc No": f"POS{9000 + i}",
             "Customer": rnd.choice(names), "Gross": f"{rnd.randint(5, 40) * 100}.00", "Net": f"{rnd.randint(4, 30) * 100}.00"} for i in range(200)]
    rows.append({"Date": "", "Doc No": "", "Customer": "Total", "Gross": "123456.00", "Net": "99999.00"})
    with open(tmp_path / "sales.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ds, _g, log = report.build({"records": {"file": "sales.csv"}}, tmp_path)
    assert '"entity": "Customer"' in next(x for x in log if x.startswith("Mapping used"))
    assert any("summary row" in x for x in log) and len(ds.events) == 200
    assert any(x.startswith("Mapping proposal: confirm: value") for x in log)


def _customers(tmp_path, n=300, seed=8):
    rnd = random.Random(seed)
    custs, orders = [], []
    for i in range(n):
        cid, seg = f"{40000 + i}", rnd.choice(["Gold", "Silver", "Basic"])
        k = rnd.randint(1, 6)
        first = rnd.randint(1, 200)
        spend = 0
        for j in range(k):
            day = first + j * rnd.randint(5, 30)
            amount = (900 if seg == "Gold" else 300) + rnd.randint(0, 100)
            spend += amount
            orders.append({"Order": f"OR{len(orders):05d}", "Customer": cid, "Date": f"2026-{1 + day // 30 % 12:02d}-{1 + day % 28:02d}", "Amount": amount})
        custs.append({"Customer Id": cid, "Segment": seg, "Orders": k, "Spend": spend, "First Order": f"2026-01-{1 + first % 28:02d}",
                      "Last Order": f"2026-09-{1 + (first + k) % 28:02d}"})
    for name, rows in (("customers.csv", custs), ("orders.csv", orders)):
        with open(tmp_path / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def test_entity_table_labels_join_events_and_show_in_patterns(tmp_path):
    _customers(tmp_path)
    cfg = {"records": {"file": "orders.csv"}, "entity_table": {"file": "customers.csv"}, "noun": "orders", "entities": "customers"}
    text = report.run(cfg, tmp_path)
    assert "entity table joined on 'Customer Id'" in text
    assert "where segment is Gold average" in text or "where segment is Basic average" in text


def test_a_customer_list_alone_is_read_as_one_row_per_entity(tmp_path):
    _customers(tmp_path)
    ds, _g, log = report.build({"records": {"file": "customers.csv"}}, tmp_path)
    assert any("one row per entity" in x for x in log)
    assert '"time": "Last Order"' in next(x for x in log if x.startswith("Mapping used"))


def test_a_product_code_beside_the_product_name_is_not_an_item_group():
    """Online-store lines carry a stock code for each product name. The code is the item again, not a group,
    so patterns and combos speak in product names."""
    from vertiq.tables import find_lines
    rnd = random.Random(4)
    products = [(f"{20000 + i}", f"PRODUCT NUMBER {i}") for i in range(60)]
    rows = []
    for inv in range(300):
        at = f"2010-03-{1 + inv % 28:02d} 1{inv % 10}:00:00"
        for code, name in rnd.sample(products, 3):
            rows.append({"Invoice": str(489000 + inv), "StockCode": code, "Description": name,
                         "Quantity": str(rnd.randint(1, 12)), "InvoiceDate": at, "Price": f"{rnd.uniform(1, 9):.2f}",
                         "Customer ID": str(rnd.randint(12000, 12400))})
    spec, _ = find_lines(rows)
    assert spec["key"] == "Invoice" and spec["item"] in ("Description", "StockCode")
    assert spec["item_group"] is None


def _with_consent(tmp_path, allow):
    """The customers table with a trainable column: True for customers `allow` picks."""
    _customers(tmp_path)
    rows = list(csv.DictReader(open(tmp_path / "customers.csv")))
    for r in rows:
        r["trainable"] = "True" if allow(r["Customer Id"]) else "False"
    with open(tmp_path / "customers.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_no_model_trains_on_entities_that_may_not_be_used(tmp_path):
    _with_consent(tmp_path, lambda cid: False)
    cfg = {"records": {"file": "orders.csv"}, "entity_table": {"file": "customers.csv", "trainable": "trainable"}, "noun": "orders"}
    text = report.run(cfg, tmp_path)
    assert "No model was trained: none of the" in text and "column 'trainable'" in text
    assert "was promoted" not in text and "## Patterns" in text            # description still runs
    assert "No model was trained" in report.run({"records": {"file": "orders.csv"}, "train": False}, tmp_path)


def test_models_use_only_trainable_entities(tmp_path, monkeypatch):
    _with_consent(tmp_path, lambda cid: int(cid[-1]) % 2 == 0 if cid[-1].isdigit() else False)
    seen = []
    real = report.predict_event

    def spy(ds, **kw):
        seen.append({e.entity for e in ds.events})
        return real(ds, **kw)
    monkeypatch.setattr(report, "predict_event", spy)
    cfg = {"records": {"file": "orders.csv"}, "entity_table": {"file": "customers.csv", "trainable": "trainable"}, "noun": "orders"}
    text = report.run(cfg, tmp_path)
    assert "Models use only the" in text
    assert seen and all(int(x[-1]) % 2 == 0 for x in seen[0])


def test_promoted_models_score_every_entity(tmp_path, monkeypatch):
    """Scores come only from promoted models; a kept model gives none."""
    _customers(tmp_path)

    class FakeTask:
        def __init__(self, kind, status):
            self.kind, self.status, self.window = kind, status, 30
            self.b = type("B", (), {"target": "order", "by": {"C1": [], "C2": [], "anonymous:7": []}})()

        def report(self):
            return {"status": "learning", "rows": 0, "need_rows": 200, "task": self.kind, "target": "order", "window_days": 30}

        def score(self, eid):
            return {"entity": eid, "value": 100.0 if eid == "C1" else 50.0, "raises": ["recent orders"], "lowers": []}

    monkeypatch.setattr(report, "predict_event", lambda ds, **kw: FakeTask("event", "kept"))
    monkeypatch.setattr(report, "predict_value", lambda ds, **kw: FakeTask("value", "trained"))
    text = report.run({"records": {"file": "orders.csv"}, "noun": "orders", "currency": "₹", "scores": "scores.csv"}, tmp_path)
    rows = list(csv.DictReader(open(tmp_path / "scores.csv")))
    assert [r["entity"] for r in rows] == ["C1", "C2"] and all(r["model"] == "value of the next order" for r in rows)
    assert "- C1: ₹100 (raised by recent orders)" in text


def test_items_written_in_one_cell_become_line_items(tmp_path):
    """A POS "products" column ("Shirtx999,Tshirtx699") is read as line items when there is no items table."""
    from vertiq.tables import find_item_text, item_tokens
    assert item_tokens("Shirtx999,Tshirtx199ND; XYXX-TRUNK-L") == [("Shirt", 999.0), ("Tshirt", 199.0), ("XYXX-TRUNK-L", None)]
    rnd = random.Random(8)
    goods = ["Shirtx999", "Jeansx1499", "Tshirtx399", "Trouserx799", "Lowerx599"]
    rows = [{"Bill": f"B{i:05d}", "Guest": f"G{rnd.randint(1, 120):04d}", "Date": f"2026-0{1 + i % 9}-{1 + i % 28:02d}",
             "Amount": str(rnd.randint(300, 3000)), "Products": ",".join(rnd.sample(goods, rnd.randint(1, 3))),
             "Remarks": f"note {i}"} for i in range(400)]
    col, why = find_item_text(rows)
    assert col == "Products" and "lists" in why[0]
    with open(tmp_path / "bills.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    text = report.run({"records": {"file": "bills.csv"}, "noun": "bills"}, tmp_path)
    assert "items written in one cell: column 'Products'" in text and "## Items bought together" in text


def test_search_inputs_read_as_words():
    from vertiq.menu import words
    assert words("share:bill[@item=Jeans]@180d") == "share of bills including Jeans over 180 days"
    assert words("since:bill[payment_mode=Cash]") == "time since the last bill with payment mode Cash"


def _write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _machines(tmp_path):
    """100 machines numbered 1 to 100 (small whole numbers), an error log and a failure log, and a machine list."""
    rnd = random.Random(9)
    errors, failures = [], []
    for m in range(1, 101):
        for _ in range(rnd.randint(10, 40)):
            errors.append({"datetime": f"2015-{rnd.randint(1, 12):02d}-{rnd.randint(1, 28):02d} 0{rnd.randint(0, 9)}:00:00",
                           "machineID": str(m), "errorID": rnd.choice(["error1", "error2", "error3"])})
        for _ in range(rnd.randint(2, 9)):
            failures.append({"datetime": f"2015-{rnd.randint(1, 12):02d}-{rnd.randint(1, 28):02d} 06:00:00",
                             "machineID": str(m), "failure": rnd.choice(["comp1", "comp2", "comp3"])})
    _write_csv(tmp_path / "errors.csv", errors)
    _write_csv(tmp_path / "failures.csv", failures)
    _write_csv(tmp_path / "machines.csv", [{"machineID": str(m), "model": f"model{m % 4 + 1}", "age": str(m % 20)} for m in range(1, 101)])


def test_several_event_files_merge_on_a_small_number_id(tmp_path):
    _machines(tmp_path)
    cfg = {"records": [{"file": "errors.csv", "event": "error"}, {"file": "failures.csv", "event": "failure"}],
           "entity_table": {"file": "machines.csv"}, "target": "failure", "noun": "events", "entities": "machines"}
    collect = {}
    text = report.run(cfg, tmp_path, collect)
    assert "entity 'machineID'" in text and "Merged:" in text and collect["entities"] == 100
    assert any(p["target"] == "failure" for p in collect["predictions"])
    # a failure code exists only on failures: no "failure is comp1 ... have type error" patterns
    assert not any("have type" in f and "failure is" in f for f in collect["patterns"]["found"])


def test_identifiers_are_found_by_name_and_never_taken_as_amounts():
    from vertiq.tables import id_named, id_worded, propose
    assert id_named("machineID") and id_named("customer_id") and id_named("Customer ID") and not id_named("paid")
    assert id_worded("license_") and id_worded("Invoice No") and not id_worded("number_of_persons_injured")
    rnd = random.Random(2)
    rows = [{"date": f"2024-{rnd.randint(1, 12):02d}-{rnd.randint(1, 28):02d}", "store_id": str(rnd.randint(1, 40)),
             "license_": str(rnd.randint(1, 2_500_000)), "amount": f"{rnd.uniform(5, 500):.2f}"} for _ in range(800)]
    m, _ = propose(rows)
    assert m.entity == "store_id" and m.value == "amount"


def test_an_outcome_named_by_value_sets_the_event_type(tmp_path):
    rnd = random.Random(4)
    rows = [{"inspection_id": str(100000 + i), "establishment": f"Shop {rnd.randint(1, 150)}",
             "inspection_date": f"202{rnd.randint(1, 4)}-{rnd.randint(1, 12):02d}-{rnd.randint(1, 28):02d}",
             "results": rnd.choice(["Pass", "Pass", "Fail", "Pass w/ Conditions"])} for i in range(1500)]
    _write_csv(tmp_path / "inspections.csv", rows)
    collect = {}
    text = report.run({"records": {"file": "inspections.csv"}, "target": "Fail", "noun": "inspections"}, tmp_path, collect)
    assert "'Fail' is a value of 'results'" in text
    assert all(p["target"] == "Fail" for p in collect["predictions"])
    assert not any("results is" in f for f in collect["patterns"]["found"])   # the type column is not also an attribute


def test_bills_and_check_ins_get_a_when_section_with_the_business_windows(tmp_path):
    """Two files about the same guests (bills with an amount, QR check-ins without), a guest list with a visits count and
    yes/no written t/f: the report says when guests come, by group, and the visits count is never a pattern."""
    import random
    from datetime import datetime, timedelta
    rnd = random.Random(2)
    bills, checkins = [], []
    for g in range(80):
        day = datetime(2026, 10, 1) + timedelta(days=rnd.randint(0, 5))
        while day < datetime(2026, 11, 3):
            t = day.replace(hour=rnd.choice([18, 19]), minute=rnd.randint(1, 59))
            bills.append({"guest": f"G{g}", "at": t.strftime("%Y-%m-%dT%H:%M:%S"), "amount": str(200 + rnd.randint(0, 400)),
                          "pay": rnd.choice(["Cash", "UPI"])})
            checkins.append({"guest": f"G{g}", "at": (t - timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%S")})
            day += timedelta(days=rnd.randint(2, 9))
    _write_csv(tmp_path / "bills.csv", bills)
    _write_csv(tmp_path / "checkins.csv", checkins)
    _write_csv(tmp_path / "guests.csv", [{"guest": f"G{g}", "ok": "t" if g % 10 else "f", "visits": str(g % 3)} for g in range(80)])
    cfg = {"records": [{"file": "bills.csv", "event": "bill"}, {"file": "checkins.csv", "event": "check-in"}],
           "entity_table": {"file": "guests.csv", "trainable": "ok"}, "target": "bill", "noun": "visits", "currency": "₹",
           "entities": "guests", "train": False,
           "timing": {"first_timer_days": 30, "at_risk_days": 30, "lost_days": 60, "group_names": {"top": "VIP"},
                      "visits_column": "visits"}}
    collect = {}
    text = report.run(cfg, tmp_path, collect)
    assert "## When" in text and "Busiest: 18:00–20:00" in text and "- VIP:" in text
    assert collect["timing"]["peak"]["start"] == 18                 # a check-in and its bill are one visit
    assert not any("visits" in f.split(" where ")[-1] for f in collect["patterns"]["found"])
    assert report.trainable({"entity_table": {"trainable": "ok"}}, report.build(cfg, tmp_path)[0])[0] == {f"G{g}" for g in range(80) if g % 10}
