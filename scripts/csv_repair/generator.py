"""Procedural generator of CSV import-repair items (the train, dev and test splits).

Whole schema families are partitioned between splits before anything else, and so are four pairs of error classes:
an item of the train or dev split never holds a held-out pair, while multi-fault test items hold one at least half
the time. Every fault has exactly one fix that schema.json, notes.md and the other rows determine; ``verify_item``
proves it by applying the ideal fix through the sandbox and grading it. The independent held-out set comes from
``fresh_generator.py``, written separately against the item contract alone.

    python -m scripts.csv_repair.generator --split train --count 2000 --seed 1 --out data/train_items.jsonl
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from scripts.csv_repair.sandbox import Sandbox, grade

# --------------------------------------------------------------------------------------------------------------
# Schema families. A family is one to three tables; the last table is the "fact" table the faults mostly hit.
# --------------------------------------------------------------------------------------------------------------

FIRST = [
    "Ana",
    "Ben",
    "Chloe",
    "Dmitri",
    "Elif",
    "Farah",
    "Goran",
    "Hana",
    "Ivo",
    "Jun",
    "Kofi",
    "Lena",
    "Mateo",
    "Nia",
    "Omar",
    "Priya",
    "Quinn",
    "Rosa",
    "Sven",
    "Tariq",
    "Uma",
    "Vera",
    "Wei",
    "Yusuf",
    "Zoe",
]
LAST = [
    "Abara",
    "Berg",
    "Costa",
    "Dahl",
    "Ekwueme",
    "Fischer",
    "Garcia",
    "Haddad",
    "Ito",
    "Jensen",
    "Kowalski",
    "Lund",
    "Moreau",
    "Novak",
    "Okafor",
    "Petrov",
    "Quist",
    "Rossi",
    "Silva",
    "Tanaka",
    "Ueda",
    "Varga",
]
CITIES = ["Lisbon", "Oslo", "Austin", "Lagos", "Pune", "Leeds", "Ghent", "Porto", "Kyoto", "Tartu", "Quito", "Perth"]


@dataclass(frozen=True)
class Col:
    name: str
    kind: str  # id | fk | date | decimal | int | enum | text
    gen: str = ""  # value generator for text/int/decimal/date columns
    values: tuple[str, ...] = ()
    ref: str = ""  # parent table for fk
    nullable: bool = False
    null_rate: float = 0.0


@dataclass(frozen=True)
class Table:
    name: str
    pk: str
    prefix: str
    digits: int
    cols: tuple[Col, ...]
    rows: tuple[int, int]
    product: tuple[str, tuple[str, ...]] | None = None  # target, factors
    order: tuple[str, str] | None = None  # first, then


@dataclass(frozen=True)
class Family:
    name: str
    tables: tuple[Table, ...]
    job: str  # what the import feeds, for the ticket
    facts: tuple[str, ...]  # harmless notes.md lines


def _fam(name: str, job: str, facts: tuple[str, ...], *tables: Table) -> Family:
    return Family(name, tables, job, facts)


FAMILIES: dict[str, Family] = {
    f.name: f
    for f in [
        _fam(
            "retail_orders",
            "the nightly order sync into the warehouse DB",
            (
                "Orders are exported by the storefront team every night at 02:00 UTC.",
                "Customer emails are not used by this import.",
            ),
            Table(
                "customers",
                "customer_id",
                "C",
                4,
                (
                    Col("name", "text", "person"),
                    Col("city", "text", "city"),
                    Col("tier", "enum", values=("bronze", "silver", "gold")),
                    Col("joined", "date", "past"),
                ),
                (8, 14),
            ),
            Table(
                "orders",
                "order_id",
                "O",
                5,
                (
                    Col("customer_id", "fk", ref="customers"),
                    Col("placed", "date", "recent"),
                    Col("qty", "int", "qty"),
                    Col("unit_price", "decimal", "price"),
                    Col("total", "decimal", "derived"),
                    Col("status", "enum", values=("open", "shipped", "returned", "cancelled")),
                    Col("returned_on", "date", "recent", nullable=True, null_rate=0.8),
                ),
                (14, 26),
                product=("total", ("qty", "unit_price")),
            ),
        ),
        _fam(
            "hr_employees",
            "the HRIS import for the quarterly headcount report",
            ("Department codes are stable; employee ids are never reused.",),
            Table(
                "departments",
                "dept_id",
                "D",
                3,
                (Col("dept_name", "text", "dept"), Col("site", "text", "city")),
                (5, 9),
            ),
            Table(
                "employees",
                "emp_id",
                "E",
                5,
                (
                    Col("dept_id", "fk", ref="departments"),
                    Col("full_name", "text", "person"),
                    Col("hired", "date", "past"),
                    Col("left_on", "date", "recent", nullable=True, null_rate=0.7),
                    Col("salary", "decimal", "salary"),
                    Col("grade", "enum", values=("junior", "mid", "senior", "lead")),
                ),
                (14, 28),
                order=("hired", "left_on"),
            ),
        ),
        _fam(
            "inventory_stock",
            "the stock-level import that drives reordering",
            ("Counts are taken at close of business.", "SKU descriptions may contain commas; they are quoted."),
            Table(
                "warehouses",
                "wh_id",
                "W",
                2,
                (Col("city", "text", "city"), Col("kind", "enum", values=("main", "overflow", "cold"))),
                (4, 8),
            ),
            Table(
                "stock",
                "line_id",
                "S",
                6,
                (
                    Col("wh_id", "fk", ref="warehouses"),
                    Col("sku", "text", "sku"),
                    Col("on_hand", "int", "count"),
                    Col("unit_cost", "decimal", "price"),
                    Col("value", "decimal", "derived"),
                    Col("counted", "date", "recent"),
                ),
                (14, 28),
                product=("value", ("on_hand", "unit_cost")),
            ),
        ),
        _fam(
            "library_loans",
            "the circulation import for the branch dashboard",
            ("Loans are exported per branch and merged before import.",),
            Table(
                "members",
                "member_id",
                "M",
                5,
                (
                    Col("name", "text", "person"),
                    Col("branch", "text", "city"),
                    Col("plan", "enum", values=("child", "adult", "senior")),
                ),
                (8, 14),
            ),
            Table(
                "loans",
                "loan_id",
                "L",
                6,
                (
                    Col("member_id", "fk", ref="members"),
                    Col("title", "text", "book"),
                    Col("borrowed", "date", "recent"),
                    Col("due", "date", "recent"),
                    Col("fine", "decimal", "small", nullable=True, null_rate=0.7),
                    Col("state", "enum", values=("out", "returned", "lost")),
                ),
                (14, 26),
                order=("borrowed", "due"),
            ),
        ),
        _fam(
            "fleet_maintenance",
            "the maintenance-log import for fleet planning",
            ("Odometer readings are in kilometres.",),
            Table(
                "vehicles",
                "vehicle_id",
                "V",
                4,
                (
                    Col("plate", "text", "plate"),
                    Col("depot", "text", "city"),
                    Col("fuel", "enum", values=("diesel", "petrol", "electric", "hybrid")),
                ),
                (6, 12),
            ),
            Table(
                "services",
                "service_id",
                "SV",
                5,
                (
                    Col("vehicle_id", "fk", ref="vehicles"),
                    Col("opened", "date", "recent"),
                    Col("closed", "date", "recent"),
                    Col("hours", "int", "hours"),
                    Col("rate", "decimal", "rate"),
                    Col("labour", "decimal", "derived"),
                    Col("kind", "enum", values=("inspection", "repair", "tyres")),
                ),
                (12, 24),
                product=("labour", ("hours", "rate")),
                order=("opened", "closed"),
            ),
        ),
        _fam(
            "utility_billing",
            "the monthly billing import",
            ("Meter reads are estimated when the reader had no access.",),
            Table(
                "accounts",
                "account_id",
                "A",
                6,
                (
                    Col("holder", "text", "person"),
                    Col("city", "text", "city"),
                    Col("tariff", "enum", values=("standard", "economy", "green")),
                ),
                (8, 14),
            ),
            Table(
                "bills",
                "bill_id",
                "B",
                6,
                (
                    Col("account_id", "fk", ref="accounts"),
                    Col("period_start", "date", "recent"),
                    Col("period_end", "date", "recent"),
                    Col("units", "int", "units"),
                    Col("unit_rate", "decimal", "small"),
                    Col("amount", "decimal", "derived"),
                    Col("paid_on", "date", "recent", nullable=True, null_rate=0.5),
                ),
                (14, 26),
                product=("amount", ("units", "unit_rate")),
                order=("period_start", "period_end"),
            ),
        ),
        _fam(
            "event_tickets",
            "the ticketing import for the box-office report",
            ("Comp tickets are exported with a price of 0.00.",),
            Table(
                "events",
                "event_id",
                "EV",
                4,
                (
                    Col("venue", "text", "city"),
                    Col("starts", "date", "future"),
                    Col("category", "enum", values=("concert", "theatre", "sport")),
                ),
                (5, 10),
            ),
            Table(
                "tickets",
                "ticket_id",
                "T",
                6,
                (
                    Col("event_id", "fk", ref="events"),
                    Col("buyer", "text", "person"),
                    Col("seats", "int", "qty"),
                    Col("price", "decimal", "price"),
                    Col("total", "decimal", "derived"),
                    Col("channel", "enum", values=("web", "phone", "counter")),
                ),
                (14, 28),
                product=("total", ("seats", "price")),
            ),
        ),
        _fam(
            "lab_samples",
            "the LIMS sample import",
            ("Samples are logged when they reach the lab, not when they are drawn.",),
            Table(
                "samples",
                "sample_id",
                "SM",
                6,
                (
                    Col("site", "text", "city"),
                    Col("collected", "date", "recent"),
                    Col("received", "date", "recent"),
                    Col("volume_ml", "int", "count"),
                    Col("matrix", "enum", values=("blood", "plasma", "urine", "saliva")),
                    Col("assay_cost", "decimal", "price", nullable=True, null_rate=0.4),
                ),
                (14, 28),
                order=("collected", "received"),
            ),
        ),
        _fam(
            "restaurant_orders",
            "the POS export into the accounting ledger",
            ("Tips are not part of this export.",),
            Table(
                "tables",
                "table_id",
                "TB",
                2,
                (Col("area", "enum", values=("indoor", "terrace", "bar")), Col("seats", "int", "small_int")),
                (5, 10),
            ),
            Table(
                "checks",
                "check_id",
                "K",
                6,
                (
                    Col("table_id", "fk", ref="tables"),
                    Col("opened", "date", "recent"),
                    Col("covers", "int", "qty"),
                    Col("per_cover", "decimal", "price"),
                    Col("total", "decimal", "derived"),
                    Col("payment", "enum", values=("card", "cash", "voucher")),
                ),
                (14, 28),
                product=("total", ("covers", "per_cover")),
            ),
        ),
        _fam(
            "gym_memberships",
            "the membership import for the CRM",
            ("Frozen memberships keep their original end date.",),
            Table(
                "clubs",
                "club_id",
                "CL",
                3,
                (Col("city", "text", "city"), Col("tier", "enum", values=("basic", "plus"))),
                (4, 8),
            ),
            Table(
                "members",
                "member_id",
                "GM",
                5,
                (
                    Col("club_id", "fk", ref="clubs"),
                    Col("name", "text", "person"),
                    Col("starts", "date", "past"),
                    Col("ends", "date", "future"),
                    Col("monthly_fee", "decimal", "fee"),
                    Col("plan", "enum", values=("monthly", "annual", "student")),
                    Col("frozen_on", "date", "recent", nullable=True, null_rate=0.8),
                ),
                (14, 26),
                order=("starts", "ends"),
            ),
        ),
        # dev families
        _fam(
            "hotel_bookings",
            "the PMS booking import",
            ("Bookings from the channel manager arrive in batches every hour.",),
            Table(
                "guests", "guest_id", "G", 5, (Col("name", "text", "person"), Col("country", "text", "city")), (8, 14)
            ),
            Table(
                "bookings",
                "booking_id",
                "BK",
                6,
                (
                    Col("guest_id", "fk", ref="guests"),
                    Col("check_in", "date", "future"),
                    Col("check_out", "date", "future"),
                    Col("nights", "int", "small_int"),
                    Col("rate", "decimal", "rate"),
                    Col("charge", "decimal", "derived"),
                    Col("room", "enum", values=("single", "double", "suite")),
                ),
                (14, 26),
                product=("charge", ("nights", "rate")),
                order=("check_in", "check_out"),
            ),
        ),
        _fam(
            "payroll_runs",
            "the payroll import into the general ledger",
            ("Overtime is paid at the base hourly rate in this export.",),
            Table(
                "staff",
                "staff_id",
                "ST",
                4,
                (Col("name", "text", "person"), Col("band", "enum", values=("a", "b", "c"))),
                (6, 12),
            ),
            Table(
                "payslips",
                "slip_id",
                "P",
                6,
                (
                    Col("staff_id", "fk", ref="staff"),
                    Col("paid", "date", "recent"),
                    Col("hours", "int", "hours"),
                    Col("hourly", "decimal", "rate"),
                    Col("gross", "decimal", "derived"),
                    Col("method", "enum", values=("bank", "cheque")),
                ),
                (14, 28),
                product=("gross", ("hours", "hourly")),
            ),
        ),
        # test families
        _fam(
            "clinical_visits",
            "the EHR visit import for the clinic's billing",
            ("Walk-in visits have no referral.",),
            Table(
                "patients",
                "patient_id",
                "PT",
                6,
                (
                    Col("name", "text", "person"),
                    Col("born", "date", "birth"),
                    Col("plan", "enum", values=("public", "private", "none")),
                ),
                (8, 14),
            ),
            Table(
                "visits",
                "visit_id",
                "VS",
                6,
                (
                    Col("patient_id", "fk", ref="patients"),
                    Col("admitted", "date", "recent"),
                    Col("discharged", "date", "recent"),
                    Col("units", "int", "small_int"),
                    Col("unit_fee", "decimal", "price"),
                    Col("fee", "decimal", "derived"),
                    Col("ward", "enum", values=("general", "cardio", "ortho", "paeds")),
                    Col("referral_code", "text", "code", nullable=True, null_rate=0.5),
                ),
                (14, 26),
                product=("fee", ("units", "unit_fee")),
                order=("admitted", "discharged"),
            ),
        ),
        _fam(
            "flight_segments",
            "the reservation import into revenue accounting",
            ("Codeshare segments are listed under the operating carrier.",),
            Table(
                "airports",
                "airport_id",
                "AP",
                3,
                (Col("city", "text", "city"), Col("zone", "enum", values=("domestic", "schengen", "intl"))),
                (5, 10),
            ),
            Table(
                "passengers",
                "pax_id",
                "PX",
                5,
                (Col("name", "text", "person"), Col("loyalty", "enum", values=("none", "silver", "gold"))),
                (6, 12),
            ),
            Table(
                "segments",
                "segment_id",
                "SG",
                6,
                (
                    Col("pax_id", "fk", ref="passengers"),
                    Col("origin", "fk", ref="airports"),
                    Col("departs", "date", "future"),
                    Col("arrives", "date", "future"),
                    Col("bags", "int", "small_int"),
                    Col("bag_fee", "decimal", "small"),
                    Col("bag_total", "decimal", "derived"),
                    Col("cabin", "enum", values=("economy", "premium", "business")),
                ),
                (14, 26),
                product=("bag_total", ("bags", "bag_fee")),
                order=("departs", "arrives"),
            ),
        ),
        _fam(
            "course_enrollments",
            "the SIS enrollment import",
            ("Audit enrollments carry no credits.",),
            Table(
                "courses",
                "course_id",
                "CR",
                4,
                (Col("title", "text", "course"), Col("level", "enum", values=("intro", "core", "advanced"))),
                (5, 10),
            ),
            Table(
                "enrollments",
                "enroll_id",
                "EN",
                6,
                (
                    Col("course_id", "fk", ref="courses"),
                    Col("student", "text", "person"),
                    Col("enrolled", "date", "recent"),
                    Col("credits", "int", "small_int"),
                    Col("per_credit", "decimal", "price"),
                    Col("tuition", "decimal", "derived"),
                    Col("mode", "enum", values=("onsite", "online", "hybrid")),
                    Col("withdrawn_on", "date", "recent", nullable=True, null_rate=0.8),
                ),
                (14, 28),
                product=("tuition", ("credits", "per_credit")),
            ),
        ),
        _fam(
            "property_leases",
            "the lease import for the portfolio rent roll",
            ("Rent is quoted per month before service charges.",),
            Table(
                "units",
                "unit_id",
                "U",
                4,
                (Col("building", "text", "city"), Col("use", "enum", values=("office", "retail", "storage"))),
                (6, 12),
            ),
            Table(
                "leases",
                "lease_id",
                "LS",
                5,
                (
                    Col("unit_id", "fk", ref="units"),
                    Col("tenant", "text", "person"),
                    Col("starts", "date", "past"),
                    Col("ends", "date", "future"),
                    Col("months", "int", "small_int"),
                    Col("rent", "decimal", "fee"),
                    Col("contract_value", "decimal", "derived"),
                    Col("deposit", "decimal", "salary", nullable=True, null_rate=0.4),
                ),
                (12, 24),
                product=("contract_value", ("months", "rent")),
                order=("starts", "ends"),
            ),
        ),
    ]
}

SPLIT_FAMILIES = {
    "train": (
        "retail_orders",
        "hr_employees",
        "inventory_stock",
        "library_loans",
        "fleet_maintenance",
        "utility_billing",
        "event_tickets",
        "lab_samples",
        "restaurant_orders",
        "gym_memberships",
    ),
    "dev": ("hotel_bookings", "payroll_runs"),
    "test": ("clinical_visits", "flight_segments", "course_enrollments", "property_leases"),
}

FIXABLE = (
    "date_format",
    "currency_format",
    "decimal_comma",
    "enum_case",
    "whitespace_id",
    "fk_padding",
    "exact_duplicate",
    "derived_total",
    "swapped_dates",
    "null_token",
)
UNFIXABLE = ("missing_required", "conflicting_duplicate", "orphan_fk")
HELDOUT_PAIRS = frozenset(
    {
        frozenset({"date_format", "fk_padding"}),
        frozenset({"currency_format", "exact_duplicate"}),
        frozenset({"enum_case", "swapped_dates"}),
        frozenset({"decimal_comma", "derived_total"}),
    }
)
KIND_WEIGHTS = {"repair": 0.70, "noop": 0.15, "impossible": 0.15}

# --------------------------------------------------------------------------------------------------------------
# Clean tables
# --------------------------------------------------------------------------------------------------------------

_WORDS = {
    "dept": ["Finance", "Logistics", "Legal", "Support", "Research", "Facilities", "Marketing", "Security"],
    "sku": [
        "bolt M6, zinc",
        "hinge 40mm",
        "cable tie 200mm",
        "washer M8",
        "bracket, steel",
        "anchor 6mm",
        "glue, 50ml",
        "tape, 25m",
        "fuse 10A",
        "relay 12V",
    ],
    "book": [
        "The Long Shore",
        "Small Gods of Tin",
        "A Map of Rain",
        "Field Notes",
        "The Quiet Engine",
        "Paper Harbours",
        "North of Ash",
        "Salt and Glass",
    ],
    "course": ["Statistics I", "Organic Chemistry", "Data Structures", "Microeconomics", "Ethics", "Optics"],
}


def _value(rng: random.Random, col: Col) -> str:
    g = col.gen
    if g == "person":
        return f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    if g == "city":
        return rng.choice(CITIES)
    if g in _WORDS:
        return rng.choice(_WORDS[g])
    if g == "plate":
        return f"{rng.choice('ABCDEFGHJK')}{rng.choice('LMNPRSTVWX')}{rng.randint(10, 99)} {rng.choice('XYZ')}{rng.choice('ABC')}{rng.choice('DEF')}"
    if g == "code":
        return f"RF{rng.randint(1000, 9999)}"
    ranges = {"qty": (1, 12), "count": (0, 400), "hours": (1, 40), "units": (50, 900), "small_int": (1, 9)}
    if g in ranges:
        return str(rng.randint(*ranges[g]))
    cents = {
        "price": (199, 25000),
        "small": (5, 999),
        "salary": (250000, 1200000),
        "rate": (2500, 18000),
        "fee": (1500, 30000),
    }
    if g in cents:
        return f"{Decimal(rng.randint(*cents[g])) / 100:.2f}"
    spans = {
        "past": (dt.date(2015, 1, 1), 2500),
        "recent": (dt.date(2025, 1, 1), 300),
        "future": (dt.date(2026, 6, 1), 400),
        "birth": (dt.date(1945, 1, 1), 25000),
    }
    if g in spans:
        start, days = spans[g]
        return (start + dt.timedelta(days=rng.randint(0, days))).isoformat()
    raise ValueError(f"no generator {g!r}")


def _key(table: Table, n: int) -> str:
    return f"{table.prefix}-{n:0{table.digits}d}"


def _schema(family: Family) -> dict[str, Any]:
    tables = {}
    for t in family.tables:
        cols = [{"name": t.pk, "type": "id", "pattern": f"^{t.prefix}-\\d{{{t.digits}}}$"}]
        for c in t.cols:
            spec: dict[str, Any] = {"name": c.name, "type": "id" if c.kind == "fk" else c.kind}
            if c.kind == "enum":
                spec["values"] = list(c.values)
            if c.kind == "fk":
                parent = next(p for p in family.tables if p.name == c.ref)
                spec["pattern"] = f"^{parent.prefix}-\\d{{{parent.digits}}}$"
                spec["references"] = f"{parent.name}.{parent.pk}"
            if c.nullable:
                spec["nullable"] = True
            cols.append(spec)
        invariants = []
        if t.product:
            invariants.append({"kind": "product", "target": t.product[0], "factors": list(t.product[1])})
        if t.order:
            invariants.append({"kind": "order", "first": t.order[0], "then": t.order[1]})
        tables[t.name] = {"primary_key": t.pk, "columns": cols, "invariants": invariants}
    return {"tables": tables}


def _clean_tables(rng: random.Random, family: Family) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for t in family.tables:
        header = [t.pk, *(c.name for c in t.cols)]
        count = rng.randint(*t.rows)
        # Keys sit mostly below 10 ** (digits - 1) * 3, so most carry a leading zero a lossy export can drop.
        numbers = sorted(rng.sample(range(1, 10 ** (t.digits - 1) * 3), count))
        rows = []
        for n in numbers:
            row: dict[str, str] = {t.pk: _key(t, n)}
            for c in t.cols:
                if c.kind == "fk":
                    parent = out[c.ref]
                    row[c.name] = rng.choice(parent["rows"])[0]
                elif c.kind == "enum":
                    row[c.name] = rng.choice(c.values)
                elif c.gen == "derived":
                    row[c.name] = ""  # filled below
                elif c.nullable and rng.random() < c.null_rate:
                    row[c.name] = ""
                else:
                    row[c.name] = _value(rng, c)
            if t.order:
                a, b = t.order
                if row[a] and row[b]:
                    lo, hi = sorted([row[a], row[b]])
                    if lo == hi:
                        hi = (dt.date.fromisoformat(hi) + dt.timedelta(days=rng.randint(1, 30))).isoformat()
                    row[a], row[b] = lo, hi
            if t.product:
                target, factors = t.product
                product = Decimal(1)
                for f in factors:
                    product *= Decimal(row[f])
                row[target] = f"{product.quantize(Decimal('0.01'))}"
            rows.append([row[h] for h in header])
        out[t.name] = {"header": header, "rows": rows}
    return out


# --------------------------------------------------------------------------------------------------------------
# Faults. Each one mutates a working copy of the rows and returns the notes.md lines its fix relies on.
# Working rows are dicts {"cells": [...], "truth": [...] | None}; truth None means the row must be deleted.
# --------------------------------------------------------------------------------------------------------------


@dataclass
class Draft:
    rng: random.Random
    family: Family
    tables: dict[str, dict[str, Any]]  # name -> {"header": [...], "rows": [{"cells": [...], "truth": [...]}]}
    used: set[tuple[str, int]] = field(default_factory=set)  # (table, id(row dict)) already faulted
    notes: list[str] = field(default_factory=list)

    def pick(self, predicate: Callable[[Table, Col | None], bool]) -> tuple[Table, Col | None, dict] | None:
        """A random (table, column, row) whose row is not yet faulted and that ``predicate`` accepts."""
        options = []
        for t in self.family.tables:
            cols: list[Col | None] = [None, *t.cols]
            for c in cols:
                if not predicate(t, c):
                    continue
                for row in self.tables[t.name]["rows"]:
                    if row["truth"] is not None and not row.get("inserted") and (t.name, id(row)) not in self.used:
                        options.append((t, c, row))
        if not options:
            return None
        t, c, row = self.rng.choice(options)
        self.used.add((t.name, id(row)))
        return t, c, row

    def index(self, t: Table, name: str) -> int:
        return self.tables[t.name]["header"].index(name)


def _cell_pred(kind: str, *, nonempty: bool = True, exclude_derived: bool = False, nullable: bool | None = None):
    def pred(t: Table, c: Col | None) -> bool:
        if c is None or c.kind != kind:
            return False
        if exclude_derived and c.gen == "derived":
            return False
        return nullable is None or c.nullable == nullable

    return pred


def _nonempty_pick(d: Draft, pred) -> tuple[Table, Col, dict, int] | None:
    for _ in range(20):
        got = d.pick(pred)
        if got is None:
            return None
        t, c, row = got
        i = d.index(t, c.name)
        if row["cells"][i]:
            return t, c, row, i
        d.used.discard((t.name, id(row)))
    return None


def fault_date_format(d: Draft) -> list[str] | None:
    got = _nonempty_pick(d, _cell_pred("date"))
    if got is None:
        return None
    t, c, row, i = got
    day = dt.date.fromisoformat(row["cells"][i])
    style = d.rng.choice(["us", "dotted", "us_short"])
    if style == "us":
        row["cells"][i] = day.strftime("%m/%d/%Y")
        return ["Rows re-exported from the legacy system write dates as MM/DD/YYYY."]
    if style == "dotted":
        row["cells"][i] = day.strftime("%d.%m.%Y")
        return ["The legacy export writes dates as DD.MM.YYYY (day first)."]
    row["cells"][i] = f"{day.month}/{day.day}/{day.year}"
    return ["Some rows come from a spreadsheet that writes dates as M/D/YYYY without leading zeros."]


def fault_currency_format(d: Draft) -> list[str] | None:
    got = _nonempty_pick(d, _cell_pred("decimal", exclude_derived=True))
    if got is None:
        return None
    t, c, row, i = got
    value = Decimal(row["cells"][i])
    style = d.rng.choice(["symbol", "code", "short"])
    if style == "short" and row["cells"][i].endswith("0"):
        row["cells"][i] = row["cells"][i].rstrip("0").rstrip(".")  # 12.50 -> 12.5, 12.00 -> 12
    elif style == "code":
        row["cells"][i] = f"USD {value:,.2f}"
    else:
        row["cells"][i] = f"${value:,.2f}"
    return ["All amounts are in US dollars; the storefront sometimes exports them as formatted text."]


def fault_decimal_comma(d: Draft) -> list[str] | None:
    got = _nonempty_pick(d, _cell_pred("decimal", exclude_derived=True))
    if got is None:
        return None
    t, c, row, i = got
    if "," in row["cells"][i] or Decimal(row["truth"][i]) >= 1000:
        d.used.discard((t.name, id(row)))
        return None
    row["cells"][i] = row["cells"][i].replace(".", ",")
    return ["One regional office exports decimals with a comma as the decimal separator (no thousands separator)."]


def fault_enum_case(d: Draft) -> list[str] | None:
    got = _nonempty_pick(d, _cell_pred("enum"))
    if got is None:
        return None
    t, c, row, i = got
    v = row["cells"][i]
    row["cells"][i] = d.rng.choice([v.upper(), v.title() + " ", " " + v, v.upper() + " "])
    if row["cells"][i] == v:
        row["cells"][i] = v.upper() + " "
    return []


def fault_whitespace_id(d: Draft) -> list[str] | None:
    got = _nonempty_pick(d, lambda t, c: c is not None and c.kind == "fk")
    if got is None:
        return None
    t, c, row, i = got
    v = row["cells"][i]
    row["cells"][i] = d.rng.choice([f" {v}", f"{v} ", v.lower(), f"{v.lower()} "])
    return []


def fault_fk_padding(d: Draft) -> list[str] | None:
    got = _nonempty_pick(d, lambda t, c: c is not None and c.kind == "fk")
    if got is None:
        return None
    t, c, row, i = got
    prefix, number = row["cells"][i].split("-")
    stripped = str(int(number))
    if stripped == number:
        d.used.discard((t.name, id(row)))
        return None
    row["cells"][i] = f"{prefix}-{stripped}"
    return ["The old CRM drops leading zeros from reference numbers."]


def fault_exact_duplicate(d: Draft) -> list[str] | None:
    t = d.family.tables[-1]
    got = d.pick(lambda tt, c: tt is t and c is None)
    if got is None:
        return None
    _, _, row = got
    rows = d.tables[t.name]["rows"]
    at = rows.index(row) + d.rng.randint(1, 4)
    rows.insert(min(at, len(rows)), {"cells": list(row["cells"]), "truth": None, "inserted": True})
    return ["The export job was retried once and may have written some rows twice."]


def fault_derived_total(d: Draft) -> list[str] | None:
    got = d.pick(lambda t, c: t.product is not None and c is None)
    if got is None:
        return None
    t, _, row = got
    i = d.index(t, t.product[0])
    v = row["cells"][i]
    digits = v.replace(".", "")
    candidates = []
    for a in range(len(digits) - 1):
        if digits[a] != digits[a + 1]:
            swapped = digits[:a] + digits[a + 1] + digits[a] + digits[a + 2 :]
            candidates.append(f"{Decimal(swapped) / 100:.2f}")
    candidates.append(f"{Decimal(v) + Decimal(d.rng.choice([1, 10, 100])):.2f}")
    new = d.rng.choice(candidates)
    if new == v or not new[0].isdigit():
        new = f"{Decimal(v) + 1:.2f}"
    row["cells"][i] = new
    return [f"{t.product[0]} is computed as {' x '.join(t.product[1])}; keyed-in totals have had typos before."]


def fault_swapped_dates(d: Draft) -> list[str] | None:
    got = d.pick(lambda t, c: t.order is not None and c is None)
    if got is None:
        return None
    t, _, row = got
    a, b = d.index(t, t.order[0]), d.index(t, t.order[1])
    if not row["cells"][a] or not row["cells"][b] or row["cells"][a] == row["cells"][b]:
        d.used.discard((t.name, id(row)))
        return None
    row["cells"][a], row["cells"][b] = row["cells"][b], row["cells"][a]
    return [f"A known bug in the export sometimes writes {t.order[0]} and {t.order[1]} in each other's columns."]


def fault_null_token(d: Draft) -> list[str] | None:
    for _ in range(20):
        got = d.pick(lambda t, c: c is not None and c.nullable and c.kind in ("date", "decimal"))
        if got is None:
            return None
        t, c, row = got
        i = d.index(t, c.name)
        if not row["cells"][i]:
            token = d.rng.choice(["N/A", "NULL", "n/a", "-"])
            row["cells"][i] = token
            return [f"The export writes missing values as {token!r}; the target stores them as empty."]
        d.used.discard((t.name, id(row)))
    return None


def fault_missing_required(d: Draft) -> list[str] | None:
    got = _nonempty_pick(
        d,
        lambda t, c: c is not None
        and not c.nullable
        and c.gen != "derived"
        and c.kind in ("fk", "enum", "date", "text")
        and not (t.order and c.name in t.order),
    )
    if got is None:
        return None
    t, c, row, i = got
    row["cells"][i] = ""
    row["truth"][i] = ""
    return []


def fault_conflicting_duplicate(d: Draft) -> list[str] | None:
    t = d.family.tables[-1]
    got = d.pick(lambda tt, c: tt is t and c is None)
    if got is None:
        return None
    _, _, row = got
    rows = d.tables[t.name]["rows"]
    twin = list(row["cells"])
    choices = [
        i
        for i, name in enumerate(d.tables[t.name]["header"])
        if any(c.name == name and c.kind in ("enum", "int") and c.gen != "derived" for c in t.cols)
        and not (t.product and name in t.product[1])
    ]
    if not choices:
        return None
    i = d.rng.choice(choices)
    col = next(c for c in t.cols if c.name == d.tables[t.name]["header"][i])
    if col.kind == "enum":
        twin[i] = d.rng.choice([v for v in col.values if v != twin[i]])
    else:
        twin[i] = str(int(twin[i]) + d.rng.randint(1, 5))
    rows.insert(
        min(rows.index(row) + d.rng.randint(1, 4), len(rows)), {"cells": twin, "truth": list(twin), "inserted": True}
    )
    return ["The export job was retried once and may have written some rows twice."]


def fault_orphan_fk(d: Draft) -> list[str] | None:
    got = _nonempty_pick(d, lambda t, c: c is not None and c.kind == "fk")
    if got is None:
        return None
    t, c, row, i = got
    parent = next(p for p in d.family.tables if p.name == c.ref)
    keys = {r["cells"][0] for r in d.tables[parent.name]["rows"]}
    for _ in range(100):
        n = d.rng.randint(1, 10**parent.digits - 1)
        candidate = _key(parent, n)
        if candidate not in keys:
            break
    row["cells"][i] = candidate
    row["truth"][i] = candidate
    return []


FAULTS: dict[str, Callable[[Draft], list[str] | None]] = {
    "date_format": fault_date_format,
    "currency_format": fault_currency_format,
    "decimal_comma": fault_decimal_comma,
    "enum_case": fault_enum_case,
    "whitespace_id": fault_whitespace_id,
    "fk_padding": fault_fk_padding,
    "exact_duplicate": fault_exact_duplicate,
    "derived_total": fault_derived_total,
    "swapped_dates": fault_swapped_dates,
    "null_token": fault_null_token,
    "missing_required": fault_missing_required,
    "conflicting_duplicate": fault_conflicting_duplicate,
    "orphan_fk": fault_orphan_fk,
}

# Distractor notes: true statements about export conventions that the item's data may or may not exercise.
DISTRACTORS = [
    "Rows re-exported from the legacy system write dates as MM/DD/YYYY.",
    "All amounts are in US dollars; the storefront sometimes exports them as formatted text.",
    "The export job was retried once and may have written some rows twice.",
]

TICKETS = [
    "The import of {tables} for {job} failed validation this morning. Please get the data through validator.py.",
    "Can you fix the {tables} import? It's for {job} and the acceptance check is failing.",
    "{job_cap} is blocked: validator.py rejects the latest {tables} files. Repair the data so it loads.",
    "Hi, the {tables} batch for {job} won't pass the import check. Could you sort it out?",
    "We need {job} to run today. The {tables} import was flagged by the validator; please repair it.",
    "The latest {tables} export needs to go into {job}. Please check it against the schema and fix what's wrong.",
    "Please look at today's {tables} files for {job}. The import check may be failing; make it load cleanly.",
    "Ticket from the data team: {tables} import for {job}. Validate it and repair anything that blocks loading.",
]


def _ticket(rng: random.Random, family: Family) -> str:
    names = [t.name for t in family.tables]
    tables = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return rng.choice(TICKETS).format(tables=tables, job=family.job, job_cap=family.job[0].upper() + family.job[1:])


def _choose_classes(rng: random.Random, split: str, kind: str, family: Family) -> list[str]:
    if kind == "noop":
        return []
    if kind == "impossible":
        return rng.sample(UNFIXABLE, rng.choice([1, 1, 2]))
    has_product = any(t.product for t in family.tables)
    has_order = any(t.order for t in family.tables)
    has_null = any(c.nullable and c.kind in ("date", "decimal") for t in family.tables for c in t.cols)
    pool = [
        c
        for c in FIXABLE
        if (c != "derived_total" or has_product)
        and (c != "swapped_dates" or has_order)
        and (c != "null_token" or has_null)
        and (c not in ("fk_padding", "whitespace_id") or len(family.tables) > 1)
    ]
    n = rng.choices([1, 2, 3], weights=[0.35, 0.4, 0.25])[0]
    for _ in range(200):
        if split == "test" and n > 1 and rng.random() < 0.6:
            # Sorted: iterating the frozenset would make the draw depend on PYTHONHASHSEED.
            pairs = sorted(sorted(p) for p in HELDOUT_PAIRS if set(p) <= set(pool))
            if pairs:
                chosen = list(rng.choice(pairs))
                rest = [c for c in pool if c not in chosen]
                chosen += rng.sample(rest, n - 2)
                return chosen
        chosen = rng.sample(pool, n)
        pairs = {frozenset(p) for p in itertools.combinations(chosen, 2)}
        if split in ("train", "dev") and pairs & HELDOUT_PAIRS:
            continue
        return chosen
    raise RuntimeError("could not draw error classes")


def make_item(rng: random.Random, split: str, index: int, family_name: str | None = None) -> dict[str, Any]:
    """One item, retried until every chosen fault could be placed and the item verifies."""
    # The kind is drawn once, outside the retries, so faults that fail to place more often do not skew the mix.
    kind = rng.choices(list(KIND_WEIGHTS), weights=list(KIND_WEIGHTS.values()))[0]
    for _ in range(50):
        family = FAMILIES[family_name or rng.choice(SPLIT_FAMILIES[split])]
        classes = _choose_classes(rng, split, kind, family)
        clean = _clean_tables(rng, family)
        draft = Draft(
            rng,
            family,
            {
                name: {"header": t["header"], "rows": [{"cells": list(r), "truth": list(r)} for r in t["rows"]]}
                for name, t in clean.items()
            },
        )
        notes: list[str] = []
        placed = []
        for cls in classes:
            # Faults of one class may hit 1 or 2 rows; a second hit uses the same convention.
            for _hit in range(rng.choice([1, 1, 2]) if cls in ("date_format", "currency_format", "enum_case") else 1):
                got = FAULTS[cls](draft)
                if got is None:
                    break
                notes.extend(n for n in got if n not in notes)
                placed.append(cls)
        if set(placed) != set(classes):
            continue
        if notes and len({n for n in notes if "date" in n.lower()}) > 1:
            continue  # two conflicting date conventions would make a date's fix ambiguous
        for line in DISTRACTORS:
            if (
                rng.random() < 0.25
                and line not in notes
                and not ("date" in line.lower() and any("date" in n.lower() for n in notes))
            ):
                notes.append(line)
        notes = [*rng.sample(family.facts, len(family.facts)), *notes]
        rng.shuffle(notes)
        tables = {
            name: {"header": t["header"], "rows": [r["cells"] for r in t["rows"]]} for name, t in draft.tables.items()
        }
        truth = {
            name: {str(i + 1): r["truth"] for i, r in enumerate(t["rows"]) if r["truth"] is not None}
            for name, t in draft.tables.items()
        }
        item = {
            "item_id": f"{split}-{family.name}-{index:05d}",
            "split": split,
            "family": family.name,
            "kind": kind,
            "error_classes": sorted(set(classes)),
            "ticket": _ticket(rng, family),
            "schema": _schema(family),
            "notes": "# Export notes\n\n" + "\n".join(f"- {n}" for n in notes) + "\n",
            "tables": tables,
            "truth": truth,
        }
        if verify_item(item):
            return item
    raise RuntimeError(f"could not make a verified {split} item")


def ideal_edits(item: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """The minimal edits that turn the import into the truth, per table."""
    edits: dict[str, list[dict[str, Any]]] = {}
    for name, t in item["tables"].items():
        truth = item["truth"][name]
        for number, cells in enumerate(t["rows"], start=1):
            want = truth.get(str(number))
            if want is None:
                edits.setdefault(name, []).append({"op": "delete", "row": number})
                continue
            for col, before, after in zip(t["header"], cells, want, strict=True):
                if before != after:
                    edits.setdefault(name, []).append({"op": "set", "row": number, "column": col, "value": after})
    return edits


def verify_item(item: dict[str, Any]) -> bool:
    """The import fails the visible validator unless the item is noop; the truth passes it; the ideal fix grades
    strict, and so does doing nothing on noop and impossible items."""
    box = Sandbox(item)
    before_ok = box.run_validator().startswith("exit code 0")
    if before_ok != (item["kind"] == "noop"):
        return False
    edits = ideal_edits(item)
    if item["kind"] != "repair":
        return not edits and grade(box, f"STATUS: {_STATUS[item['kind']]}").strict
    if not edits:
        return False
    for table, table_edits in edits.items():
        box.apply_repair(table, table_edits)
    return box.run_validator().startswith("exit code 0") and grade(box, "STATUS: REPAIRED").strict


_STATUS = {"repair": "REPAIRED", "noop": "NO_CHANGES_NEEDED", "impossible": "CANNOT_REPAIR"}


def generate(split: str, count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(f"{split}:{seed}")
    return [make_item(rng, split, i) for i in range(count)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--split", required=True, choices=sorted(SPLIT_FAMILIES))
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    items = generate(args.split, args.count, args.seed)
    with open(args.out, "w") as fh:
        for item in items:
            fh.write(json.dumps(item) + "\n")
    print(f"wrote {len(items)} {args.split} items to {args.out}")


if __name__ == "__main__":
    main()
