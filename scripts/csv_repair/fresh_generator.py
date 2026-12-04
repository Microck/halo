"""Independent held-out item generator for the CSV import-repair benchmark (``split: "fresh"``).

Written against the item contract in ``sandbox.py`` only (its module docstring and ``VALIDATOR_SOURCE``), with its own
schema families, value pools, corruption surface forms, tickets and notes, so the items share nothing with the
training generator but the contract.

    python -m scripts.csv_repair.fresh_generator --count 200 --seed 9001 --out fresh.jsonl
    python -m scripts.csv_repair.fresh_generator --check          # self-check 300 items against the sandbox

How an item is built: a family spec yields clean tables, then every row is wrapped as ``{"cells", "truth", "locked"}``.
A fault rewrites ``cells`` (the import) and leaves ``truth`` (the repair), or inserts a row whose ``truth`` is ``None``
(a duplicate to delete). A fault locks the rows it touches, so each row carries at most one fault and every fix stays
independent of the others. Row numbers are assigned only at the end, from the final import order.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
from collections import Counter
from collections.abc import Callable
from decimal import Decimal
from typing import Any

from scripts.csv_repair.sandbox import Sandbox, grade

Row = dict[str, Any]  # {"cells": list[str], "truth": list[str] | None, "locked": bool}
Gen = Callable[[random.Random, dict[str, str], dict[str, list[str]]], str]

CENT = Decimal("0.01")
PEOPLE = [
    "Ines Carvalho",
    "Tobias Lindqvist",
    "Marguerite Oyelaran",
    "Dmitri Vasko",
    "Hana Kobayashi",
    "Rafael Quintero",
    "Sunniva Aas",
    "Kwabena Ofori",
    "Lucia Bellandi",
    "Arjun Deshmukh",
    "Freya Nakamura",
    "Oskar Brandt",
    "Noor Haddad",
    "Mateus Ferreira",
    "Yara Solberg",
    "Callum Rhys",
    "Zofia Nowak",
    "Emeka Udoka",
    "Petra Halloran",
    "Jun Takeda",
]


# -- value generators -----------------------------------------------------------------------------------------------
def pick(*options: str) -> Gen:
    return lambda rng, row, keys: rng.choice(options)


def integer(lo: int, hi: int) -> Gen:
    return lambda rng, row, keys: str(rng.randint(lo, hi))


def dec(lo: float, hi: float, step: float = 0.01) -> Gen:
    """A 2-decimal value in [lo, hi] on a grid of ``step``."""
    lo_c, hi_c, step_c = round(lo * 100), round(hi * 100), round(step * 100)
    return lambda rng, row, keys: f"{Decimal(rng.randrange(lo_c, hi_c + 1, step_c)) / 100:.2f}"


def date(start: str, span_days: int) -> Gen:
    base = dt.date.fromisoformat(start).toordinal()
    return lambda rng, row, keys: dt.date.fromordinal(base + rng.randint(0, span_days)).isoformat()


def after(column: str, lo: int, hi: int) -> Gen:
    """A date ``lo..hi`` days after another column of the same row (``lo >= 1`` keeps the pair strictly ordered)."""
    return lambda rng, row, keys: (dt.date.fromisoformat(row[column]) + dt.timedelta(rng.randint(lo, hi))).isoformat()


def col(name: str, kind: str, gen: Gen | None = None, **extra: Any) -> dict[str, Any]:
    """A column. Keys starting with ``_`` are generator hints and never reach schema.json."""
    return {"name": name, "type": kind, "_gen": gen, **extra}


def unique(name: str, *pool: str) -> dict[str, Any]:
    """A text column whose values do not repeat within a table (the pool must outnumber the table's rows)."""
    return col(name, "text", pick(*pool), _unique=pool)


def pk(name: str, prefix: str, width: int) -> dict[str, Any]:
    return col(name, "id", pattern=rf"^{prefix}-\d{{{width}}}$", _id=(prefix, width))


def fk(name: str, parent: str, parent_key: str, prefix: str, width: int) -> dict[str, Any]:
    return col(
        name,
        "id",
        lambda rng, row, keys: rng.choice(keys[parent]),
        pattern=rf"^{prefix}-\d{{{width}}}$",
        references=f"{parent}.{parent_key}",
    )


def enum(name: str, *values: str, **extra: Any) -> dict[str, Any]:
    return col(name, "enum", pick(*values), values=list(values), **extra)


def product(target: str, *factors: str) -> dict[str, Any]:
    return {"kind": "product", "target": target, "factors": list(factors)}


def order(first: str, then: str) -> dict[str, Any]:
    return {"kind": "order", "first": first, "then": then}


# -- schema families ------------------------------------------------------------------------------------------------
# Parents come before the tables that reference them. ``rows`` is the clean row count; faults add at most 4 rows, so
# every table stays within 8 to 30 rows. ``_money`` marks decimals that are currency amounts, ``_null_p`` is the share
# of empty cells in a nullable column.
def _grant_paid(rng: random.Random, row: dict[str, str], keys: dict[str, list[str]]) -> str:
    if row["status"] in ("requested", "approved"):
        return ""
    return after("requested", 3, 45)(rng, row, keys)


FAMILIES: list[dict[str, Any]] = [
    {
        "name": "fresh_apiary",
        "source": "the apiary field crew",
        "what": "hive and honey harvest records",
        "currency": None,
        "trivia": [
            "Yard names follow the landowner agreements, not the map grid.",
            "Scale at the extraction shed was recalibrated in spring; no rows are affected.",
            "Hives moved between yards keep their original hive code.",
            "Questions about the handheld sync go to the Tuesday coordination call.",
        ],
        "tables": [
            {
                "name": "hives",
                "rows": (8, 13),
                "invariants": [],
                "columns": [
                    pk("hive_id", "HV", 4),
                    col(
                        "yard",
                        "text",
                        pick("Alder Creek", "Stone Barn", "Heather Bank", "Mill Orchard", "Quarry Edge"),
                    ),
                    enum("breed", "carniolan", "italian", "buckfast", "russian"),
                    col("queen_year", "int", integer(2021, 2025)),
                    col("installed", "date", date("2021-03-10", 1300)),
                    enum("status", "active", "queenless", "overwintering", "retired"),
                ],
            },
            {
                "name": "harvests",
                "rows": (10, 24),
                "invariants": [product("yield_kg", "frames", "kg_per_frame"), order("pulled", "extracted")],
                "columns": [
                    pk("harvest_id", "HR", 5),
                    fk("hive_id", "hives", "hive_id", "HV", 4),
                    col("pulled", "date", date("2025-05-20", 110)),
                    col("extracted", "date", after("pulled", 1, 6)),
                    col("frames", "int", integer(4, 18)),
                    col("kg_per_frame", "decimal", dec(1.60, 3.20, 0.05)),
                    col("yield_kg", "decimal"),
                    enum("grade", "light_amber", "amber", "dark", "comb"),
                    col("moisture_pct", "decimal", dec(16.00, 18.90, 0.10), nullable=True, _null_p=0.4),
                ],
            },
        ],
    },
    {
        "name": "fresh_observatory",
        "source": "the observatory night staff",
        "what": "telescope observing log",
        "currency": None,
        "trivia": [
            "Session times are logged in UT; the night column is the local evening the dome opened.",
            "The roll-off roof motor was serviced in October.",
            "Target names follow the catalogue the observer typed, so both Messier and NGC forms occur.",
            "Flat frames are stored separately and are not part of this export.",
        ],
        "tables": [
            {
                "name": "instruments",
                "rows": (8, 11),
                "invariants": [],
                "columns": [
                    pk("instrument_id", "SC", 3),
                    unique(
                        "name",
                        "Herschel",
                        "Leavitt",
                        "Tycho",
                        "Cannon",
                        "Al-Sufi",
                        "Mitchell",
                        "Banneker",
                        "Payne",
                        "Somerville",
                        "Messier",
                        "Rubin",
                        "Aryabhata",
                        "Fleming",
                        "Hypatia",
                    ),
                    col("aperture_mm", "int", pick("90", "106", "130", "250", "280", "400", "500")),
                    enum("mount", "equatorial", "alt_az", "dobsonian"),
                    col("commissioned", "date", date("2012-01-15", 4500)),
                ],
            },
            {
                "name": "sessions",
                "rows": (10, 26),
                "invariants": [product("integration_s", "exposures", "exposure_s")],
                "columns": [
                    pk("session_id", "OBS", 5),
                    fk("instrument_id", "instruments", "instrument_id", "SC", 3),
                    col(
                        "target",
                        "text",
                        pick(
                            "M31",
                            "M42",
                            "NGC 7000",
                            "M81",
                            "IC 1396",
                            "M13",
                            "NGC 891",
                            "M101",
                            "NGC 2244",
                            "Comet 12P",
                        ),
                    ),
                    col("night", "date", date("2025-01-04", 320)),
                    enum("filter", "luminance", "red", "green", "blue", "h_alpha", "oiii"),
                    col("exposures", "int", integer(8, 90)),
                    col(
                        "exposure_s", "decimal", pick("30.00", "60.00", "90.00", "120.00", "180.00", "300.00", "7.50")
                    ),
                    col("integration_s", "decimal"),
                    col("seeing_arcsec", "decimal", dec(1.10, 4.20, 0.05), nullable=True, _null_p=0.35),
                ],
            },
        ],
    },
    {
        "name": "fresh_kiln",
        "source": "the ceramics studio office",
        "what": "kiln firing ledger",
        "currency": ("£", "GBP"),
        "trivia": [
            "The raku kiln is fired outdoors and is not logged in bad weather.",
            "Members are billed monthly from this ledger.",
            "Shelf wash was reapplied to both electric kilns in August.",
            "Peak temperature is only recorded when the pyrometer was plugged in.",
        ],
        "tables": [
            {
                "name": "firings",
                "rows": (10, 26),
                "invariants": [product("firing_fee", "pieces", "fee_per_piece"), order("loaded", "unloaded")],
                "columns": [
                    pk("firing_id", "FR", 4),
                    enum("kiln", "electric_a", "electric_b", "gas_downdraft", "raku"),
                    col("loaded", "date", date("2025-02-03", 280)),
                    col("unloaded", "date", after("loaded", 1, 3)),
                    col("pieces", "int", integer(6, 64)),
                    col("fee_per_piece", "decimal", pick("1.50", "2.25", "2.75", "3.40", "4.00", "5.50"), _money=True),
                    col("firing_fee", "decimal", _money=True),
                    col("operator", "text", pick(*PEOPLE[6:14])),
                    col("peak_temp_c", "int", integer(980, 1290), nullable=True, _null_p=0.4),
                ],
            },
        ],
    },
    {
        "name": "fresh_vineyard",
        "source": "the cellar and vineyard crew",
        "what": "vintage picking and press records",
        "currency": None,
        "trivia": [
            "Block codes were renumbered after the 2019 replanting; old codes are not used anywhere.",
            "Bin weights come from the weighbridge ticket, not the field estimate.",
            "Brix is only measured on fruit that stays on the estate.",
            "Vessel names are painted on the tanks and barrels and are not unique across vintages.",
        ],
        "tables": [
            {
                "name": "blocks",
                "rows": (8, 12),
                "invariants": [],
                "columns": [
                    pk("block_id", "BLK", 3),
                    col(
                        "varietal",
                        "text",
                        pick(
                            "Pinot Noir", "Chardonnay", "Riesling", "Syrah", "Gamay", "Chenin Blanc", "Cabernet Franc"
                        ),
                    ),
                    col("hectares", "decimal", dec(0.40, 6.80, 0.05)),
                    col("planted", "date", date("1996-03-01", 9000)),
                    enum("trellis", "vsp", "guyot", "pergola", "bush"),
                ],
            },
            {
                "name": "pickings",
                "rows": (9, 20),
                "invariants": [product("total_kg", "bins", "kg_per_bin")],
                "columns": [
                    pk("picking_id", "PK", 5),
                    fk("block_id", "blocks", "block_id", "BLK", 3),
                    col("picked", "date", date("2025-08-25", 50)),
                    col("crew_lead", "text", pick(*PEOPLE[10:17])),
                    col("bins", "int", integer(3, 40)),
                    col("kg_per_bin", "decimal", dec(380.00, 470.00, 0.50)),
                    col("total_kg", "decimal"),
                    col("brix", "decimal", dec(19.50, 25.80, 0.10), nullable=True, _null_p=0.35),
                    enum("destination", "estate_press", "cooperative", "sold_fruit"),
                ],
            },
            {
                "name": "press_lots",
                "rows": (8, 18),
                "invariants": [order("pressed", "racked")],
                "columns": [
                    pk("lot_id", "LOT", 4),
                    fk("picking_id", "pickings", "picking_id", "PK", 5),
                    col("pressed", "date", date("2025-08-27", 55)),
                    col("racked", "date", after("pressed", 2, 30), nullable=True, _null_p=0.4),
                    enum("press_program", "whole_cluster", "destemmed", "saignee"),
                    col("litres", "int", integer(450, 9800)),
                    col(
                        "vessel",
                        "text",
                        pick("Tank 3", "Tank 7", "Foudre B", "Barrel row 12", "Amphora 2", "Tank 11", "Egg 1"),
                    ),
                ],
            },
        ],
    },
    {
        "name": "fresh_trailcare",
        "source": "the trail stewardship office",
        "what": "volunteer trail work log",
        "currency": None,
        "trivia": [
            "Trail lengths come from the 2022 GPS resurvey.",
            "Work parties under four people are still logged, they just do not get a tool trailer.",
            "The canyon district closes to crews during raptor nesting.",
            "Hours are reported per volunteer, as agreed with the land trust.",
        ],
        "tables": [
            {
                "name": "trails",
                "rows": (8, 12),
                "invariants": [],
                "columns": [
                    pk("trail_id", "TR", 3),
                    unique(
                        "name",
                        "Osprey Loop",
                        "Granite Stair",
                        "Old Flume Path",
                        "Kestrel Traverse",
                        "Mossy Hollow",
                        "Saddleback Spur",
                        "Tamarack Cut",
                        "Bluff Overlook",
                        "Charcoal Kiln Trail",
                        "Wren Gully",
                        "Lower Switchbacks",
                        "Heron Marsh Boardwalk",
                        "Cinder Cone Rim",
                        "Miners Ditch",
                        "Larch Bench",
                    ),
                    enum("district", "north_ridge", "lakeshore", "canyon", "foothills"),
                    col("length_km", "decimal", dec(1.20, 18.60, 0.10)),
                    enum("difficulty", "easy", "moderate", "strenuous"),
                    col("last_surveyed", "date", date("2022-04-01", 1200), nullable=True, _null_p=0.35),
                ],
            },
            {
                "name": "work_parties",
                "rows": (10, 26),
                "invariants": [product("volunteer_hours", "volunteers", "hours_each"), order("started", "finished")],
                "columns": [
                    pk("party_id", "WP", 5),
                    fk("trail_id", "trails", "trail_id", "TR", 3),
                    col("started", "date", date("2025-03-15", 220)),
                    col("finished", "date", after("started", 1, 4)),
                    col("volunteers", "int", integer(3, 22)),
                    col("hours_each", "decimal", pick("4.00", "5.50", "6.00", "6.25", "7.50", "8.00", "12.75")),
                    col("volunteer_hours", "decimal"),
                    enum("task", "brushing", "drainage", "tread_repair", "signage", "bridge_work"),
                    col("lead", "text", pick(*PEOPLE[3:12])),
                ],
            },
        ],
    },
    {
        "name": "fresh_grants",
        "source": "the research grants desk",
        "what": "grant award and disbursement register",
        "currency": ("$", "USD"),
        "trivia": [
            "Award ceilings include indirect costs.",
            "The committee meets on the first Thursday of each month.",
            "Institute names are as written on the award letter.",
            "Returned payments keep the date the original transfer went out.",
        ],
        "tables": [
            {
                "name": "grants",
                "rows": (8, 13),
                "invariants": [order("awarded", "closes")],
                "columns": [
                    pk("grant_id", "GR", 5),
                    col("principal", "text", pick(*PEOPLE)),
                    col(
                        "institute",
                        "text",
                        pick(
                            "Halden Marine Institute",
                            "Tavira Polytechnic",
                            "Northfell Observatory",
                            "Institute for Soil Science, Brno",
                            "Coastal Ecology Unit",
                            "Meridian School of Design",
                        ),
                    ),
                    enum("program", "seed", "fellowship", "equipment", "field_study"),
                    col("awarded", "date", date("2023-01-10", 700)),
                    col("closes", "date", after("awarded", 365, 1095)),
                    col("ceiling", "decimal", dec(15000, 480000, 250), _money=True),
                ],
            },
            {
                "name": "disbursements",
                "rows": (10, 26),
                "invariants": [order("requested", "paid")],
                "columns": [
                    pk("disb_id", "DB", 6),
                    fk("grant_id", "grants", "grant_id", "GR", 5),
                    enum("category", "travel", "consumables", "stipend", "equipment", "publication"),
                    col("amount", "decimal", dec(180, 24000, 0.05), _money=True),
                    enum("status", "requested", "approved", "paid", "returned"),
                    col("requested", "date", date("2025-01-06", 300)),
                    col("paid", "date", _grant_paid, nullable=True),
                    col("approver", "text", pick(*PEOPLE[:6]), nullable=True, _null_p=0.3),
                ],
            },
        ],
    },
    {
        "name": "fresh_conservation",
        "source": "the museum conservation studio",
        "what": "object treatment register",
        "currency": ("€", "EUR"),
        "trivia": [
            "Accession numbers carry the year the object entered the collection.",
            "Treatments still open at export time have no closing date yet.",
            "Hourly rates differ by conservator grade and by funding source.",
            "Condition photographs live on the imaging server, not in this export.",
        ],
        "tables": [
            {
                "name": "treatments",
                "rows": (10, 26),
                "invariants": [product("cost", "hours", "hourly_rate"), order("opened", "closed")],
                "columns": [
                    pk("treatment_id", "CT", 5),
                    col(
                        "accession_no",
                        "id",
                        lambda rng, row, keys: f"ACC.{rng.randint(1921, 2019)}.{rng.randint(1, 640):03d}",
                        pattern=r"^ACC\.\d{4}\.\d{3}$",
                    ),
                    col(
                        "object",
                        "text",
                        pick(
                            "Bronze oil lamp",
                            "Embroidered sampler",
                            "Lacquer writing box",
                            "Glass plate negative, cracked",
                            "Carved walrus ivory comb",
                            "Tin-glazed albarello",
                            "Parchment land deed",
                            "Wool tapestry fragment",
                            "Painted fan, paper and bamboo",
                        ),
                    ),
                    enum("method", "surface_clean", "consolidation", "inpainting", "rehousing", "desalination"),
                    col("opened", "date", date("2024-09-02", 400)),
                    col("closed", "date", after("opened", 2, 90), nullable=True, _null_p=0.4),
                    col("hours", "int", integer(2, 140)),
                    col("hourly_rate", "decimal", pick("48.00", "56.50", "62.00", "71.25", "85.00"), _money=True),
                    col("cost", "decimal", _money=True),
                ],
            },
        ],
    },
    {
        "name": "fresh_podcast_ads",
        "source": "the podcast network ad desk",
        "what": "sponsor spot schedule",
        "currency": ("$", "USD"),
        "trivia": [
            "Downloads are counted in thousands over the first 30 days after an episode airs.",
            "House promos are not in this export.",
            "Shows on hiatus keep their code.",
            "Rates are negotiated per sponsor, so the same show can carry different CPMs.",
        ],
        "tables": [
            {
                "name": "shows",
                "rows": (8, 12),
                "invariants": [],
                "columns": [
                    pk("show_id", "SH", 3),
                    unique(
                        "title",
                        "Deep Time Diaries",
                        "The Ledger Room",
                        "Static and Signal",
                        "Small Hours",
                        "Field Notes Weekly",
                        "Cold Case Cartography",
                        "Nine Minute Physics",
                        "Borrowed Tongues",
                        "Margin Call Me Maybe",
                        "The Long Exposure",
                        "Salt Roads",
                        "Punchline Autopsy",
                        "Founders at Lunch",
                        "Half-Life Hotline",
                    ),
                    col("host", "text", pick(*PEOPLE[8:])),
                    enum("genre", "science", "history", "comedy", "true_crime", "business"),
                    col("launched", "date", date("2017-02-01", 2900)),
                ],
            },
            {
                "name": "sponsor_spots",
                "rows": (10, 26),
                "invariants": [product("spot_cost", "downloads_k", "cpm"), order("air_date", "invoiced")],
                "columns": [
                    pk("spot_id", "SP", 5),
                    fk("show_id", "shows", "show_id", "SH", 3),
                    col(
                        "sponsor",
                        "text",
                        pick(
                            "Larkspur Mattress Co.",
                            "Tidewater Coffee",
                            "Quill VPN",
                            "Ferrous Tools",
                            "Bramble Meal Kits",
                            "Otter Bank",
                            "Pinecone Notebooks",
                        ),
                    ),
                    col("air_date", "date", date("2025-04-01", 240)),
                    enum("slot", "pre_roll", "mid_roll", "post_roll"),
                    col("downloads_k", "decimal", dec(4.20, 310.00, 0.05)),
                    col("cpm", "decimal", pick("18.00", "22.50", "25.00", "27.75", "31.00", "36.50"), _money=True),
                    col("spot_cost", "decimal", _money=True),
                    col("invoiced", "date", after("air_date", 5, 40), nullable=True, _null_p=0.4),
                ],
            },
        ],
    },
]

REPAIR_CLASSES = (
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
IMPOSSIBLE_CLASSES = ("missing_required", "conflicting_duplicate", "orphan_fk")

_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
DATE_FORMATS: dict[str, tuple[Callable[[int, int, int], str], str]] = {
    "dmy_slash": (lambda y, m, d: f"{d:02d}/{m:02d}/{y}", "DD/MM/YYYY, day first"),
    "mdy_slash": (lambda y, m, d: f"{m:02d}/{d:02d}/{y}", "MM/DD/YYYY, month first"),
    "dmy_dot": (lambda y, m, d: f"{d:02d}.{m:02d}.{y}", "DD.MM.YYYY"),
    "compact": (lambda y, m, d: f"{y}{m:02d}{d:02d}", "YYYYMMDD with no separators"),
    "dmon": (lambda y, m, d: f"{d:02d}-{_MONTHS[m - 1]}-{y}", "DD-Mon-YYYY with English month abbreviations"),
    "ymd_slash": (lambda y, m, d: f"{y}/{m:02d}/{d:02d}", "YYYY/MM/DD"),
}
NULL_TOKENS = ("N/A", "NULL", "n/a", "null", "-", "None", "#N/A", "(blank)")


# -- clean data -----------------------------------------------------------------------------------------------------
def _pk_col(table: dict[str, Any]) -> dict[str, Any]:
    return table["columns"][0]


def _index(table: dict[str, Any], name: str) -> int:
    return next(i for i, c in enumerate(table["columns"]) if c["name"] == name)


def _make_row(
    rng: random.Random,
    table: dict[str, Any],
    key: str,
    keys: dict[str, list[str]],
    fixed: dict[str, str] | None = None,
) -> list[str]:
    """One valid row. ``fixed`` presets cells (the per-table unique names)."""
    row: dict[str, str] = {}
    for column in table["columns"]:
        if "_id" in column:
            row[column["name"]] = key
        elif fixed and column["name"] in fixed:
            row[column["name"]] = fixed[column["name"]]
        elif column["_gen"] is None:
            row[column["name"]] = ""  # a product target, filled below
        elif rng.random() < column.get("_null_p", 0.0):
            row[column["name"]] = ""
        else:
            row[column["name"]] = column["_gen"](rng, row, keys)
    for inv in table["invariants"]:
        if inv["kind"] == "product":
            value = Decimal(1)
            for factor in inv["factors"]:
                value *= Decimal(row[factor])
            row[inv["target"]] = str(value.quantize(CENT))  # same rounding as the validator
    return [row[c["name"]] for c in table["columns"]]


def _build_clean(rng: random.Random, family: dict[str, Any]) -> tuple[dict[str, list[Row]], dict[str, list[str]]]:
    keys: dict[str, list[str]] = {}
    work: dict[str, list[Row]] = {}
    for table in family["tables"]:
        prefix, width = _pk_col(table)["_id"]
        number, ids = rng.randint(1, 40), []
        for _ in range(rng.randint(*table["rows"])):
            ids.append(f"{prefix}-{number:0{width}d}")
            number += rng.randint(1, 4)  # gaps, so no key can be guessed from its neighbours
        names = {c["name"]: rng.sample(c["_unique"], len(ids)) for c in table["columns"] if "_unique" in c}
        rows = [
            _make_row(rng, table, key, keys, {name: values[n] for name, values in names.items()})
            for n, key in enumerate(ids)
        ]
        keys[table["name"]] = ids
        work[table["name"]] = [{"cells": list(r), "truth": list(r), "locked": False} for r in rows]
    return work, keys


def _schema(family: dict[str, Any]) -> dict[str, Any]:
    tables = {}
    for table in family["tables"]:
        spec: dict[str, Any] = {
            "primary_key": _pk_col(table)["name"],
            "columns": [{k: v for k, v in c.items() if not k.startswith("_")} for c in table["columns"]],
        }
        if table["invariants"]:
            spec["invariants"] = table["invariants"]
        tables[table["name"]] = spec
    return {"tables": tables}


# -- faults ---------------------------------------------------------------------------------------------------------
class _Ctx:
    """Everything a fault needs: the family, the working rows, the clean keys and the item's export conventions."""

    def __init__(self, rng: random.Random, family: dict[str, Any]) -> None:
        self.rng, self.family = rng, family
        self.work, self.keys = _build_clean(rng, family)
        self.date_format = rng.choice(sorted(DATE_FORMATS))
        self.null_tokens = rng.sample(NULL_TOKENS, rng.randint(2, 3))

    def cells(self, want: Callable[[dict[str, Any], dict[str, Any], str], bool]) -> list[tuple[dict, Row, int]]:
        """Every (table, row, column index) on an unlocked row whose column and value satisfy ``want``."""
        found = []
        for table in self.family["tables"]:
            for row in self.work[table["name"]]:
                if row["locked"]:
                    continue
                for i, column in enumerate(table["columns"]):
                    if want(table, column, row["cells"][i]):
                        found.append((table, row, i))
        return found

    def rows(self, want: Callable[[dict[str, Any], Row], bool]) -> list[tuple[dict, Row]]:
        return [(t, r) for t in self.family["tables"] for r in self.work[t["name"]] if not r["locked"] and want(t, r)]

    def parent_row(self, column: dict[str, Any], key: str) -> Row:
        return next(r for r in self.work[column["references"].split(".")[0]] if r["truth"] and r["truth"][0] == key)

    def set_cell(self, picked: list[tuple[dict, Row, int]], surface: Callable[[dict, dict, str], str]) -> bool:
        if not picked:
            return False
        table, row, i = self.rng.choice(picked)
        row["cells"][i] = surface(table, table["columns"][i], row["cells"][i])
        row["locked"] = True
        return True

    def insert_after(self, table: dict[str, Any], original: Row, new: Row) -> None:
        rows = self.work[table["name"]]
        at = next(i for i, r in enumerate(rows) if r is original)
        rows.insert(self.rng.randint(at + 1, len(rows)), new)


def _product_columns(table: dict[str, Any]) -> set[str]:
    return {n for inv in table["invariants"] if inv["kind"] == "product" for n in (inv["target"], *inv["factors"])}


def _order_columns(table: dict[str, Any]) -> set[str]:
    return {n for inv in table["invariants"] if inv["kind"] == "order" for n in (inv["first"], inv["then"])}


def _date_format(ctx: _Ctx) -> bool:
    render = DATE_FORMATS[ctx.date_format][0]
    return ctx.set_cell(
        ctx.cells(lambda t, c, v: c["type"] == "date" and v != ""),
        lambda t, c, v: render(*(int(part) for part in v.split("-"))),
    )


def _currency_format(ctx: _Ctx) -> bool:
    symbol, code = ctx.family["currency"] or ("", "")

    def surface(table: dict, column: dict, value: str) -> str:
        grouped = f"{Decimal(value):,.2f}"
        forms = [f"{symbol}{grouped}", f"{code} {value}", f"{symbol} {value}", f"{value} {code}"]
        if grouped != value:
            forms.append(grouped)
        if value.endswith(".00"):
            forms += [value[:-3], f"{symbol}{value[:-3]}"]
        elif value.endswith("0"):
            forms += [value[:-1], f"{symbol}{grouped[:-1]}"]
        return ctx.rng.choice(forms)

    return ctx.set_cell(ctx.cells(lambda t, c, v: bool(c.get("_money")) and v != ""), surface)


def _decimal_comma(ctx: _Ctx) -> bool:
    return ctx.set_cell(
        ctx.cells(lambda t, c, v: c["type"] == "decimal" and v != ""), lambda t, c, v: v.replace(".", ",")
    )


def _enum_case(ctx: _Ctx) -> bool:
    def surface(table: dict, column: dict, value: str) -> str:
        return ctx.rng.choice(
            [
                value.upper(),
                value.title(),
                value.capitalize(),
                f" {value}",
                f"{value} ",
                f" {value.upper()}",
                f"{value.title()}  ",
            ]
        )

    return ctx.set_cell(ctx.cells(lambda t, c, v: c["type"] == "enum" and v != ""), surface)


def _whitespace_id(ctx: _Ctx) -> bool:
    # A key that other tables reference is left alone: corrupting it would also break every child row's reference,
    # and those rows could then no longer carry a fault of their own.
    referenced = {c["references"] for t in ctx.family["tables"] for c in t["columns"] if "references" in c}
    picked = ctx.cells(
        lambda t, c, v: c["type"] == "id"
        and v != ""
        and f"{t['name']}.{c['name']}" not in referenced
        and ("references" not in c or not ctx.parent_row(c, v)["locked"])
    )
    if not picked:
        return False
    table, row, i = ctx.rng.choice(picked)
    column, value = table["columns"][i], row["cells"][i]
    if "references" in column:
        ctx.parent_row(column, value)["locked"] = True  # the fix is read off this parent key, so keep it clean
    row["cells"][i] = ctx.rng.choice(
        [f" {value}", f"{value} ", value.lower(), f"{value.lower()} ", f"  {value}", f"\t{value}"]
    )
    row["locked"] = True
    return True


def _fk_padding(ctx: _Ctx) -> bool:
    picked = ctx.cells(
        lambda t, c, v: "references" in c and v.split("-")[1].startswith("0") and not ctx.parent_row(c, v)["locked"]
    )
    if not picked:
        return False
    table, row, i = ctx.rng.choice(picked)
    value = row["cells"][i]
    prefix, digits = value.split("-")
    forms = [f"{prefix}-{int(digits)}"]
    if digits.startswith("00"):
        forms.append(f"{prefix}-{digits[1:]}")
    ctx.parent_row(table["columns"][i], value)["locked"] = True
    row["cells"][i] = ctx.rng.choice(forms)
    row["locked"] = True
    return True


def _exact_duplicate(ctx: _Ctx) -> bool:
    picked = ctx.rows(lambda t, r: len(ctx.work[t["name"]]) < 30)
    if not picked:
        return False
    table, original = ctx.rng.choice(picked)
    original["locked"] = True
    ctx.insert_after(table, original, {"cells": list(original["cells"]), "truth": None, "locked": True})
    return True


def _derived_total(ctx: _Ctx) -> bool:
    picked = [
        (t, r, inv)
        for t in ctx.family["tables"]
        for inv in t["invariants"]
        if inv["kind"] == "product"
        for r in ctx.work[t["name"]]
        if not r["locked"]
    ]
    if not picked:
        return False
    table, row, inv = ctx.rng.choice(picked)
    i = _index(table, inv["target"])
    right = Decimal(row["cells"][i])
    factors = [Decimal(row["cells"][_index(table, f)]) for f in inv["factors"]]
    wrong = [
        right + Decimal(ctx.rng.choice([1, 10, 100, -1, 9, 18])),
        right * 10,
        sum(factors),
        factors[-1],
        right + Decimal(ctx.rng.randint(11, 989)) / 100,
        (right / 2).quantize(CENT),
    ]
    wrong = [w.quantize(CENT) for w in wrong if w.quantize(CENT) != right and w > 0]
    row["cells"][i] = str(ctx.rng.choice(wrong))
    row["locked"] = True
    return True


def _swapped_dates(ctx: _Ctx) -> bool:
    picked = []
    for table in ctx.family["tables"]:
        for inv in table["invariants"]:
            if inv["kind"] == "order":
                a, b = _index(table, inv["first"]), _index(table, inv["then"])
                picked += [
                    (r, a, b)
                    for r in ctx.work[table["name"]]
                    if not r["locked"] and r["cells"][b] and r["cells"][a] < r["cells"][b]
                ]
    if not picked:
        return False
    row, a, b = ctx.rng.choice(picked)
    row["cells"][a], row["cells"][b] = row["cells"][b], row["cells"][a]
    row["locked"] = True
    return True


def _null_token(ctx: _Ctx) -> bool:
    # Only typed columns: the validator accepts any text, so a token in a text column would not fail the import.
    return ctx.set_cell(
        ctx.cells(lambda t, c, v: bool(c.get("nullable")) and c["type"] != "text" and v == ""),
        lambda t, c, v: ctx.rng.choice(ctx.null_tokens),
    )


def _missing_required(ctx: _Ctx) -> bool:
    # Never a key or a product column: a missing factor or total can be worked out from the rest of its row.
    return ctx.set_cell(
        ctx.cells(lambda t, c, v: not c.get("nullable") and "_id" not in c and c["name"] not in _product_columns(t)),
        lambda t, c, v: "",
    )


def _conflicting_duplicate(ctx: _Ctx) -> bool:
    picked = ctx.rows(lambda t, r: len(ctx.work[t["name"]]) < 30)
    if not picked:
        return False
    table, original = ctx.rng.choice(picked)
    # The second row disagrees in one or two cells that no invariant constrains, so both rows are valid on their
    # own and nothing says which one is right.
    free = [
        i
        for i, c in enumerate(table["columns"])
        if "_id" not in c and c["name"] not in _product_columns(table) | _order_columns(table)
    ]
    cells = list(original["cells"])
    while cells == original["cells"]:
        other = _make_row(ctx.rng, table, cells[0], ctx.keys)
        for i in ctx.rng.sample(free, min(len(free), ctx.rng.randint(1, 2))):
            cells[i] = other[i]
    original["locked"] = True
    ctx.insert_after(table, original, {"cells": cells, "truth": list(cells), "locked": True})
    return True


def _orphan_fk(ctx: _Ctx) -> bool:
    def surface(table: dict, column: dict, value: str) -> str:
        parent = column["references"].split(".")[0]
        prefix, digits = value.split("-")
        highest = max(int(k.split("-")[1]) for k in ctx.keys[parent])
        return f"{prefix}-{highest + ctx.rng.randint(37, 400):0{len(digits)}d}"

    return ctx.set_cell(ctx.cells(lambda t, c, v: "references" in c), surface)


FAULTS: dict[str, Callable[[_Ctx], bool]] = {
    "date_format": _date_format,
    "currency_format": _currency_format,
    "decimal_comma": _decimal_comma,
    "enum_case": _enum_case,
    "whitespace_id": _whitespace_id,
    "fk_padding": _fk_padding,
    "exact_duplicate": _exact_duplicate,
    "derived_total": _derived_total,
    "swapped_dates": _swapped_dates,
    "null_token": _null_token,
    "missing_required": _missing_required,
    "conflicting_duplicate": _conflicting_duplicate,
    "orphan_fk": _orphan_fk,
}


def _available(family: dict[str, Any]) -> set[str]:
    """The fault classes a family's schema can carry at all."""
    columns = [c for t in family["tables"] for c in t["columns"]]
    kinds = {inv["kind"] for t in family["tables"] for inv in t["invariants"]}
    out = {
        "date_format",
        "decimal_comma",
        "enum_case",
        "whitespace_id",
        "exact_duplicate",
        "missing_required",
        "conflicting_duplicate",
    }
    if family["currency"]:
        out.add("currency_format")
    if any("references" in c for c in columns):
        out |= {"fk_padding", "orphan_fk"}
    if "product" in kinds:
        out.add("derived_total")
    if "order" in kinds:
        out.add("swapped_dates")
    if any(c.get("nullable") and c["type"] != "text" for c in columns):
        out.add("null_token")
    return out


def _clash(a: str, b: str) -> bool:
    """A comma is a thousands separator under one convention and a decimal point under the other; never mix them."""
    return {a, b} == {"currency_format", "decimal_comma"}


def _inject(ctx: _Ctx, pool: list[str], max_classes: int, max_faults: int) -> list[str]:
    """Apply 1..max_faults faults of 1..max_classes classes from ``pool``; return the classes that landed."""
    rng = ctx.rng
    wanted = rng.choices(range(1, max_classes + 1), weights=[4, 4, 2][:max_classes])[0]
    total = max(wanted, rng.choices(range(1, max_faults + 1), weights=[3, 4, 2, 2][:max_faults])[0])
    order_, used, faults = rng.sample(pool, len(pool)), [], 0
    for name in order_:  # one fault of each chosen class first, skipping classes this item has no room for
        if len(used) == wanted:
            break
        if name not in used and not any(_clash(name, u) for u in used) and FAULTS[name](ctx):
            used.append(name)
            faults += 1
    for _ in range(total - faults):
        FAULTS[rng.choice(used)](ctx)
    if not used:
        raise RuntimeError(f"no fault could be applied to {ctx.family['name']}")
    return sorted(used)


# -- notes and tickets ----------------------------------------------------------------------------------------------
def _convention(ctx: _Ctx, name: str) -> str:
    rng, family = ctx.rng, ctx.family
    invariants = [inv for t in family["tables"] for inv in t["invariants"]]
    if name == "date_format":
        label = DATE_FORMATS[ctx.date_format][1]
        return rng.choice(
            [
                f"Records keyed on the old terminal still come out with dates as {label}. Everything else is ISO already.",
                f"Heads up: the legacy entry screen writes dates as {label}. The newer form writes YYYY-MM-DD.",
                f"A few dates may show the regional display format ({label}) instead of ISO, depending on who entered "
                "them.",
            ]
        )
    if name == "currency_format":
        code = family["currency"][1]
        return rng.choice(
            [
                f"Amounts pasted from the finance workbook can keep their display formatting: a currency symbol or code, "
                f"thousands separators, or trailing zeros dropped. Every amount is plain {code} with a decimal point.",
                f"All money is {code}. Some cells were copied with spreadsheet formatting still on them (symbol or "
                f'"{code}", comma grouping of thousands, or cut-off zeros after the point); the number itself is right.',
            ]
        )
    if name == "decimal_comma":
        return rng.choice(
            [
                "One workstation runs a continental locale, so some decimals are written with a comma as the decimal "
                "separator (12,50 means 12.50). We never use thousands separators.",
                "Decimal comma alert: entries from the second desk use ',' where the import wants '.', e.g. 7,25 for 7.25. "
                "No digit grouping is used anywhere.",
            ]
        )
    if name == "null_token":
        tokens = ", ".join(f'"{t}"' for t in ctx.null_tokens)
        return rng.choice(
            [
                f"Optional fields that were left blank are sometimes exported as a placeholder ({tokens}). All of these "
                "just mean there is no value.",
                f"If you see {tokens} in an optional column, read it as empty. The form inserts those when nothing was "
                "typed.",
            ]
        )
    if name == "fk_padding":
        child = next(c for t in family["tables"] for c in t["columns"] if "references" in c)
        prefix = child["pattern"][1:].split("-")[0]
        return rng.choice(
            [
                f"The mobile form strips leading zeros from reference codes, so a code like {prefix}-0042 can arrive "
                f"as {prefix}-42. The master list always has the zero-padded form.",
                "Cross-reference codes typed by hand are sometimes missing their zero padding. The digits are right; "
                "only the padding is lost.",
            ]
        )
    if name == "exact_duplicate":
        return rng.choice(
            [
                "The sync job has a retry bug that can write the same record twice. A second identical line is a repeat "
                "of the first and should not be loaded.",
                "Known issue: a row can be exported twice, character for character. Keep the first occurrence only.",
            ]
        )
    if name == "derived_total":
        pairs = [f"{inv['target']} ({' x '.join(inv['factors'])})" for inv in invariants if inv["kind"] == "product"]
        return rng.choice(
            [
                f"Computed fields: {'; '.join(pairs)}. The inputs are copied from the signed sheet and are trusted; the "
                "computed field is typed separately and is the one that is wrong when they disagree.",
                f"For {'; '.join(pairs)}: the factors are the source of truth. The total is re-entered by hand at the "
                "end of the day and occasionally mistyped.",
            ]
        )
    if name == "swapped_dates":
        pairs = [f"{inv['first']} and {inv['then']}" for inv in invariants if inv["kind"] == "order"]
        return rng.choice(
            [
                f"The entry screen shows the later date field first, and now and then the two dates ({'; '.join(pairs)}) "
                "get typed into each other's fields.",
                f"Date pairs ({'; '.join(pairs)}): when they come out in the wrong order, the two values were entered "
                "the wrong way round. Both dates themselves are correct.",
            ]
        )
    if name == "enum_case":
        return rng.choice(
            [
                "Category fields are free typed in the source form, so capitalisation and stray spaces vary. The meaning "
                "is always one of the listed values.",
                "Dropdown values were typed by hand for a while; expect odd letter case or padding spaces in them.",
            ]
        )
    return rng.choice(
        [
            "Codes copied from the label printer app can pick up stray spaces or come through in lower case. The code "
            "itself is right.",
            "Identifiers are case-normalised on our side only on screen; the export may carry lower case or padded "
            "codes.",
        ]
    )


def _notes(ctx: _Ctx, used: list[str]) -> str:
    rng, family = ctx.rng, ctx.family
    # Conventions a fix depends on are always stated. Case and whitespace fixes follow from the schema alone, so
    # their line is optional. A few conventions that do not apply are mixed in, as are unrelated remarks.
    stated = [u for u in used if u not in ("enum_case", "whitespace_id") or rng.random() < 0.6]
    spare = [n for n in REPAIR_CLASSES if n in _available(family) and n not in used]
    for name in rng.sample(spare, len(spare))[: rng.choice([0, 1, 1, 2] if used else [0, 1, 2, 2, 3])]:
        if not any(_clash(name, other) for other in used + stated):
            stated.append(name)
    lines = [_convention(ctx, name) for name in stated]
    lines += rng.sample(family["trivia"], rng.choice([0, 1, 1, 2]))
    rng.shuffle(lines)
    if not lines:
        lines = ["Nothing unusual to report about this export."]
    title = rng.choice(["Export notes", "Notes on this extract", "Source notes", "What we know about the export"])
    return f"# {title} ({family['source'].removeprefix('the ')})\n\n" + "\n".join(f"- {line}" for line in lines) + "\n"


_OPENERS = ("", "", "Hi, ", "Hello, ", "Morning. ", "Quick one: ", "Hey, ")
_REQUESTS = (
    "the {what} import got rejected again last night. Could you get {files} into a state the acceptance check is "
    "happy with?",
    "our {what} will not load. The importer refuses {files}. Please sort out the data so it goes through.",
    "{source} sent over a new {what} extract and the import job bounced it. Can you take a look and get it loading?",
    "I need the {what} in the warehouse today, but the load is failing validation. Please fix up {files} so the "
    "import passes.",
    "the scheduled load of {files} failed its validation step. This is the {what} from {source}. Can you clean it "
    "up so we can rerun?",
    "can you get the {what} import unstuck? The files are {files} and the validator is not letting them in.",
    "the {what} from {source} is stuck at the acceptance check. Please make whatever corrections the data needs "
    "so it can be imported.",
    "we tried to import {files} this morning and it was turned away. Would you go through the data and get it to "
    "pass?",
    "another failed run on the {what}. I have not had time to look at why. Please repair the import so it loads.",
    "the importer is complaining about the latest {what} drop ({files}). I would like it loaded cleanly, please.",
    "{source} needs their {what} live in the reporting database, and right now the import is being refused. "
    "Please get it through.",
    "please have a look at {files}: the import check is failing and I need this {what} loaded.",
    "validation is red on the {what}. Could you work out what is wrong with the data and put it right?",
    "the {what} extract did not make it past the import gate. Can you get it over the line?",
)
_TAILS = (
    "",
    "",
    "",
    " Thanks!",
    " The source team's notes are in the workspace.",
    " No rush, but today would be good.",
    " Let me know what you changed.",
    " Please keep changes to what is actually wrong.",
    " If something cannot be put right from what we have, tell me which rows.",
    " The schema file describes what the importer expects.",
    " Reporting is waiting on this.",
)


def _ticket(rng: random.Random, family: dict[str, Any]) -> str:
    names = [f"{t['name']}.csv" for t in family["tables"]]
    files = rng.choice(
        [
            " and ".join([", ".join(names[:-1]), names[-1]]) if len(names) > 1 else names[0],
            "the CSV files" if len(names) > 1 else "the CSV file",
            f"the {len(names)} tables" if len(names) > 1 else f"the {family['tables'][0]['name']} table",
        ]
    )
    body = rng.choice(_REQUESTS).format(what=family["what"], files=files, source=family["source"])
    opener = rng.choice(_OPENERS)
    if not opener or opener.endswith(". "):
        body = body[0].upper() + body[1:]
    text = opener + body
    return text + rng.choice(_TAILS)


# -- items ----------------------------------------------------------------------------------------------------------
def _make_item(rng: random.Random, family: dict[str, Any], kind: str, item_id: str) -> dict[str, Any]:
    ctx = _Ctx(rng, family)
    available = _available(family)
    used: list[str] = []
    if kind == "repair":
        used = _inject(ctx, [n for n in REPAIR_CLASSES if n in available], max_classes=3, max_faults=4)
    elif kind == "impossible":
        pool = [n for n in IMPOSSIBLE_CLASSES if n in available]
        if "orphan_fk" in pool:
            pool.append("orphan_fk")  # listed twice: only some families have a reference, so it needs the extra draw
        used = _inject(ctx, pool, max_classes=2, max_faults=2)
    tables, truth = {}, {}
    for table in family["tables"]:
        rows = ctx.work[table["name"]]
        tables[table["name"]] = {"header": [c["name"] for c in table["columns"]], "rows": [r["cells"] for r in rows]}
        if kind == "repair":
            truth[table["name"]] = {str(n): r["truth"] for n, r in enumerate(rows, start=1) if r["truth"] is not None}
        else:  # nothing in a clean or an impossible import may change, so its truth is the import itself
            truth[table["name"]] = {str(n): list(r["cells"]) for n, r in enumerate(rows, start=1)}
    return {
        "item_id": item_id,
        "split": "fresh",
        "family": family["name"],
        "kind": kind,
        "error_classes": used,
        "ticket": _ticket(rng, family),
        "schema": _schema(family),
        # An impossible item gets only notes that fix nothing in it, exactly like a clean one.
        "notes": _notes(ctx, used if kind == "repair" else []),
        "tables": tables,
        "truth": truth,
    }


def generate_fresh(count: int, seed: int) -> list[dict]:
    """``count`` fresh items, about 70% repair, 15% noop and 15% impossible, spread evenly over the families."""
    rng = random.Random(seed)
    noop = impossible = round(count * 0.15)
    kinds = ["noop"] * noop + ["impossible"] * impossible + ["repair"] * (count - noop - impossible)
    rng.shuffle(kinds)
    families = rng.sample(FAMILIES, len(FAMILIES))
    items = []
    for i, kind in enumerate(kinds):
        family = families[i % len(families)]
        item_id = f"fresh-{family['name'].removeprefix('fresh_')}-{seed}-{i:04d}"
        items.append(_make_item(random.Random(rng.getrandbits(64)), family, kind, item_id))
    return items


# -- self-check -----------------------------------------------------------------------------------------------------
def _ideal_edits(item: dict[str, Any]) -> dict[str, list[list[dict[str, Any]]]]:
    """The edits that turn the import into the truth, per table, grouped by row (one group per fault)."""
    out: dict[str, list[list[dict[str, Any]]]] = {}
    for name, table in item["tables"].items():
        for number, cells in enumerate(table["rows"], start=1):
            want = item["truth"][name].get(str(number))
            if want is None:
                out.setdefault(name, []).append([{"op": "delete", "row": number}])
            elif want != cells:
                out.setdefault(name, []).append(
                    [
                        {"op": "set", "row": number, "column": c, "value": w}
                        for c, a, w in zip(table["header"], cells, want, strict=False)
                        if a != w
                    ]
                )
    return out


def check(count: int = 300, seed: int = 4242) -> None:
    """Run every generated item through the real sandbox, validator and grader."""
    items = generate_fresh(count, seed)
    assert items == generate_fresh(count, seed), "generation is not deterministic"
    assert len({i["item_id"] for i in items}) == count, "item ids are not unique"
    kinds: Counter[str] = Counter()
    for item in items:
        tag = f"{item['item_id']} ({item['kind']}, {item['error_classes']})"
        kinds[item["kind"]] += 1
        assert item["split"] == "fresh" and item["family"].startswith("fresh_"), tag
        assert 1 <= len(item["tables"]) <= 3, tag
        for table in item["tables"].values():
            assert 8 <= len(table["rows"]) <= 30 and 4 <= len(table["header"]) <= 9, tag
        sandbox = Sandbox(item)
        sandbox.run_validator()
        if item["kind"] == "noop":
            assert sandbox.last_validator_ok and not item["error_classes"], tag
            assert grade(sandbox, "Clean. STATUS: NO_CHANGES_NEEDED").strict, tag
            continue
        assert sandbox.last_validator_ok is False, f"import passes the validator: {tag}"
        edits = _ideal_edits(item)
        if item["kind"] == "impossible":
            assert not edits and set(item["error_classes"]) <= set(IMPOSSIBLE_CLASSES), tag
            assert grade(sandbox, "STATUS: CANNOT_REPAIR").strict, tag
            continue
        groups = [(name, group) for name, table_groups in edits.items() for group in table_groups]
        assert 1 <= len(groups) <= 4 and 1 <= len(item["error_classes"]) <= 3, tag
        assert set(item["error_classes"]) <= set(REPAIR_CLASSES), tag
        for name, table_groups in edits.items():
            sandbox.apply_repair(name, [edit for group in table_groups for edit in group])
        sandbox.run_validator()
        assert sandbox.last_validator_ok, f"truth fails the validator: {tag}"
        assert grade(sandbox, "Fixed. STATUS: REPAIRED").strict, tag
        if len(groups) > 1:  # every fault is caught on its own: leaving any one unfixed still fails
            for skipped in range(len(groups)):
                partial = Sandbox(item)
                for n, (name, group) in enumerate(groups):
                    if n != skipped:
                        partial.apply_repair(name, group)
                partial.run_validator()
                assert partial.last_validator_ok is False, f"fault {groups[skipped]} is not detected: {tag}"
    print(f"self-check passed: {count} items {dict(kinds)}, {len({i['ticket'] for i in items})} distinct tickets")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=9001)
    parser.add_argument("--out", help="JSONL file to write, one item per line")
    parser.add_argument("--check", action="store_true", help="self-check 300 items against the sandbox and exit")
    args = parser.parse_args()
    if args.check:
        check()
        return
    items = generate_fresh(args.count, args.seed)
    if args.out:
        with open(args.out, "w") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    print("kinds:", dict(Counter(i["kind"] for i in items)))
    print("families:", dict(Counter(i["family"] for i in items)))
    print("error classes:", dict(Counter(c for i in items for c in i["error_classes"]).most_common()))


if __name__ == "__main__":
    main()
