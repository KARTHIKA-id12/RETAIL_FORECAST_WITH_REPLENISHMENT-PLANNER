"""Reproducible retail dataset generator and CSV ingestion helpers.

Generates a multi-table dataset in DATA_DIR:
  - branches.csv
  - suppliers.csv
  - products.csv
  - inventory_snapshot.csv
  - events.csv
  - sales_history.csv (390 days x 4 branches x 6 products = 9,360 daily records)
"""
import csv
import datetime as dt
import io
import math
import random
from pathlib import Path

from . import config as C

WK = [0.10, 0.11, 0.12, 0.13, 0.15, 0.20, 0.19]  # Mon..Sun share of weekly demand

BRANCH_META = [
    {"name": "Bengaluru", "region": "South", "tier": "Flagship", "capacity_units": 3500, "avg_daily_footfall": 720},
    {"name": "Chennai", "region": "South", "tier": "Metro", "capacity_units": 2800, "avg_daily_footfall": 540},
    {"name": "Hyderabad", "region": "South", "tier": "Metro", "capacity_units": 2600, "avg_daily_footfall": 490},
    {"name": "Delhi", "region": "North", "tier": "Flagship", "capacity_units": 3800, "avg_daily_footfall": 810},
]

SUPPLIER_META = [
    {"id": "SUP-TECH-01", "name": "Apex Audio & Wearables Ltd", "category": "Electronics",
     "lead_time_days": 7, "festival_lead_time_days": 12, "moq": 50, "reliability_pct": 96.4},
    {"id": "SUP-GEAR-02", "name": "Stride & Carry Industries", "category": "Lifestyle",
     "lead_time_days": 7, "festival_lead_time_days": 11, "moq": 50, "reliability_pct": 94.8},
]

PRODUCT_META = [
    {"name": "Headphones", "category": "Audio", "supplier_id": "SUP-TECH-01", "unit_cost": 1800, "mrp": 2999, "moq": 50, "lead_time_days": 7},
    {"name": "Sneakers", "category": "Footwear", "supplier_id": "SUP-GEAR-02", "unit_cost": 2400, "mrp": 3999, "moq": 50, "lead_time_days": 7},
    {"name": "Smartwatch", "category": "Wearables", "supplier_id": "SUP-TECH-01", "unit_cost": 3200, "mrp": 5499, "moq": 50, "lead_time_days": 7},
    {"name": "Backpack", "category": "Accessories", "supplier_id": "SUP-GEAR-02", "unit_cost": 900, "mrp": 1599, "moq": 50, "lead_time_days": 7},
    {"name": "Powerbank", "category": "Electronics", "supplier_id": "SUP-TECH-01", "unit_cost": 750, "mrp": 1399, "moq": 50, "lead_time_days": 7},
    {"name": "Earbuds", "category": "Audio", "supplier_id": "SUP-TECH-01", "unit_cost": 1200, "mrp": 2199, "moq": 50, "lead_time_days": 7},
]

# Weekly baseline demand per branch [Bengaluru, Chennai, Hyderabad, Delhi]
WEEKLY = {
    "Headphones": [200, 190, 150, 276],
    "Sneakers":   [140, 120, 110, 150],
    "Smartwatch": [80, 90, 60, 120],
    "Backpack":   [100, 110, 95, 100],
    "Powerbank":  [160, 130, 145, 190],
    "Earbuds":    [210, 175, 140, 230],
}

# Current snapshot: (on_hand_stock, inbound_pending) per branch
STOCK = {
    "Headphones": [(500, 0), (180, 60), (120, 0), (50, 0)],
    "Sneakers":   [(90, 0), (260, 0), (70, 80), (200, 0)],
    "Smartwatch": [(60, 0), (40, 0), (55, 0), (30, 0)],
    "Backpack":   [(150, 0), (140, 0), (130, 0), (120, 0)],
    "Powerbank":  [(340, 0), (145, 0), (160, 0), (75, 50)],
    "Earbuds":    [(290, 0), (95, 0), (155, 0), (180, 0)],
}

INITIAL_EVENTS = [
    {"branch": "Delhi", "product": "Headphones", "name": "Festival sale this weekend", "uplift_pct": 45.0, "created_by": "seed"},
    {"branch": "Hyderabad", "product": "Smartwatch", "name": "Tech Expo campus drive", "uplift_pct": 25.0, "created_by": "seed"},
]

REQUIRED_FILES = [
    "branches.csv",
    "suppliers.csv",
    "products.csv",
    "inventory_snapshot.csv",
    "events.csv",
    "sales_history.csv",
]


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def dataset_exists(data_dir: Path | None = None) -> bool:
    d = Path(data_dir or C.DATA_DIR)
    return all((d / name).exists() for name in REQUIRED_FILES)


def generate_all(data_dir: Path | None = None, days_back: int = 389, seed_val: int = 42,
                 ref_date: dt.date | None = None) -> dict:
    """Generate the full multi-table retail dataset on disk and return summary counts."""
    d = Path(data_dir or C.DATA_DIR)
    d.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(seed_val)
    today = ref_date or dt.date.today()

    _write_csv(d / "branches.csv", list(BRANCH_META[0].keys()), BRANCH_META)
    _write_csv(d / "suppliers.csv", list(SUPPLIER_META[0].keys()), SUPPLIER_META)
    _write_csv(d / "products.csv", list(PRODUCT_META[0].keys()), PRODUCT_META)

    inv_rows = []
    for p, pairs in STOCK.items():
        for bi, b in enumerate(C.BRANCHES):
            inv_rows.append({"branch": b, "product": p, "stock": pairs[bi][0], "pending": pairs[bi][1]})
    _write_csv(d / "inventory_snapshot.csv", ["branch", "product", "stock", "pending"], inv_rows)

    _write_csv(d / "events.csv", ["branch", "product", "name", "uplift_pct", "created_by"], INITIAL_EVENTS)

    mrp_by_prod = {p["name"]: p["mrp"] for p in PRODUCT_META}
    sales_rows = []
    for p, weekly in WEEKLY.items():
        mrp = mrp_by_prod[p]
        for bi, b in enumerate(C.BRANCHES):
            for offset in range(-days_back, 1):
                date = today + dt.timedelta(days=offset)
                dow = date.weekday()
                # Smooth multi-month trend + annual seasonal wave + weekday pattern
                if offset < -300:
                    trend = 0.80
                else:
                    trend = 0.88 + 0.12 * ((offset + days_back) / days_back)
                annual_wave = 1.0 + 0.08 * math.sin(2 * math.pi * (date.timetuple().tm_yday / 365.0))
                promo = (dow in (5, 6) and (offset % 14 in (0, 6))) or (date.day in (1, 2, 15))
                holiday = (date.month == 10 and 18 <= date.day <= 24) or (date.month == 12 and 24 <= date.day <= 31)
                promo_lift = 1.18 if promo else 1.0
                holiday_lift = 1.25 if holiday else 1.0
                noise = rnd.uniform(0.93, 1.07)
                raw_units = weekly[bi] * WK[dow] * trend * annual_wave * promo_lift * holiday_lift * noise
                units = max(1, int(round(raw_units)))
                unit_price = round(mrp * (0.88 if promo else 1.0), 2)
                stockout = 1 if (b == "Delhi" and p == "Headphones" and offset >= -2) else 0
                sales_rows.append({
                    "date": date.isoformat(),
                    "branch": b,
                    "product": p,
                    "units": units,
                    "unit_price": unit_price,
                    "promo_flag": int(promo),
                    "holiday_flag": int(holiday),
                    "stockout_flag": stockout,
                    "revenue": round(units * unit_price, 2),
                })

    _write_csv(
        d / "sales_history.csv",
        ["date", "branch", "product", "units", "unit_price", "promo_flag", "holiday_flag", "stockout_flag", "revenue"],
        sales_rows,
    )
    return summary(d)


def summary(data_dir: Path | None = None) -> dict:
    d = Path(data_dir or C.DATA_DIR)
    if not dataset_exists(d):
        return {"ready": False, "data_dir": str(d), "files": {}}
    sales = read_csv(d / "sales_history.csv")
    dates = [r["date"] for r in sales]
    total_units = sum(int(r["units"]) for r in sales)
    total_rev = round(sum(float(r["revenue"]) for r in sales), 2)
    files = {}
    for name in REQUIRED_FILES:
        p = d / name
        files[name] = {"rows": len(read_csv(p)), "bytes": p.stat().st_size}
    return {
        "ready": True,
        "data_dir": str(d),
        "date_range": {"start": min(dates) if dates else None, "end": max(dates) if dates else None},
        "total_sales_rows": len(sales),
        "total_units_sold": total_units,
        "total_revenue": total_rev,
        "branches": len(read_csv(d / "branches.csv")),
        "products": len(read_csv(d / "products.csv")),
        "suppliers": len(read_csv(d / "suppliers.csv")),
        "files": files,
    }


def parse_sales_csv(
    csv_text: str,
    valid_branches: set[str],
    valid_products: set[str],
    default_prices: dict[str, float],
) -> list[dict]:
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    cols = set(reader.fieldnames or [])
    missing = {"date", "branch", "product", "units"} - cols
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")
    rows = []
    for idx, r in enumerate(reader, 1):
        try:
            d = dt.date.fromisoformat((r.get("date") or "").strip())
            b = (r.get("branch") or "").strip()
            p = (r.get("product") or "").strip()
            u = int((r.get("units") or "").strip())
        except Exception as e:
            raise ValueError(f"Row {idx} invalid format: {e}") from e
        if b not in valid_branches or p not in valid_products:
            raise ValueError(f"Row {idx} unknown branch '{b}' or product '{p}'")
        if u < 0:
            raise ValueError(f"Row {idx} units must be >= 0")
        price = float(r.get("unit_price") or default_prices.get(p, 0.0))
        promo = bool(int(r.get("promo_flag") or 0))
        holiday = bool(int(r.get("holiday_flag") or 0))
        stockout = bool(int(r.get("stockout_flag") or 0))
        rows.append({
            "date": d.isoformat(),
            "branch": b,
            "product": p,
            "units": u,
            "unit_price": round(price, 2),
            "promo_flag": int(promo),
            "holiday_flag": int(holiday),
            "stockout_flag": int(stockout),
            "revenue": round(u * price, 2),
        })
    if not rows:
        raise ValueError("CSV contains no data rows")
    return rows


def parse_inventory_csv(csv_text: str, valid_branches: set[str], valid_products: set[str]) -> list[dict]:
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    cols = set(reader.fieldnames or [])
    missing = {"branch", "product", "stock"} - cols
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")
    rows = []
    for idx, r in enumerate(reader, 1):
        b = (r.get("branch") or "").strip()
        p = (r.get("product") or "").strip()
        try:
            st = int((r.get("stock") or "").strip())
            pend = int((r.get("pending") or "0").strip())
        except Exception as e:
            raise ValueError(f"Row {idx} invalid integer: {e}") from e
        if b not in valid_branches or p not in valid_products:
            raise ValueError(f"Row {idx} unknown branch '{b}' or product '{p}'")
        if st < 0 or pend < 0:
            raise ValueError(f"Row {idx} stock and pending must be >= 0")
        rows.append({"branch": b, "product": p, "stock": st, "pending": pend})
    if not rows:
        raise ValueError("CSV contains no data rows")
    return rows
