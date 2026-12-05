"""Seed database from the generated CSV dataset in DATA_DIR (auto-generates dataset if absent)."""
import datetime as dt

from . import dataset
from . import config as C
from .db import Base, Branch, Event, Inventory, Product, Sale, SessionLocal, Supplier, User, engine
from .security import hash_password

USERS = [
    ("karthika", "Karthika", "manager", None),
    ("ravi", "Ravi", "staff", "Delhi"),
    ("meera", "Meera", "finance", None),
]


def _ensure_recent_dataset():
    """Ensure CSV files exist and sales history reaches today for forecasting windows."""
    if not dataset.dataset_exists():
        dataset.generate_all()
        return
    sales = dataset.read_csv(C.DATA_DIR / "sales_history.csv")
    if not sales or max(r["date"] for r in sales) != dt.date.today().isoformat():
        dataset.generate_all()


def load_from_dataset(db, password="demo123", reset_operational=False):
    _ensure_recent_dataset()
    if not db.query(User).count():
        for u, n, r, b in USERS:
            db.add(User(username=u, name=n, role=r, branch=b, password_hash=hash_password(password)))

    if reset_operational:
        db.query(Sale).delete()
        db.query(Inventory).delete()
        db.query(Event).delete()
        db.query(Product).delete()
        db.query(Branch).delete()
        db.query(Supplier).delete()

    if not db.query(Branch).count():
        for row in dataset.read_csv(C.DATA_DIR / "branches.csv"):
            db.add(Branch(
                name=row["name"],
                region=row["region"],
                tier=row["tier"],
                capacity_units=int(row["capacity_units"]),
                avg_daily_footfall=int(row["avg_daily_footfall"]),
            ))

    if not db.query(Supplier).count():
        for row in dataset.read_csv(C.DATA_DIR / "suppliers.csv"):
            db.add(Supplier(
                id=row["id"],
                name=row["name"],
                category=row["category"],
                lead_time_days=int(row["lead_time_days"]),
                festival_lead_time_days=int(row["festival_lead_time_days"]),
                moq=int(row["moq"]),
                reliability_pct=float(row["reliability_pct"]),
            ))

    if not db.query(Product).count():
        for row in dataset.read_csv(C.DATA_DIR / "products.csv"):
            db.add(Product(
                name=row["name"],
                category=row["category"],
                supplier_id=row["supplier_id"],
                unit_cost=float(row["unit_cost"]),
                mrp=float(row["mrp"]),
                moq=int(row["moq"]),
                lead_time_days=int(row["lead_time_days"]),
            ))

    if not db.query(Inventory).count():
        for row in dataset.read_csv(C.DATA_DIR / "inventory_snapshot.csv"):
            db.add(Inventory(
                branch=row["branch"],
                product=row["product"],
                stock=int(row["stock"]),
                pending=int(row["pending"]),
            ))

    if not db.query(Sale).count():
        sale_objs = [
            Sale(
                date=dt.date.fromisoformat(row["date"]),
                branch=row["branch"],
                product=row["product"],
                units=int(row["units"]),
                unit_price=float(row["unit_price"]),
                promo_flag=bool(int(row["promo_flag"])),
                holiday_flag=bool(int(row["holiday_flag"])),
                stockout_flag=bool(int(row["stockout_flag"])),
            )
            for row in dataset.read_csv(C.DATA_DIR / "sales_history.csv")
        ]
        db.bulk_save_objects(sale_objs)

    if not db.query(Event).count():
        for row in dataset.read_csv(C.DATA_DIR / "events.csv"):
            db.add(Event(
                branch=row["branch"],
                product=row["product"],
                name=row["name"],
                uplift_pct=float(row["uplift_pct"]),
                created_by=row["created_by"],
            ))
    db.commit()


def seed(db, password="demo123"):
    if db.query(User).count():
        return
    load_from_dataset(db, password=password)


def reset_and_seed():
    dataset.generate_all()
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        seed(db)


if __name__ == "__main__":
    reset_and_seed()
    print("Database reset and seeded from dataset. Users: karthika / ravi / meera, password demo123")
