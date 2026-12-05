"""Demo data: users, products, 60 days of sales (plus last year's window), stock and one local event."""
import datetime as dt
import random

from . import config as C
from .db import Base, Event, Inventory, Product, Sale, SessionLocal, User, engine
from .security import hash_password

WK = [.10, .11, .12, .13, .15, .20, .19]  # Mon..Sun share of weekly demand
WEEKLY = {  # base weekly demand before event uplift
    "Headphones": [200, 190, 150, 276], "Sneakers": [140, 120, 110, 150],
    "Smartwatch": [80, 90, 60, 120], "Backpack": [100, 110, 95, 100]}
STOCK = {  # (stock, pending) per branch in the order Bengaluru, Chennai, Hyderabad, Delhi
    "Headphones": [(500, 0), (180, 60), (120, 0), (50, 0)], "Sneakers": [(90, 0), (260, 0), (70, 80), (200, 0)],
    "Smartwatch": [(60, 0), (40, 0), (55, 0), (30, 0)], "Backpack": [(150, 0), (140, 0), (130, 0), (120, 0)]}
COSTS = {"Headphones": (1800, 2999), "Sneakers": (2400, 3999), "Smartwatch": (3200, 5499), "Backpack": (900, 1599)}
USERS = [("karthika", "Karthika", "manager", None), ("ravi", "Ravi", "staff", "Delhi"), ("meera", "Meera", "finance", None)]


def seed(db, password="demo123"):
    if db.query(User).count():
        return
    for u, n, r, b in USERS:
        db.add(User(username=u, name=n, role=r, branch=b, password_hash=hash_password(password)))
    for p, (c, m) in COSTS.items():
        db.add(Product(name=p, unit_cost=c, mrp=m))
    rnd, today = random.Random(42), dt.date.today()
    days = list(range(-60, 1)) + list(range(-370, -349))
    for p, weekly in WEEKLY.items():
        for bi, b in enumerate(C.BRANCHES):
            db.add(Inventory(branch=b, product=p, stock=STOCK[p][bi][0], pending=STOCK[p][bi][1]))
            for d in days:
                date = today + dt.timedelta(days=d)
                level = 0.8 if d < -300 else 1 + 0.0008 * d  # last year ran about 20% lower
                units = weekly[bi] * WK[date.weekday()] * level * rnd.uniform(0.95, 1.05)
                db.add(Sale(date=date, branch=b, product=p, units=int(round(units))))
    db.add(Event(branch="Delhi", product="Headphones", name="Festival sale this weekend", uplift_pct=45, created_by="seed"))
    db.commit()


def reset_and_seed():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        seed(db)


if __name__ == "__main__":
    reset_and_seed()
    print("Database reset and seeded. Users: karthika / ravi / meera, password demo123")
