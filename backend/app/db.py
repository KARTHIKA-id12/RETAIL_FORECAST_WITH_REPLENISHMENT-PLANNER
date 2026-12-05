"""SQLAlchemy models. SQLite by default, PostgreSQL when DATABASE_URL points to it."""
import datetime as dt
from sqlalchemy import (Boolean, Column, Date, DateTime, Float, Integer, String,
                        UniqueConstraint, create_engine)
from sqlalchemy.orm import declarative_base, sessionmaker
from .config import DATABASE_URL

_kw = {"connect_args": {"check_same_thread": False}} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, pool_pre_ping=True, **_kw)
SessionLocal = sessionmaker(bind=engine, autoflush=False)
Base = declarative_base()
now = lambda: dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    username = Column(String(50), unique=True, nullable=False)
    name = Column(String(80))
    role = Column(String(20), nullable=False)       # manager | staff | finance
    branch = Column(String(40))                      # only set for branch staff (data scope)
    password_hash = Column(String(200), nullable=False)


class Product(Base):
    __tablename__ = "products"
    name = Column(String(60), primary_key=True)
    unit_cost = Column(Float, nullable=False)
    mrp = Column(Float, nullable=False)


class Sale(Base):
    __tablename__ = "sales"
    id = Column(Integer, primary_key=True)
    date = Column(Date, index=True)
    branch = Column(String(40), index=True)
    product = Column(String(60), index=True)
    units = Column(Integer)


class Inventory(Base):
    __tablename__ = "inventory"
    __table_args__ = (UniqueConstraint("branch", "product"),)
    id = Column(Integer, primary_key=True)
    branch = Column(String(40))
    product = Column(String(60))
    stock = Column(Integer, default=0)
    pending = Column(Integer, default=0)             # approved deliveries not yet received


class Event(Base):
    __tablename__ = "events"
    id = Column(Integer, primary_key=True)
    branch = Column(String(40))
    product = Column(String(60))
    name = Column(String(120))
    uplift_pct = Column(Float)
    created_by = Column(String(50))
    created_at = Column(DateTime, default=now)


class Proposal(Base):
    __tablename__ = "proposals"
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, index=True)
    product = Column(String(60))
    type = Column(String(20))                        # transfer | purchase
    from_branch = Column(String(40))
    to_branch = Column(String(40))
    qty = Column(Integer)
    status = Column(String(20), default="pending")   # pending | approved | rejected | superseded
    reason = Column(String(2000))
    unit_cost = Column(Float)
    total_cost = Column(Float)
    saved = Column(Float, default=0)
    decided_by = Column(String(50))
    note = Column(String(300))
    created_at = Column(DateTime, default=now)


class Transfer(Base):
    __tablename__ = "transfers"
    id = Column(Integer, primary_key=True)
    code = Column(String(20))
    proposal_id = Column(Integer)
    product = Column(String(60))
    type = Column(String(20))
    from_branch = Column(String(40))
    to_branch = Column(String(40))
    qty = Column(Integer)
    cost = Column(Float)
    saved = Column(Float, default=0)
    status = Column(String(20), default="in_transit")  # in_transit | received
    created_at = Column(DateTime, default=now)


class Audit(Base):
    __tablename__ = "audit_log"
    id = Column(Integer, primary_key=True)
    ts = Column(DateTime, default=now)
    username = Column(String(50))
    role = Column(String(20))
    action = Column(String(200))
    detail = Column(String(600))
    allowed = Column(Boolean, default=True)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def audit(db, user, action, detail="", allowed=True):
    db.add(Audit(username=getattr(user, "username", "anonymous"), role=getattr(user, "role", "-"),
                 action=action, detail=detail[:600], allowed=allowed))
    db.commit()
