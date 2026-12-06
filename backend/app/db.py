"""SQLAlchemy models. SQLite by default, PostgreSQL when DATABASE_URL points to it."""
import datetime as dt
from sqlalchemy import (Boolean, Column, Date, DateTime, Float, Integer, String,
                        Text, UniqueConstraint, create_engine)
from sqlalchemy.orm import declarative_base, sessionmaker
from .config import DATABASE_URL

_kw = {"connect_args": {"check_same_thread": False, "timeout": 30}} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, pool_pre_ping=True, pool_size=20, max_overflow=30, **_kw)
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


class Branch(Base):
    __tablename__ = "branches"
    name = Column(String(40), primary_key=True)
    region = Column(String(40))
    tier = Column(String(20))
    capacity_units = Column(Integer, default=2000)
    avg_daily_footfall = Column(Integer, default=400)


class Supplier(Base):
    __tablename__ = "suppliers"
    id = Column(String(30), primary_key=True)
    name = Column(String(80), nullable=False)
    category = Column(String(40))
    lead_time_days = Column(Integer, default=7)
    festival_lead_time_days = Column(Integer, default=12)
    moq = Column(Integer, default=50)
    reliability_pct = Column(Float, default=95.0)


class Product(Base):
    __tablename__ = "products"
    name = Column(String(60), primary_key=True)
    category = Column(String(40), default="General")
    supplier_id = Column(String(30), default="SUP-TECH-01")
    unit_cost = Column(Float, nullable=False)
    mrp = Column(Float, nullable=False)
    moq = Column(Integer, default=50)
    lead_time_days = Column(Integer, default=7)


class Sale(Base):
    __tablename__ = "sales"
    id = Column(Integer, primary_key=True)
    date = Column(Date, index=True)
    branch = Column(String(40), index=True)
    product = Column(String(60), index=True)
    units = Column(Integer)
    unit_price = Column(Float, default=0.0)
    promo_flag = Column(Boolean, default=False)
    holiday_flag = Column(Boolean, default=False)
    stockout_flag = Column(Boolean, default=False)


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


class AgentRun(Base):
    __tablename__ = "agent_runs"
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, unique=True, index=True)
    engine = Column(String(40))
    llm_model = Column(String(120))
    rag_backend = Column(String(80))
    proposals_count = Column(Integer, default=0)
    transfers_count = Column(Integer, default=0)
    purchases_count = Column(Integer, default=0)
    total_cost = Column(Float, default=0.0)
    total_saved = Column(Float, default=0.0)
    executive_summary = Column(Text, default="")
    trace_json = Column(Text, default="[]")
    created_by = Column(String(50))
    created_at = Column(DateTime, default=now)


class ChatMessage(Base):
    __tablename__ = "chat_messages"
    id = Column(Integer, primary_key=True)
    session_id = Column(String(80), index=True)
    username = Column(String(50), index=True)
    role = Column(String(20))                        # user | assistant
    content = Column(Text)
    tools_json = Column(Text, default="[]")
    sources_json = Column(Text, default="[]")
    trace_json = Column(Text, default="[]")
    blocked = Column(Boolean, default=False)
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
