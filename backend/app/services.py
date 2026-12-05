"""Data access helpers shared by the API, the agent and the assistant."""
from fastapi import HTTPException

from .db import Inventory, Product, Proposal, Transfer
from .forecasting import get_forecast


def inventory_rows(db):
    return [{"product": i.product, "branch": i.branch, "stock": i.stock, "pending": i.pending}
            for i in db.query(Inventory).order_by(Inventory.product, Inventory.branch)]


def rows_with_forecast(db):
    rows = inventory_rows(db)
    for r in rows:
        r["forecast"] = get_forecast(db, r["branch"], r["product"])["total"]
    return rows


def cost_map(db):
    return {p.name: p.unit_cost for p in db.query(Product)}


def invalidate_pending(db):
    db.query(Proposal).filter_by(status="pending").update({"status": "superseded"})


def execute_proposal(db, p: Proposal):
    """Runs only after manager approval: moves stock, books pending delivery, writes the transfer record."""
    def inv(b):
        return db.query(Inventory).filter_by(branch=b, product=p.product).one()
    if p.type == "transfer":
        src = inv(p.from_branch)
        if src.stock < p.qty:
            raise HTTPException(409, f"{p.from_branch} no longer has {p.qty} units. Re-run the agent.")
        src.stock -= p.qty
    inv(p.to_branch).pending += p.qty
    t = Transfer(code=f"TR-{1001 + db.query(Transfer).count()}", proposal_id=p.id, product=p.product, type=p.type,
                 from_branch=p.from_branch, to_branch=p.to_branch, qty=p.qty, cost=p.total_cost, saved=p.saved)
    db.add(t)
    return t


def receive_transfer(db, t: Transfer):
    inv = db.query(Inventory).filter_by(branch=t.to_branch, product=t.product).one()
    inv.pending = max(0, inv.pending - t.qty)
    inv.stock += t.qty
    t.status = "received"
