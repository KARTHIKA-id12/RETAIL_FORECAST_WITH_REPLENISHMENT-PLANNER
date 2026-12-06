"""Deterministic replenishment rules. The LLM explains these results but never changes quantities."""
import math

from . import config as C


def target(forecast: float, safety_pct: float | None = None) -> int:
    sp = C.SAFETY_PCT if safety_pct is None else safety_pct
    return math.ceil(forecast * (1 + sp))


def need(stock, pending, forecast, safety_pct: float | None = None) -> int:
    """Units short after counting pending deliveries."""
    return max(0, target(forecast, safety_pct=safety_pct) - (stock + pending))


def spare(stock, forecast, safety_pct: float | None = None) -> int:
    """Units a branch can give away while keeping its safety buffer (on-hand stock only)."""
    return max(0, stock - target(forecast, safety_pct=safety_pct))


def build_plan(
    rows,
    unit_cost,
    safety_pct: float | None = None,
    moq: int | None = None,
    transfer_cost: float | None = None,
):
    """rows: dicts with product, branch, stock, pending, forecast. Returns proposal dicts."""
    sp_pct = C.SAFETY_PCT if safety_pct is None else safety_pct
    min_oq = C.MOQ if moq is None else max(1, int(moq))
    t_cost = C.TRANSFER_COST_PER_UNIT if transfer_cost is None else float(transfer_cost)

    out = []
    for product in sorted({r["product"] for r in rows}):
        pr = [r for r in rows if r["product"] == product]
        cost = unit_cost[product]
        spares = {r["branch"]: spare(r["stock"], r["forecast"], safety_pct=sp_pct) for r in pr}
        by_branch = {r["branch"]: r for r in pr}
        transfer_ok = t_cost <= C.TRANSFER_MAX_COST_RATIO * cost
        shortages = sorted(
            ((need(r["stock"], r["pending"], r["forecast"], safety_pct=sp_pct), r["branch"]) for r in pr),
            reverse=True,
        )
        for n, dest in shortages:
            if n <= 0:
                continue
            left, d = n, by_branch[dest]
            if transfer_ok:
                for src in sorted((b for b in spares if spares[b] > 0), key=lambda b: -spares[b]):
                    if left == 0:
                        break
                    q = min(left, spares[src])
                    spares[src] -= q
                    left -= q
                    s = by_branch[src]
                    out.append({
                        "product": product,
                        "type": "transfer",
                        "from_branch": src,
                        "to_branch": dest,
                        "qty": q,
                        "unit_cost": t_cost,
                        "total_cost": q * t_cost,
                        "saved": q * (cost - t_cost),
                        "reason": (
                            f"{dest} has {d['stock']} on hand"
                            + (f" plus {d['pending']} arriving" if d["pending"] else "")
                            + f" against a 7-day forecast of {d['forecast']}. {src} holds {s['stock']} against a "
                            f"forecast of {s['forecast']}, so {q} units can move while it keeps a "
                            f"{sp_pct * 100:.0f}% safety buffer."
                        ),
                    })
            if left > 0:
                q = math.ceil(left / min_oq) * min_oq
                out.append({
                    "product": product,
                    "type": "purchase",
                    "from_branch": "Vendor",
                    "to_branch": dest,
                    "qty": q,
                    "unit_cost": cost,
                    "total_cost": q * cost,
                    "saved": 0.0,
                    "reason": (
                        f"{dest} is short by {left} units after counting pending deliveries"
                        f"{' (' + str(d['pending']) + ' inbound)' if d['pending'] else ''}, and no other branch has "
                        f"surplus left. The order is rounded up to {q} units to meet the supplier minimum of "
                        f"{min_oq}. Lead time is {C.LEAD_TIME_DAYS} days."
                    ),
                })
    return out
