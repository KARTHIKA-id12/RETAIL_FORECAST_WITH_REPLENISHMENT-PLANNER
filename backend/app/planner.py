"""Deterministic replenishment rules. The LLM explains these results but never changes quantities."""
import math

from . import config as C


def target(forecast: float) -> int:
    return math.ceil(forecast * (1 + C.SAFETY_PCT))


def need(stock, pending, forecast) -> int:
    """Units short after counting pending deliveries."""
    return max(0, target(forecast) - (stock + pending))


def spare(stock, forecast) -> int:
    """Units a branch can give away while keeping its safety buffer (on-hand stock only)."""
    return max(0, stock - target(forecast))


def build_plan(rows, unit_cost):
    """rows: dicts with product, branch, stock, pending, forecast. Returns proposal dicts."""
    out = []
    for product in sorted({r["product"] for r in rows}):
        pr = [r for r in rows if r["product"] == product]
        cost = unit_cost[product]
        spares = {r["branch"]: spare(r["stock"], r["forecast"]) for r in pr}
        by_branch = {r["branch"]: r for r in pr}
        transfer_ok = C.TRANSFER_COST_PER_UNIT <= C.TRANSFER_MAX_COST_RATIO * cost
        shortages = sorted(((need(r["stock"], r["pending"], r["forecast"]), r["branch"]) for r in pr), reverse=True)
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
                    out.append({"product": product, "type": "transfer", "from_branch": src, "to_branch": dest, "qty": q,
                                "unit_cost": C.TRANSFER_COST_PER_UNIT, "total_cost": q * C.TRANSFER_COST_PER_UNIT,
                                "saved": q * (cost - C.TRANSFER_COST_PER_UNIT),
                                "reason": (f"{dest} has {d['stock']} on hand"
                                           + (f" plus {d['pending']} arriving" if d["pending"] else "")
                                           + f" against a 7-day forecast of {d['forecast']}. {src} holds {s['stock']} against a "
                                           f"forecast of {s['forecast']}, so {q} units can move while it keeps a "
                                           f"{C.SAFETY_PCT * 100:.0f}% safety buffer.")})
            if left > 0:
                q = math.ceil(left / C.MOQ) * C.MOQ
                out.append({"product": product, "type": "purchase", "from_branch": "Vendor", "to_branch": dest, "qty": q,
                            "unit_cost": cost, "total_cost": q * cost, "saved": 0.0,
                            "reason": (f"{dest} is short by {left} units after counting pending deliveries"
                                       f"{' (' + str(d['pending']) + ' inbound)' if d['pending'] else ''}, and no other branch has "
                                       f"surplus left. The order is rounded up to {q} units to meet the supplier minimum of "
                                       f"{C.MOQ}. Lead time is {C.LEAD_TIME_DAYS} days.")})
    return out
