"""Demand forecasting with pandas + statsmodels (Holt-Winters), plus local-event uplift."""
import datetime as dt

import numpy as np
import pandas as pd
from sqlalchemy import func

from .db import Event, Sale

_cache: dict = {}


def clear_cache():
    _cache.clear()


def _series(db, branch, product, start, end) -> pd.Series:
    rows = (db.query(Sale.date, func.sum(Sale.units))
            .filter(Sale.branch == branch, Sale.product == product, Sale.date >= start, Sale.date <= end)
            .group_by(Sale.date).all())
    idx = pd.date_range(start, end)
    if not rows:
        return pd.Series(0.0, index=idx)
    return pd.Series({pd.Timestamp(d): float(u) for d, u in rows}).reindex(idx).fillna(0.0)


def _model_forecast(values: np.ndarray, horizon: int = 7):
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        fit = ExponentialSmoothing(values, trend="add", damped_trend=True, seasonal="add",
                                   seasonal_periods=7).fit()
        return np.clip(fit.forecast(horizon), 0, None), "holt-winters"
    except Exception:
        prof = np.array([values[i::7][-4:].mean() for i in range(7)])  # weekday profile fallback
        recent, prior = values[-14:].mean(), max(values[-28:-14].mean(), 1e-6)
        return prof * float(np.clip(recent / prior, 0.7, 1.4)), "weekday-profile"


def base_forecast(db, branch, product) -> dict:
    key = (branch, product)
    if key not in _cache:
        today = dt.date.today()
        hist = _series(db, branch, product, today - dt.timedelta(days=55), today)
        # forecast starts tomorrow; align the weekday profile with the last observed day
        fc, model = _model_forecast(hist.values)
        ly = _series(db, branch, product, today + dt.timedelta(days=1 - 364), today + dt.timedelta(days=7 - 364))
        _cache[key] = {"history": hist.values[-14:], "fc": fc, "ly": ly.values, "model": model}
    return _cache[key]


def event_uplift(db, branch, product) -> float:
    ev = db.query(Event).filter(Event.branch == branch, Event.product == product).all()
    return sum(e.uplift_pct for e in ev) / 100.0


def get_forecast(db, branch, product) -> dict:
    b = base_forecast(db, branch, product)
    up = event_uplift(db, branch, product)
    fc = [int(round(v * (1 + up))) for v in b["fc"]]
    base_total = float(b["fc"].sum())
    last7, prev7 = b["history"][-7:].sum(), max(b["history"][:7].sum(), 1.0)
    ly_total = float(b["ly"].sum())
    drivers = [f"Sales over the last 7 days are {last7 / prev7 * 100 - 100:+.0f}% versus the week before"]
    if ly_total > 0:
        drivers.append(f"Same week last year was {base_total / ly_total * 100 - 100:+.0f}% compared with the base forecast")
    drivers.append(f"Weekend days carry about {(b['fc'][5:].sum() / max(base_total, 1)) * 100:.0f}% of the weekly forecast")
    for e in db.query(Event).filter(Event.branch == branch, Event.product == product):
        drivers.append(f"Local event: {e.name} (+{e.uplift_pct:.0f}%)")
    return {"branch": branch, "product": product, "model": b["model"], "history": [int(v) for v in b["history"]],
            "forecast": fc, "last_year": [int(v) for v in b["ly"]], "total": sum(fc),
            "base_total": int(round(base_total)), "uplift": up, "drivers": drivers}
