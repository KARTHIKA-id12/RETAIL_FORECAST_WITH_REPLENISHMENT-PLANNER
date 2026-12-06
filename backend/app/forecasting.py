"""ML Demand Forecasting & Backtesting Engine.

Evaluates multiple models per (branch, product) on a 14-day holdout window:
  1. Holt-Winters Exponential Smoothing (statsmodels)
  2. Gradient Boosted Trees with lag, rolling, and cyclical features (scikit-learn)
  3. Ridge Regression with engineered time-series features (scikit-learn)
  4. Seasonal Naive baseline

Selects the lowest-WAPE model per SKU-branch, refits on full history, and returns
7-day forecasts with 90% prediction intervals, model comparison metrics, and drivers.
"""
import datetime as dt
import logging
import math
import threading
import warnings

import numpy as np
import pandas as pd
from sqlalchemy import func

from .db import Event, Inventory, Sale

log = logging.getLogger("forecasting")

_cache: dict = {}
_cache_lock = threading.Lock()
_key_locks: dict[tuple[str, str], threading.Lock] = {}
_warm_lock = threading.Lock()
_warm_running = False
HORIZON = 7
VAL_DAYS = 14


def clear_cache():
    with _cache_lock:
        _cache.clear()


def _lock_for(key: tuple[str, str]) -> threading.Lock:
    with _cache_lock:
        lock = _key_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _key_locks[key] = lock
        return lock


def _series(db, branch: str, product: str, start: dt.date, end: dt.date) -> pd.Series:
    rows = (
        db.query(Sale.date, func.sum(Sale.units))
        .filter(Sale.branch == branch, Sale.product == product, Sale.date >= start, Sale.date <= end)
        .group_by(Sale.date)
        .all()
    )
    idx = pd.date_range(start, end)
    if not rows:
        return pd.Series(0.0, index=idx)
    return pd.Series({pd.Timestamp(d): float(u) for d, u in rows}).reindex(idx).fillna(0.0)


def _metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    err = actual - pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = max(float(np.sum(np.abs(actual))), 1.0)
    wape = float(np.sum(np.abs(err)) / denom * 100.0)
    return {"mae": round(mae, 2), "rmse": round(rmse, 2), "wape": round(wape, 2)}


def _fit_holt_winters(train: np.ndarray, steps: int) -> np.ndarray | None:
    if len(train) < 21 or float(np.sum(train)) <= 0:
        return None
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ExponentialSmoothing(
                train, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7
            ).fit(optimized=True)
        return np.clip(fit.forecast(steps), 0.0, None)
    except Exception:
        return None


def _build_features(buf: list[float], idx: int, start_date: dt.date) -> list[float]:
    d = start_date + dt.timedelta(days=idx)
    dow = d.weekday()
    angle = 2.0 * math.pi * dow / 7.0
    lag_1 = buf[-1]
    lag_7 = buf[-7] if len(buf) >= 7 else lag_1
    lag_14 = buf[-14] if len(buf) >= 14 else lag_7
    w7 = buf[-7:] if len(buf) >= 7 else buf
    w28 = buf[-28:] if len(buf) >= 28 else buf
    return [
        lag_1,
        lag_7,
        lag_14,
        float(np.mean(w7)),
        float(np.mean(w28)),
        float(np.std(w7)),
        math.sin(angle),
        math.cos(angle),
        1.0 if dow >= 5 else 0.0,
        float(idx) / 365.0,
    ]


def _build_xy(train: np.ndarray, start_date: dt.date):
    vals = list(map(float, train))
    X, y = [], []
    for i in range(14, len(vals)):
        X.append(_build_features(vals[:i], i, start_date))
        y.append(vals[i])
    return vals, np.asarray(X, dtype=float), np.asarray(y, dtype=float)


def _fit_ml_regressor(train: np.ndarray, start_date: dt.date, steps: int, kind: str, prebuilt=None) -> np.ndarray | None:
    if len(train) < 35 or float(np.sum(train)) <= 0:
        return None
    try:
        from sklearn.ensemble import GradientBoostingRegressor
        from sklearn.linear_model import Ridge

        vals, X_arr, y_arr = prebuilt if prebuilt is not None else _build_xy(train, start_date)
        if kind == "gbr-ml":
            model = GradientBoostingRegressor(n_estimators=45, max_depth=3, learning_rate=0.08, random_state=42)
        else:
            model = Ridge(alpha=2.0)
        model.fit(X_arr, y_arr)

        buf = list(vals)
        preds = []
        for s in range(steps):
            feat = np.asarray([_build_features(buf, len(vals) + s, start_date)], dtype=float)
            yhat = max(0.0, float(model.predict(feat)[0]))
            preds.append(yhat)
            buf.append(yhat)
        return np.asarray(preds, dtype=float)
    except Exception:
        return None


def _fit_seasonal_naive(train: np.ndarray, steps: int) -> np.ndarray:
    if len(train) >= 7:
        prof = np.array([train[i::7][-4:].mean() for i in range(7)], dtype=float)
        out = np.resize(prof, steps)
        if len(train) >= 28:
            recent = train[-14:].mean()
            prior = max(train[-28:-14].mean(), 1e-6)
            out = out * float(np.clip(recent / prior, 0.7, 1.4))
        return np.clip(out, 0.0, None)
    mean_v = float(np.mean(train)) if len(train) else 0.0
    return np.full(steps, max(0.0, mean_v), dtype=float)


def _select_and_forecast(values: np.ndarray, start_date: dt.date, horizon: int = HORIZON) -> dict:
    """Backtest candidates on the trailing 14 days, pick best WAPE, and refit on full series."""
    if len(values) < 28 or float(np.sum(values)) <= 0:
        fc = _fit_seasonal_naive(values, horizon)
        return {
            "fc": fc,
            "model": "seasonal-naive",
            "metrics": {"mae": 0.0, "rmse": float(np.std(values)) if len(values) else 0.0, "wape": 0.0},
            "candidates": {},
        }

    train_val = values[:-VAL_DAYS]
    val_actual = values[-VAL_DAYS:]
    val_start = start_date
    prebuilt_val = _build_xy(train_val, val_start) if len(train_val) >= 35 and float(np.sum(train_val)) > 0 else None

    candidates_preds = {
        "holt-winters": _fit_holt_winters(train_val, VAL_DAYS),
        "gbr-ml": _fit_ml_regressor(train_val, val_start, VAL_DAYS, "gbr-ml", prebuilt=prebuilt_val),
        "ridge-ml": _fit_ml_regressor(train_val, val_start, VAL_DAYS, "ridge-ml", prebuilt=prebuilt_val),
        "seasonal-naive": _fit_seasonal_naive(train_val, VAL_DAYS),
    }

    leaderboard = {}
    for name, pred in candidates_preds.items():
        if pred is not None and len(pred) == VAL_DAYS:
            leaderboard[name] = _metrics(val_actual, pred)

    best_name = min(leaderboard, key=lambda k: (leaderboard[k]["wape"], leaderboard[k]["rmse"]))

    # Refit winning model on full series
    if best_name == "holt-winters":
        fc = _fit_holt_winters(values, horizon)
    elif best_name in ("gbr-ml", "ridge-ml"):
        fc = _fit_ml_regressor(values, start_date, horizon, best_name)
    else:
        fc = _fit_seasonal_naive(values, horizon)

    if fc is None:
        best_name = "seasonal-naive"
        fc = _fit_seasonal_naive(values, horizon)

    return {
        "fc": np.clip(fc, 0.0, None),
        "model": best_name,
        "metrics": leaderboard.get(best_name, {"mae": 0.0, "rmse": 0.0, "wape": 0.0}),
        "candidates": leaderboard,
    }


def base_forecast(db, branch: str, product: str) -> dict:
    key = (branch, product)
    cached = _cache.get(key)
    if cached is not None:
        return cached
    with _lock_for(key):
        cached = _cache.get(key)
        if cached is not None:
            return cached
        max_date = db.query(func.max(Sale.date)).filter(Sale.branch == branch, Sale.product == product).scalar()
        anchor = max_date or dt.date.today()
        start = anchor - dt.timedelta(days=364)
        hist = _series(db, branch, product, start, anchor)
        res = _select_and_forecast(hist.values, start, HORIZON)
        ly = hist.iloc[1:8]  # anchor + 1 - 364 through anchor + 7 - 364 inclusive
        entry = {
            "history": hist.values[-14:],
            "history_days": int((hist > 0).sum()),
            "fc": res["fc"],
            "ly": ly.values,
            "model": res["model"],
            "metrics": res["metrics"],
            "candidates": res["candidates"],
        }
        with _cache_lock:
            _cache[key] = entry
        return entry


def warm_up(session_factory):
    """Pre-compute base forecasts in a background daemon thread so first /snapshot is instant."""
    global _warm_running
    with _warm_lock:
        if _warm_running:
            return
        _warm_running = True

    def _run():
        global _warm_running
        try:
            db = session_factory()
            try:
                pairs = db.query(Inventory.branch, Inventory.product).order_by(Inventory.product, Inventory.branch).all()
                for branch, product in pairs:
                    base_forecast(db, branch, product)
                log.info("Forecast cache prewarmed: %d SKU-branch series", len(pairs))
            finally:
                db.close()
        except Exception as e:
            log.warning("Forecast cache warmup skipped: %s", e)
        finally:
            with _warm_lock:
                _warm_running = False

    threading.Thread(target=_run, daemon=True, name="forecast-warmup").start()


def event_uplift(db, branch: str, product: str) -> float:
    ev = db.query(Event).filter(Event.branch == branch, Event.product == product).all()
    return sum(e.uplift_pct for e in ev) / 100.0


def get_forecast(db, branch: str, product: str) -> dict:
    b = base_forecast(db, branch, product)
    up = event_uplift(db, branch, product)
    scale = 1.0 + up
    fc = [int(round(v * scale)) for v in b["fc"]]
    rmse = float(b["metrics"].get("rmse", 0.0))
    margin = 1.645 * rmse * scale  # ~90% prediction interval width per day
    lower = [max(0, int(round(v * scale - margin))) for v in b["fc"]]
    upper = [int(round(v * scale + margin)) for v in b["fc"]]

    base_total = float(b["fc"].sum())
    last7, prev7 = b["history"][-7:].sum(), max(b["history"][:7].sum(), 1.0)
    ly_total = float(b["ly"].sum())
    wape = b["metrics"].get("wape", 0.0)
    drivers = [
        f"Selected model: {b['model']} (14-day backtest WAPE {wape:.1f}%, MAE {b['metrics'].get('mae', 0):.1f})",
        f"Sales over the last 7 days are {last7 / prev7 * 100 - 100:+.0f}% versus the week before",
    ]
    if ly_total > 0:
        drivers.append(f"Same week last year was {base_total / ly_total * 100 - 100:+.0f}% compared with the base forecast")
    drivers.append(f"Weekend days carry about {(b['fc'][5:].sum() / max(base_total, 1)) * 100:.0f}% of the weekly forecast")
    for e in db.query(Event).filter(Event.branch == branch, Event.product == product):
        drivers.append(f"Local event: {e.name} (+{e.uplift_pct:.0f}%)")

    return {
        "branch": branch,
        "product": product,
        "model": b["model"],
        "metrics": b["metrics"],
        "candidates": b["candidates"],
        "history": [int(v) for v in b["history"]],
        "history_days": b["history_days"],
        "forecast": fc,
        "lower_bound": lower,
        "upper_bound": upper,
        "last_year": [int(v) for v in b["ly"]],
        "total": sum(fc),
        "base_total": int(round(base_total)),
        "uplift": up,
        "drivers": drivers,
    }
