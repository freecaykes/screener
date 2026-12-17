"""
train/resistance.py -- causal swing-high resistance levels.

The swing strategy buys pullbacks/breakouts in an uptrend and sells into the nearest
overhead resistance (the most recent confirmed local maximum). A local maximum is only
knowable after the fact, so a pivot high is confirmed only after `k` later bars have
printed. Everything here is computed from data available at the close of each bar.

Definitions
-----------
swing high : bar j whose high is strictly greater than the k bars on each side.
             It is CONFIRMED at bar j+k and is not visible before then.
resistance : at bar t, the lowest confirmed swing high above close[t]. If price is
             above every confirmed swing high, there is no overhead resistance
             (`at_new_high` is True and `resistance` is NaN).
rejection  : bar t touched the resistance that was known at t-1 but closed below it.
             This is the "sell if it fails at resistance" trigger. A close above the
             level is a breakout and the level is not a sell signal.

The frame is pure pandas/numpy and is shared by training (train/setups.py) and live
inference, so the level the model learned against is the level the agent reports.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_PIVOT_K = 3


def pivot_highs(high: pd.Series, k: int = DEFAULT_PIVOT_K) -> pd.Series:
    """Confirmed pivot highs, indexed by the bar at which they become known (j + k).

    The value is the pivot's high price. Bars that are not confirmations are NaN.
    A plateau (equal highs on both sides) does not create a pivot; strict inequality
    keeps the rule unambiguous.
    """
    h = high.to_numpy(float)
    n = len(h)
    out = np.full(n, np.nan)
    for j in range(k, n - k):
        if not np.isfinite(h[j]):
            continue
        left = h[j - k:j]
        right = h[j + 1:j + k + 1]
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            continue
        if h[j] > left.max() and h[j] > right.max():
            out[j + k] = h[j]
    return pd.Series(out, index=high.index, name="pivot_high")


def resistance_frame(
    prices: pd.DataFrame,
    atr: pd.Series,
    k: int = DEFAULT_PIVOT_K,
) -> pd.DataFrame:
    """Per-bar resistance levels and the rejection flag.

    Columns
    -------
    resistance          : nearest confirmed swing high above close (NaN at new highs)
    next_resistance     : the one above that (informational)
    resistance_date     : date of the pivot that defines `resistance`
    dist_res_pct        : (resistance / close - 1) * 100
    dist_res_atr        : (resistance - close) / ATR
    at_new_high         : 1.0 when no confirmed swing high is above close
    resistance_rejected : 1.0 when the bar touched yesterday's resistance and closed below it
    """
    close = prices["Close"].astype(float)
    high = prices["High"].astype(float)
    a = atr.reindex(close.index).astype(float)

    pivots = pivot_highs(high, k).dropna()
    conf_dates = pivots.index.to_numpy()
    conf_prices = pivots.to_numpy(float)
    conf_pos = np.array([close.index.get_loc(d) for d in conf_dates], dtype=int)

    n = len(close)
    resistance = np.full(n, np.nan)
    next_resistance = np.full(n, np.nan)
    resistance_date = np.empty(n, dtype=object)
    resistance_date[:] = None

    for t in range(n):
        c = close.iloc[t]
        mask = (conf_pos <= t) & (conf_prices > c)
        if not mask.any():
            continue
        positions = np.flatnonzero(mask)
        order = positions[np.argsort(conf_prices[positions], kind="stable")]
        nearest = order[0]
        resistance[t] = conf_prices[nearest]
        resistance_date[t] = conf_dates[nearest]
        if len(order) > 1:
            next_resistance[t] = conf_prices[order[1]]

    res = pd.Series(resistance, index=close.index)
    nxt = pd.Series(next_resistance, index=close.index)
    known_prev = res.shift(1)
    rejected = (high >= known_prev) & (close < known_prev) & known_prev.notna()

    out = pd.DataFrame(index=close.index)
    out["resistance"] = res
    out["next_resistance"] = nxt
    out["resistance_date"] = resistance_date
    out["dist_res_pct"] = (res / close - 1.0) * 100.0
    out["dist_res_atr"] = (res - close) / a.replace(0, np.nan)
    out["at_new_high"] = res.isna().astype(float)
    out["resistance_rejected"] = rejected.astype(float)
    return out
