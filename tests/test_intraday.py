from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from agent import decision
from config import get_config
from train import features

NY = ZoneInfo("America/New_York")
cfg = get_config()


def _daily(periods: int = 60) -> pd.DataFrame:
    idx = pd.bdate_range("2026-08-01", periods=periods)
    return pd.DataFrame(
        {
            "Open": [100.0] * periods,
            "High": [101.0] * periods,
            "Low": [99.0] * periods,
            "Close": [100.0] * periods,
            "Volume": [1_000_000.0] * periods,
        },
        index=idx,
    )


def _intraday(now: datetime) -> pd.DataFrame:
    start = now.replace(hour=9, minute=30, second=0, microsecond=0)
    idx = pd.date_range(start, periods=90, freq="1min")
    return pd.DataFrame(
        {
            "Open": [100.0] * 90,
            "High": [100.8] * 90,
            "Low": [99.9] * 90,
            "Close": [100.5] * 90,
            "Volume": [10_000.0] * 90,
        },
        index=idx,
    )


def test_market_session_open_and_closed():
    now = datetime(2026, 11, 11, 11, 0, tzinfo=NY)
    state = features.market_session(now)
    assert state["is_open"] is True
    assert 0.0 < state["session_fraction"] < 1.0

    closed = features.market_session(datetime(2026, 11, 11, 17, 0, tzinfo=NY))
    assert closed["is_open"] is False


def test_expected_volume_fraction_uses_profile():
    profile = pd.Series([0.2, 0.5, 1.0], index=[600.0, 720.0, 960.0])
    now = datetime(2026, 11, 11, 12, 0, tzinfo=NY)
    assert features.expected_volume_fraction(profile, now) == pytest.approx(0.5)


def test_build_live_bar_appends_partial_and_volume_pace():
    now = datetime(2026, 11, 11, 11, 0, tzinfo=NY)
    daily = _daily()
    prices, meta = features.build_live_bar(
        daily,
        _intraday(now),
        None,
        now=now,
        start=cfg.runtime.session_start,
        end=cfg.runtime.session_end,
    )
    assert len(prices) == len(daily) + 1
    assert prices.index[-1].date() == now.date()
    assert prices["Close"].iloc[-1] == pytest.approx(100.5)
    assert meta["live"] is True
    assert meta["bar_complete"] is False
    assert meta["volume_pace"] > 0


def test_provisional_decision_uses_live_plan():
    p_info = {
        "bucket": "hard",
        "p_any": 0.4,
        "p_group": 0.5,
        "p_cal": 0.55,
        "p_final": 0.58,
        "setup_trust": 1.0,
        "model_trust": 1.0,
        "r_nonwin": -1.0,
        "validated": True,
    }
    out = decision.decide(
        setup="breakout_buy",
        p_info=p_info,
        atr_pct=2.0,
        last_close=100.0,
        as_of="2026-11-11",
        price_reaction={"live": True},
        intraday=True,
        bar_complete=False,
    )
    assert out["detail"]["provisional"] is True
    assert out["detail"]["bar_complete"] is False
    assert out["detail"]["plan"]["entry_ref"] == pytest.approx(100.0)


def test_provisional_decision_early_hold_paths_do_not_duplicate_kwargs():
    p_info = {
        "bucket": "hard",
        "p_any": 0.4,
        "p_group": 0.5,
        "p_cal": 0.55,
        "p_final": 0.58,
        "setup_trust": 1.0,
        "model_trust": 1.0,
        "r_nonwin": -1.0,
        "validated": True,
    }
    out = decision.decide(
        setup="breakout_buy",
        p_info=p_info,
        atr_pct=2.0,
        last_close=100.0,
        as_of="2026-11-11",
        days_to_earn=1,
        intraday=True,
        bar_complete=False,
    )
    assert out["signal"] == "HOLD"
    assert out["detail"]["provisional"] is True
