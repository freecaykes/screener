import json
import os
from urllib.parse import parse_qs, urlsplit

import pytest

from agent import decision, questrade
from config import QuestradeConfig


def _p_info(p_final: float = 0.45) -> dict:
    return {
        "bucket": "hard",
        "p_any": 0.4,
        "p_group": 0.5,
        "p_cal": 0.5,
        "p_final": p_final,
        "setup_trust": 1.0,
        "model_trust": 1.0,
        "r_win": 2.0,
        "r_nonwin": -1.0,
        "validated": True,
    }


def _client(tmp_path, **overrides) -> questrade.QuestradeClient:
    cfg = QuestradeConfig(token_path=str(tmp_path / "tokens.json"), **overrides)
    return questrade.QuestradeClient(cfg)


def test_apply_holding_shift_is_capped_and_preserves_technical_probability():
    out = decision.apply_holding(
        {"p_final": 0.5},
        {"quantity": 10, "average_entry_price": 100.0},
        110.0,
        2.0,
    )
    assert out["p_technical"] == 0.5
    assert out["holding_shift"] == pytest.approx(0.20 * 3.0)
    assert out["p_final"] > 0.5

    underwater = decision.apply_holding(
        {"p_final": 0.5},
        {"quantity": 10, "average_entry_price": 110.0},
        100.0,
        2.0,
    )
    assert underwater["holding_shift"] < 0
    assert underwater["p_final"] < 0.5


def test_apply_holding_ignores_incomplete_or_invalid_values():
    p_info = {"p_final": 0.5}
    assert decision.apply_holding(p_info, None, 100.0, 2.0) is p_info
    assert decision.apply_holding(p_info, {"average_entry_price": None}, 100.0, 2.0) is p_info
    assert decision.apply_holding(p_info, {"average_entry_price": 100.0}, None, 2.0) is p_info
    assert decision.apply_holding(p_info, {"average_entry_price": 100.0}, 100.0, 0.0) is p_info


def test_decide_applies_holding_adjustment_once():
    kwargs = {
        "setup": "breakout_buy",
        "atr_pct": 2.0,
        "last_close": 100.0,
        "as_of": "2026-11-11",
        "bar_complete": True,
    }
    without = decision.decide(p_info=_p_info(), **kwargs)
    with_holding = decision.decide(
        p_info=_p_info(),
        position={"quantity": 10, "average_entry_price": 90.0},
        **kwargs,
    )
    assert without["detail"]["p_pre_news"] == 0.45
    assert without["detail"]["holding_shift"] == 0.0
    assert with_holding["detail"]["p_technical"] == 0.45
    assert with_holding["detail"]["holding_shift"] > 0
    assert with_holding["detail"]["p_pre_news"] > 0.45

    already_adjusted = decision.decide(
        p_info={**_p_info(), "p_technical": 0.45, "holding_shift": 0.2},
        position={"quantity": 10, "average_entry_price": 90.0},
        **kwargs,
    )
    assert already_adjusted["detail"]["holding_shift"] == 0.2


def test_fetch_holdings_aggregates_lots_and_filters_non_long_positions(tmp_path):
    client = _client(tmp_path)
    responses = {
        "/accounts": {
            "accounts": [
                {"number": "111", "status": "Active", "isPrimary": False},
                {"number": "222", "status": "Active", "isPrimary": True},
            ]
        },
        "/accounts/222/positions": {
            "positions": [
                {"symbol": "AAPL", "openQuantity": 10, "averageEntryPrice": 100.0},
                {"symbol": "AAPL", "openQuantity": 5, "averageEntryPrice": 130.0},
                {"symbol": "MSFT", "openQuantity": 0, "averageEntryPrice": 200.0},
                {"symbol": "TSLA", "openQuantity": -3, "averageEntryPrice": 250.0},
            ]
        },
    }
    client._get_json = lambda path: responses[path]

    snapshot = client.fetch_holdings()
    assert snapshot.account_id == "222"
    assert snapshot.tickers == ("AAPL",)
    position = snapshot.positions["AAPL"]
    assert position["quantity"] == 15
    assert position["average_entry_price"] == pytest.approx(110.0)


def test_fetch_holdings_respects_account_id_and_rejects_empty_long_book(tmp_path):
    client = _client(tmp_path, account_id="111")
    responses = {
        "/accounts": {
            "accounts": [
                {"number": "111", "status": "Active", "isPrimary": False},
                {"number": "222", "status": "Active", "isPrimary": True},
            ]
        },
        "/accounts/111/positions": {"positions": []},
    }
    client._get_json = lambda path: responses[path]

    with pytest.raises(questrade.QuestradeEmptyHoldingsError):
        client.fetch_holdings()


def test_implicit_auth_persists_tokens_with_private_permissions(tmp_path):
    client = _client(tmp_path)
    redirect = (
        "http://localhost:8765/questrade/callback"
        "#access_token=access1&refresh_token=refresh1"
        "&api_server=https://api.example/&expires_in=1800&token_type=Bearer"
    )
    state = client.save_implicit_redirect(redirect)
    assert state["access_token"] == "access1"
    assert state["refresh_token"] == "refresh1"
    assert state["api_server"] == "https://api.example/"
    assert state["expires_at"] > 0

    token_path = tmp_path / "tokens.json"
    assert (os.stat(token_path).st_mode & 0o777) == 0o600
    assert json.loads(token_path.read_text())["refresh_token"] == "refresh1"

    reloaded = _client(tmp_path)
    assert reloaded._state["refresh_token"] == "refresh1"


def test_token_refresh_rotates_refresh_token(tmp_path, monkeypatch):
    client = _client(tmp_path)
    client.save_implicit_redirect(
        "http://localhost/oauth#access_token=old&refresh_token=refresh1"
        "&api_server=https://api.example/&expires_in=1800"
    )
    calls = []

    class Response:
        status_code = 200

        @staticmethod
        def json():
            return {
                "access_token": "new_access",
                "refresh_token": "refresh2",
                "api_server": "https://api2.example/",
                "expires_in": 1800,
                "token_type": "Bearer",
            }

    def fake_post(url, params=None, timeout=None):
        calls.append((url, params, timeout))
        return Response()

    monkeypatch.setattr(questrade.requests, "post", fake_post)
    token = client._ensure_token(force=True)
    assert token == "new_access"
    assert calls == [
        (
            client.cfg.token_url,
            {"grant_type": "refresh_token", "refresh_token": "refresh1"},
            client.cfg.request_timeout_sec,
        )
    ]
    assert json.loads((tmp_path / "tokens.json").read_text())["refresh_token"] == "refresh2"


def test_authorize_url_contains_implicit_flow_parameters(tmp_path, monkeypatch):
    monkeypatch.setenv("QUESTRADE_CLIENT_ID", "cid-123")
    client = _client(tmp_path)
    url = client.authorize_url()
    query = parse_qs(urlsplit(url).query)
    assert query["client_id"] == ["cid-123"]
    assert query["response_type"] == ["token"]
    assert query["redirect_uri"] == ["http://localhost:8765/questrade/callback"]
    assert query["scope"] == ["read_acc"]


def test_holdings_store_returns_copies_and_current_tickers(tmp_path):
    client = _client(tmp_path)
    client._get_json = lambda path: {
        "/accounts": {"accounts": [{"number": "1", "status": "Active"}]},
        "/accounts/1/positions": {
            "positions": [{"symbol": "NVDA", "openQuantity": 4, "averageEntryPrice": 100.0}]
        },
    }[path]
    snapshot = client.fetch_holdings()
    store = questrade.HoldingsStore()
    assert not store.ready()
    assert store.tickers() == []
    store.update(snapshot)
    assert store.ready()
    assert store.tickers() == ["NVDA"]
    pos = store.get_position("nvda")
    assert pos["quantity"] == 4
    pos["quantity"] = 99
    assert store.get_position("NVDA")["quantity"] == 4


def test_active_tickers_overrides_general_only_when_questrade_store_is_ready(monkeypatch):
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location(
        "screener_service_under_test", Path(__file__).resolve().parents[1] / "screener.py"
    )
    screener = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(screener)

    monkeypatch.setattr(
        screener,
        "cfg",
        SimpleNamespace(
            questrade=SimpleNamespace(enabled=True),
            general=SimpleNamespace(tickers=["OLD"]),
        ),
    )
    monkeypatch.setattr(screener, "HOLDINGS", None)
    assert screener.active_tickers() == []

    class Store:
        @staticmethod
        def tickers():
            return ["NVDA", "AAPL"]

    monkeypatch.setattr(screener, "HOLDINGS", Store())
    assert screener.active_tickers() == ["NVDA", "AAPL"]

    monkeypatch.setattr(
        screener,
        "cfg",
        SimpleNamespace(
            questrade=SimpleNamespace(enabled=False),
            general=SimpleNamespace(tickers=["OLD"]),
        ),
    )
    assert screener.active_tickers() == ["OLD"]
