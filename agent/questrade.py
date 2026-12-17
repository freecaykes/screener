from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit

import requests

from config import QuestradeConfig, get_config


class QuestradeError(RuntimeError):
    pass


class QuestradeAuthError(QuestradeError):
    pass


class QuestradeAPIError(QuestradeError):
    pass


class QuestradeEmptyHoldingsError(QuestradeError):
    pass


_EQUITY_SYMBOL_RE = re.compile(r"[A-Z][A-Z0-9.\-]*")


def _to_float(value, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _load_token_state(path: str) -> dict | None:
    try:
        with open(path) as f:
            state = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    return state if isinstance(state, dict) else None


def _save_token_state(path: str, state: dict) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".questrade_tokens.", dir=directory, text=True)
    try:
        os.chmod(tmp, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(state, f)
        os.replace(tmp, path)
        os.chmod(path, 0o600)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


@dataclass(frozen=True)
class HoldingsSnapshot:
    account_id: str
    tickers: tuple[str, ...]
    positions: dict[str, dict]
    fetched_at: float


class QuestradeClient:
    def __init__(self, cfg: QuestradeConfig):
        self.cfg = cfg
        self._state = _load_token_state(cfg.token_path) or {}

    def authorize_url(self) -> str:
        if not self.cfg.client_id:
            raise QuestradeAuthError(f"{self.cfg.client_id_env} is not set")
        params = {
            "client_id": self.cfg.client_id,
            "response_type": "token",
            "redirect_uri": self.cfg.redirect_uri,
        }
        if self.cfg.scopes:
            params["scope"] = self.cfg.scopes
        sep = "&" if "?" in self.cfg.auth_url else "?"
        return self.cfg.auth_url + sep + urlencode(params)

    def save_implicit_redirect(self, url: str) -> dict:
        parts = urlsplit(url)
        raw = parts.fragment or parts.query
        params = dict(parse_qsl(raw, keep_blank_values=False))
        access = params.get("access_token")
        refresh = params.get("refresh_token")
        api_server = params.get("api_server")
        if not access or not refresh or not api_server:
            raise QuestradeAuthError(
                "redirect URL did not contain access_token, refresh_token and api_server"
            )
        expires_in = _to_float(params.get("expires_in"), 1800.0)
        self._state = {
            "access_token": access,
            "refresh_token": refresh,
            "api_server": api_server,
            "token_type": params.get("token_type") or "Bearer",
            "expires_at": time.time() + max(expires_in - 60.0, 0.0),
        }
        _save_token_state(self.cfg.token_path, self._state)
        return dict(self._state)

    def _refresh(self) -> None:
        refresh_token = str(self._state.get("refresh_token") or "").strip()
        if not refresh_token:
            raise QuestradeAuthError(
                f"no Questrade refresh token in {self.cfg.token_path}; "
                "run `python -m agent.questrade auth`"
            )
        try:
            resp = requests.post(
                self.cfg.token_url,
                params={"grant_type": "refresh_token", "refresh_token": refresh_token},
                timeout=self.cfg.request_timeout_sec,
            )
        except requests.RequestException as e:
            raise QuestradeAuthError(
                f"Questrade token refresh request failed: {type(e).__name__}"
            ) from None
        if resp.status_code >= 400:
            raise QuestradeAuthError(
                f"Questrade token refresh failed with HTTP {resp.status_code}"
            )
        try:
            payload = resp.json()
        except ValueError:
            raise QuestradeAuthError("Questrade token refresh returned invalid JSON") from None
        access = payload.get("access_token")
        api_server = payload.get("api_server")
        if not access or not api_server:
            raise QuestradeAuthError(
                "Questrade token refresh response was missing access_token/api_server"
            )
        new_refresh = payload.get("refresh_token") or refresh_token
        expires_in = _to_float(payload.get("expires_in"), 1800.0)
        self._state = {
            "access_token": str(access),
            "refresh_token": str(new_refresh),
            "api_server": str(api_server),
            "token_type": str(payload.get("token_type") or "Bearer"),
            "expires_at": time.time() + max(expires_in - 60.0, 0.0),
        }
        _save_token_state(self.cfg.token_path, self._state)

    def _ensure_token(self, force: bool = False) -> str:
        access = str(self._state.get("access_token") or "")
        expires_at = _to_float(self._state.get("expires_at"), 0.0)
        if not force and access and time.time() < expires_at:
            return access
        self._refresh()
        return str(self._state["access_token"])

    def _api_base(self) -> str:
        server = str(self._state.get("api_server") or "").rstrip("/")
        if not server:
            raise QuestradeAuthError(
                "Questrade api_server is not available; run `python -m agent.questrade auth`"
            )
        if server.endswith("/v1"):
            server = server[:-3]
        return server + "/v1"

    def _get_json(self, path: str) -> dict:
        for attempt in range(2):
            token = self._ensure_token(force=attempt > 0)
            try:
                resp = requests.get(
                    self._api_base() + path,
                    headers={"Authorization": f"Bearer {token}"},
                    timeout=self.cfg.request_timeout_sec,
                )
            except requests.RequestException as e:
                raise QuestradeAPIError(
                    f"Questrade GET {path} failed: {type(e).__name__}"
                ) from None
            if resp.status_code == 401:
                if attempt == 0:
                    continue
                raise QuestradeAuthError("Questrade rejected the access token after refresh")
            if resp.status_code >= 400:
                raise QuestradeAPIError(
                    f"Questrade GET {path} failed with HTTP {resp.status_code}"
                )
            try:
                payload = resp.json()
            except ValueError:
                raise QuestradeAPIError(f"Questrade GET {path} returned invalid JSON") from None
            if not isinstance(payload, dict):
                raise QuestradeAPIError(f"Questrade GET {path} returned an unexpected payload")
            return payload
        raise QuestradeAuthError("Questrade authorization failed")

    def _select_account(self, accounts: list[dict]) -> dict:
        if not accounts:
            raise QuestradeAPIError("Questrade account list is empty")
        if self.cfg.account_id:
            target = str(self.cfg.account_id).strip()
            for acct in accounts:
                if str(acct.get("number")) == target:
                    return acct
            raise QuestradeAPIError(f"Configured Questrade account {target} not found")
        active = [
            a for a in accounts if str(a.get("status", "")).lower() == "active"
        ] or list(accounts)
        for acct in active:
            if acct.get("isPrimary"):
                return acct
        return active[0]

    def fetch_holdings(self) -> HoldingsSnapshot:
        accounts_resp = self._get_json("/accounts")
        accounts = accounts_resp.get("accounts")
        if not isinstance(accounts, list):
            raise QuestradeAPIError("Questrade /accounts response missing accounts")
        account = self._select_account(accounts)
        account_id = str(account.get("number"))
        positions_resp = self._get_json(f"/accounts/{account_id}/positions")
        raw_positions = positions_resp.get("positions")
        if not isinstance(raw_positions, list):
            raise QuestradeAPIError("Questrade positions response missing positions")

        positions: dict[str, dict] = {}
        for raw in raw_positions:
            if not isinstance(raw, dict):
                continue
            symbol = str(raw.get("symbol") or "").strip().upper()
            if not _EQUITY_SYMBOL_RE.fullmatch(symbol):
                continue
            qty = _to_float(raw.get("openQuantity"), 0.0)
            if qty <= 0:
                continue
            avg = _to_float(raw.get("averageEntryPrice"), float("nan"))
            if not math.isfinite(avg) or avg <= 0:
                continue
            existing = positions.get(symbol)
            if existing:
                total_qty = existing["quantity"] + qty
                existing["average_entry_price"] = (
                    existing["average_entry_price"] * existing["quantity"] + avg * qty
                ) / total_qty
                existing["quantity"] = total_qty
            else:
                positions[symbol] = {
                    "symbol": symbol,
                    "quantity": qty,
                    "average_entry_price": avg,
                }
            current_price = _to_float(raw.get("currentPrice"), float("nan"))
            if math.isfinite(current_price):
                positions[symbol]["current_price"] = current_price
            open_pnl = _to_float(raw.get("openPnl"), float("nan"))
            if math.isfinite(open_pnl):
                positions[symbol]["open_pnl"] = open_pnl

        if not positions:
            raise QuestradeEmptyHoldingsError("Questrade returned no open long positions")
        return HoldingsSnapshot(
            account_id=account_id,
            tickers=tuple(sorted(positions)),
            positions=positions,
            fetched_at=time.time(),
        )


class HoldingsStore:
    def __init__(self) -> None:
        self._snapshot: HoldingsSnapshot | None = None

    def update(self, snapshot: HoldingsSnapshot) -> None:
        self._snapshot = snapshot

    def snapshot(self) -> HoldingsSnapshot | None:
        return self._snapshot

    def ready(self) -> bool:
        return self._snapshot is not None

    def tickers(self) -> list[str]:
        snapshot = self._snapshot
        return list(snapshot.tickers) if snapshot else []

    def get_position(self, symbol: str) -> dict | None:
        snapshot = self._snapshot
        if snapshot is None:
            return None
        position = snapshot.positions.get(str(symbol).strip().upper())
        return dict(position) if position else None


def cli(argv: list[str] | None = None) -> None:
    cfg = get_config()
    parser = argparse.ArgumentParser(prog="questrade-auth")
    sub = parser.add_subparsers(dest="command", required=True)
    auth_parser = sub.add_parser("auth", help="save tokens from an implicit-grant redirect")
    auth_parser.add_argument("--redirect-url", default=None)
    sub.add_parser("positions", help="print current Questrade holdings")
    args = parser.parse_args(argv)

    client = QuestradeClient(cfg.questrade)
    if args.command == "auth":
        redirect_url = args.redirect_url
        if not redirect_url:
            print(
                "Open this URL in a browser, authorize, then paste the full redirected URL "
                "(including the #...):"
            )
            print(client.authorize_url())
            redirect_url = input("Redirected URL: ").strip()
        client.save_implicit_redirect(redirect_url)
        print(f"Saved Questrade tokens to {cfg.questrade.token_path}")
    elif args.command == "positions":
        snapshot = client.fetch_holdings()
        print(f"Account {snapshot.account_id}: {len(snapshot.tickers)} open long position(s)")
        for symbol in snapshot.tickers:
            position = snapshot.positions[symbol]
            print(
                f"{symbol}: qty {position['quantity']:g} @ "
                f"avg {position['average_entry_price']:.2f}"
            )


if __name__ == "__main__":
    cli()
