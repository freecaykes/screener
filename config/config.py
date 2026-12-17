"""Typed configuration loaded from a TOML file.

Usage (run from the repo root, like __main__.py does):
    from config import load_config

    cfg = load_config()                      # ./config.toml next to this file
    cfg = load_config("other.toml")          # explicit path
    # or: SCREENER_CONFIG=/path/to.toml python __main__.py

    agent = TickerAgent(cfg.llm.model, cfg.llm.temperature)
    for t in cfg.general.tickers: ...

Secrets are never read from the TOML. Put API keys in .env (the VS Code
launch config loads it) and use `cfg.llm.api_key` to read the right one.
"""
from __future__ import annotations
from functools import lru_cache

import os
import sys
import logging
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar, get_type_hints

if sys.version_info >= (3, 11):
    import tomllib
else:  # pyproject allows Python 3.10: `pip install tomli`
    import tomli as tomllib

try:  # optional: also honour .env when running outside the debugger
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.toml"
ENV_VAR = "SCREENER_CONFIG"

T = TypeVar("T")

DEFAULT_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GOOGLE_API_KEY",
    "xai": "XAI_API_KEY",
}


@dataclass(frozen=True)
class GeneralConfig:
    tickers: list[str] = field(default_factory=lambda: ["NOW"])
    logging_level: str = "WARN"
    notification_host: str = ""
    notification_topic: str = ""

    def __post_init__(self) -> None:
        if not self.tickers or not all(isinstance(t, str) and t for t in self.tickers):
            raise ValueError("general.tickers must be a non-empty list of strings")

        logging.basicConfig(
            level=self.logging_level.upper(),
            format='%(asctime)s,%(msecs)03d %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s',
            datefmt='%Y-%m-%dT%H:%M:%S'
        )


@dataclass(frozen=True)
class RuntimeConfig:
    news_poll_interval_sec: int = 300
    news_fetch_timeout_sec: int = 30
    news_limit: int = 5
    max_concurrent: int = 5
    intraday_enabled: bool = False
    intraday_interval: str = "1m"
    quote_poll_interval_sec: int = 60
    price_trigger_atr: float = 0.35
    price_trigger_pct: float = 0.5
    volume_trigger_rel: float = 2.0
    intraday_cooldown_sec: int = 300
    volume_profile_days: int = 20
    session_start: str = "09:35"
    session_end: str = "15:55"

    def __post_init__(self) -> None:
        for name in (
            "news_poll_interval_sec",
            "news_fetch_timeout_sec",
            "news_limit",
            "max_concurrent",
            "quote_poll_interval_sec",
            "intraday_cooldown_sec",
            "volume_profile_days",
        ):
            if getattr(self, name) < 1:
                raise ValueError("runtime.{name} must be >= 1")
        for name in ("price_trigger_atr", "price_trigger_pct", "volume_trigger_rel"):
            if getattr(self, name) <= 0:
                raise ValueError("runtime.{name} must be > 0")
        for name in ("session_start", "session_end"):
            value = getattr(self, name)
            try:
                hour, minute = (int(part) for part in value.split(":", 1))
            except (AttributeError, ValueError):
                raise ValueError("runtime.{name} must be HH:MM") from None
            if not (0 <= hour <= 23 and 0 <= minute <= 59):
                raise ValueError("runtime.{name} must be HH:MM")


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "google"
    model: str = "gemini-3.5-flash-lite"
    temperature: float = 0.0
    api_key_env: str = ""

    def __post_init__(self) -> None:
        if self.provider not in DEFAULT_KEY_ENV:
            raise ValueError("llm.provider must be one of {sorted(DEFAULT_KEY_ENV)}")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("llm.temperature must be between 0 and 2")

    @property
    def api_key_var(self) -> str:
        return self.api_key_env or DEFAULT_KEY_ENV[self.provider]

    @property
    def api_key(self) -> str:
        """Read the API key from the environment (.env), never from the TOML."""
        value = os.environ.get(self.api_key_var)
        if not value:
            raise RuntimeError("Environment variable {self.api_key_var} is not set")
        return value


@dataclass(frozen=True)
class IndicatorsConfig:
    history_period: str = "60d"
    ema_length: int = 20
    rsi_length: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bbands_length: int = 20
    bbands_std: float = 2.0

    def __post_init__(self) -> None:
        if self.macd_fast >= self.macd_slow:
            raise ValueError("indicators.macd_fast must be smaller than macd_slow")

    @property
    def macd_col(self) -> str:
        return "MACD_{self.macd_fast}_{self.macd_slow}_{self.macd_signal}"

    @property
    def macd_signal_col(self) -> str:
        return "MACDs_{self.macd_fast}_{self.macd_slow}_{self.macd_signal}"

    @property
    def bb_mid_col(self) -> str:
        return "BBM_{self.bbands_length}_{float(self.bbands_std)}"

    @property
    def bb_bandwidth_col(self) -> str:
        return "BBB_{self.bbands_length}_{float(self.bbands_std)}"


@dataclass(frozen=True)
class XGBoostConfig:
    history_period: str = "2y"
    min_rows: int = 100
    model_path: str = "xgboost_stock_delta_model.pkl"
    n_estimators: int = 300
    learning_rate: float = 0.05
    max_depth: int = 6
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    random_state: int = 42
    n_jobs: int = -1

    def __post_init__(self) -> None:
        if not 0 < self.subsample <= 1 or not 0 < self.colsample_bytree <= 1:
            raise ValueError("xgboost.subsample / colsample_bytree must be in (0, 1]")

    def model_params(self) -> dict[str, Any]:
        """Keyword args ready for `XGBRegressor(**cfg.xgboost.model_params())`."""
        return {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
        }

@dataclass(frozen=True)
class SignalConfig:
    require_validation: bool = True
    min_ev_r: float = 0.15                # need >= this expected R per trade after costs
    strong_ev_r: float = 0.5
    min_confidence: float = 0.28
    provisional_min_ev_r: float = 0.20    # incomplete intraday bars need stronger evidence
    earnings_blackout_cal_days: int = 14  # ~ the hold window: don't hold through earnings (relax if you want to)
    holding_gamma: float = 0.20
    holding_max_r: float = 3.0

    def __post_init__(self) -> None:
        for name in (
            "min_ev_r",
            "strong_ev_r",
            "earnings_blackout_cal_days",
            "min_confidence",
            "provisional_min_ev_r",
            "holding_gamma",
            "holding_max_r",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"signal.{name} must be >= 0")


@dataclass(frozen=True)
class QuestradeConfig:
    enabled: bool = False
    client_id_env: str = "QUESTRADE_CLIENT_ID"
    client_secret_env: str = "QUESTRADE_CLIENT_SECRET"
    redirect_uri: str = "http://localhost:8765/questrade/callback"
    scopes: str = "read_acc"
    account_id: str = ""
    refresh_interval_sec: int = 300
    request_timeout_sec: int = 10
    token_path: str = "questrade_tokens.json"
    auth_url: str = "https://login.questrade.com/oauth2/authorize"
    token_url: str = "https://login.questrade.com/oauth2/token"

    def __post_init__(self) -> None:
        if self.refresh_interval_sec < 1:
            raise ValueError("questrade.refresh_interval_sec must be >= 1")
        if self.request_timeout_sec <= 0:
            raise ValueError("questrade.request_timeout_sec must be > 0")

    @property
    def client_id(self) -> str:
        return os.environ.get(self.client_id_env, "").strip()

    @property
    def client_secret(self) -> str:
        return os.environ.get(self.client_secret_env, "").strip()


@dataclass(frozen=True)
class Config:
    general: GeneralConfig = field(default_factory=GeneralConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    indicators: IndicatorsConfig = field(default_factory=IndicatorsConfig)
    xgboost: XGBoostConfig = field(default_factory=XGBoostConfig)
    signals: SignalConfig = field(default_factory=SignalConfig)
    questrade: QuestradeConfig = field(default_factory=QuestradeConfig)


def _build(cls: type[T], raw: dict[str, Any], path: str = "") -> T:
    """Recursively build a dataclass from a dict, rejecting unknown keys."""
    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise KeyError("Unknown config key(s) in [{path or cls.__name__}]: {sorted(unknown)}")

    kwargs: dict[str, Any] = {}
    for name, value in raw.items():
        ftype = hints[name]
        if is_dataclass(ftype) and isinstance(value, dict):
            kwargs[name] = _build(ftype, value, "{path}.{name}" if path else name)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """Read a TOML file and return a validated, immutable Config."""
    config_path = Path(path or os.environ.get(ENV_VAR) or DEFAULT_CONFIG_PATH)
    if not config_path.is_file():
        raise FileNotFoundError("Config file not found: {config_path}")
    with config_path.open("rb") as fh:
        raw = tomllib.load(fh)
    
    return _build(Config, raw)

@lru_cache(maxsize=1)
def get_config() -> Config:
    return load_config()


if __name__ == "__main__":
    logging.info(load_config())
