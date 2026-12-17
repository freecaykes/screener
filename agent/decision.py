"""
agent/decision.py -- BUY / SELL / HOLD for long-only swing cycles, with every number traceable.

Every day has a SETUP: the best-matching of pullback_buy / breakout_buy / rally_sell / breakdown_sell
(train/setups.py), with a match score from 0 to 1 (1 = the strict rule is fully met) and a list of what is
missing. How much a partial match is worth is decided by evidence, not assumed: the probability below
is anchored on what days with that setup AND that level of match have actually done on your tickers.
(Without a setup at all, i.e. missing data, the signal is HOLD.)

  BUY       a long entry (or add) in pullback_buy / breakout_buy.
  SELL      the nearest confirmed swing high was rejected: exit the long if held. This is the only sell;
            the system never shorts, so rally_sell / breakdown_sell are exit/avoid context only.
  HOLD      no action (also used for watch-list rows that are not validated or lack room to resistance).

  p_final   probability the swing cycle is profitable (resistance reached before stop / trend break /
            time cap), from train/setup_model.predict_final (layered evidence, each layer weighted by
            how much out-of-sample support it has)
  news      the LLM reads the headlines IN THE CONTEXT of the setup (is the dip noise or lasting damage?
            is there a real catalyst behind the breakout?) and returns sentiment / thesis / materiality
            plus an explicit recommendation.
              - action: the recommendation is authoritative. BUY permits a long entry (technicals and EV
                        still gate it); HOLD blocks a new long; SELL exits the long if held. The model
                        already weighs materiality, so no extra materiality threshold is applied here.
              - shift : otherwise news moves p in log-odds by  gamma * (direction * sentiment * strength).
                        gamma starts from a weak prior and is learned from this agent's own logged calls
                        once their cycle outcomes are known (refit_news).
  EV        = p * avg_win_R + (1 - p) * avg_nonwin_R - cost_R   (in R = units of the stop distance)
  signal    = BUY when EV >= cfg.signals.min_ev_r and the setup is validated; STRONG when EV >= cfg.signals.strong_ev_r.

"Validated" means a setup has out-of-sample evidence behind it: either the rule beat entering on a random
day, or the model ranked outcomes within the setup (train/setup_model.py). Without that the setup is still
REPORTED (with its stop, target and time limit, as a watch-list alert) but the signal stays HOLD.
Set cfg.signals.require_validation = False to act on unvalidated setups -- then you are relying on rules and
history that may owe their record to hindsight selection of the tickers.

decide() is pure (no I/O) so it can be unit-tested and replayed in a backtest.
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from typing import Callable, Optional
import logging

import numpy as np
import pandas as pd

from train import features, resistance, setups
from config import get_config

cfg = get_config()


LOG_PATH = "signal_log.jsonl"
PARAMS_PATH = "decision_params.json"

# ---- prior for the news weight (log-odds shift per +1.0 of aligned news strength) --
GAMMA_PRIOR_MEAN = 0.15
GAMMA_PRIOR_SD = 0.40             # wide: we don't know; logged outcomes override this
GAMMA_MAX = 1.5

DEFAULT_PARAMS = {"news_gamma": GAMMA_PRIOR_MEAN, "news_gamma_sd": GAMMA_PRIOR_SD, "n": 0, "source": "prior"}

_BUYS = tuple(setups.ENTRY_SETUPS)
_LAST_RECORD: dict[tuple, tuple[float, str, str]] = {}


def _sigmoid(z): return 1.0 / (1.0 + math.exp(-z))
def _logit(p): p = min(max(p, 1e-3), 1 - 1e-3); return math.log(p / (1 - p))


# ---------------------------------------------------------------------------
# News in the context of a setup (pure)
# ---------------------------------------------------------------------------
def news_effect(setup: str, news: Optional[dict]) -> dict:
    """Turn the LLM's structured reading into the action it implies plus a log-odds strength.

    news = {"sentiment": -1..1, "thesis": "improved"|"intact"|"damaged"|"unclear",
            "materiality": 0..1, "recommendation": "BUY"|"SELL"|"HOLD"}
    strength = direction * sentiment * (0.5 + 0.5 * materiality): positive when the news SUPPORTS the trade.
    The recommendation is authoritative: BUY permits an entry, HOLD blocks one, SELL exits. No materiality
    threshold is applied -- the model already weighed materiality when choosing the recommendation.
    A missing/invalid recommendation is ignored (it neither blocks nor triggers a trade).
    """
    if not news:
        return {"strength": 0.0, "recommendation": None, "sell_exit": False, "block_buy": False, "why": ""}
    d = 1.0 if setup in _BUYS else -1.0
    sent = float(np.clip(news.get("sentiment", 0.0), -1.0, 1.0))
    mat = float(np.clip(news.get("materiality", 0.0), 0.0, 1.0))
    rec = str(news.get("recommendation") or "").strip().upper()
    if rec not in ("BUY", "SELL", "HOLD"):
        rec = None
    sell_exit = rec == "SELL"
    block_buy = bool(d > 0 and rec in ("SELL", "HOLD"))
    why = ""
    if sell_exit:
        why = "news recommends SELL -- exit the long if held"
    elif block_buy:
        why = f"news recommends {rec}; not buying"
    return {
        "strength": d * sent * (0.5 + 0.5 * mat),
        "recommendation": rec,
        "sell_exit": sell_exit,
        "block_buy": block_buy,
        "why": why,
    }


def apply_holding(
    p_info: Optional[dict],
    position: Optional[dict],
    last_close: Optional[float],
    atr_pct: Optional[float],
) -> Optional[dict]:
    """Shift the model probability by the position's unrealized cushion, in log-odds.

    A position already in profit gets a small positive shift; one underwater gets a small negative
    shift. The size is capped by cfg.signals.holding_max_r and scaled by holding_gamma, so this is a
    transparent policy adjustment -- the trained XGBoost feature set is untouched.
    """
    if not p_info or not position or last_close is None or atr_pct is None:
        return p_info
    try:
        avg_entry = float(position.get("average_entry_price"))
        last_close = float(last_close)
        atr_pct = float(atr_pct)
    except (TypeError, ValueError):
        return p_info
    if not np.isfinite(avg_entry) or avg_entry <= 0:
        return p_info
    if not np.isfinite(last_close) or not np.isfinite(atr_pct) or atr_pct <= 0:
        return p_info
    stop_dist = last_close * setups.SL_ATR * atr_pct / 100.0
    if stop_dist <= 0:
        return p_info
    unrealized_R = (last_close - avg_entry) / stop_dist
    clipped = float(np.clip(unrealized_R, -cfg.signals.holding_max_r, cfg.signals.holding_max_r))
    shift = float(cfg.signals.holding_gamma) * clipped
    out = dict(p_info)
    out["p_technical"] = float(p_info["p_final"])
    out["holding_shift"] = shift
    out["p_final"] = float(np.clip(_sigmoid(_logit(float(p_info["p_final"])) + shift), 0.01, 0.99))
    return out


# ---------------------------------------------------------------------------
# The decision (pure)
# ---------------------------------------------------------------------------
def _hold(reason: str, **extra) -> dict:
    return {"signal": "HOLD", "confidence": 0.0, "score": 0.0, "detail": {"reason": reason, **extra}}


def decide(
    *,
    setup: str,
    p_info: Optional[dict],
    atr_pct: Optional[float],
    last_close: Optional[float],
    as_of=None,
    news: Optional[dict] = None,
    params: Optional[dict] = None,
    days_to_earn: Optional[float] = None,
    match: float = 1.0,
    hard: bool = True,
    gaps: Optional[list] = None,
    intraday: bool = False,
    bar_complete: bool = True,
    price_reaction: Optional[dict] = None,
    resistance: Optional[float] = None,
    next_resistance: Optional[float] = None,
    room_R: Optional[float] = None,
    at_new_high: bool = False,
    resistance_rejected: bool = False,
    position: Optional[dict] = None,
) -> dict:
    """Return {'signal', 'confidence', 'score', 'detail'} for a long-only swing advisory.

    BUY  : a validated long entry with positive expected R.
    SELL : the nearest confirmed resistance was rejected -- exit the long if held (also "avoid").
    HOLD : no action. The system never shorts, so bearish patterns are exit/avoid context only.

    confidence = P(profitable cycle) after news; score = expected R per trade after costs.
    `resistance` is the nearest confirmed swing high above price; `room_R` is the reward to it in
    stop distances. When no resistance exists (`at_new_high`) the plan falls back to TP_ATR.
    `position` is the account holding; its average entry price shifts p_info via apply_holding.
    """
    params = params or DEFAULT_PARAMS
    if not setup:
        return _hold("no setup available (data missing)")
    if atr_pct is None or not np.isfinite(atr_pct) or atr_pct <= 0 or last_close is None:
        return _hold("no volatility estimate (indicators unavailable)", setup=setup)
    if position and p_info is not None and "p_technical" not in p_info:
        p_info = apply_holding(p_info, position, last_close, atr_pct)

    provisional = bool(intraday or not bar_complete)
    rr_fallback = setups.TP_ATR / setups.SL_ATR
    stop = float(last_close * (1.0 - setups.SL_ATR * atr_pct / 100.0))
    if resistance is not None and np.isfinite(resistance) and resistance > last_close:
        target = float(resistance)
    else:
        target = float(last_close * (1.0 + setups.TP_ATR * atr_pct / 100.0))
    target_pct = (target / last_close - 1.0) * 100.0
    rr = target_pct / (setups.SL_ATR * atr_pct) if atr_pct > 0 else rr_fallback
    plan = {
        "entry_ref": round(float(last_close), 4),
        "stop": round(stop, 4),
        "target": round(target, 4),
        "stop_pct": round(setups.SL_ATR * atr_pct, 2),
        "target_pct": round(float(target_pct), 2),
        "rr": round(float(rr), 2),
        "resistance": None if resistance is None or not np.isfinite(resistance) else round(float(resistance), 4),
        "next_resistance": None if next_resistance is None or not np.isfinite(next_resistance) else round(float(next_resistance), 4),
        "room_R": None if room_R is None or not np.isfinite(room_R) else round(float(room_R), 2),
        "at_new_high": bool(at_new_high),
        "resistance_rejected": bool(resistance_rejected),
        "max_hold_date": setups.add_trading_days(as_of, setups.MAX_CYCLE_BARS + 1).date().isoformat() if as_of else None,
    }
    bucket = (p_info or {}).get("bucket") or ("hard" if hard else ("close" if match >= 0.9 else ("partial" if match >= 0.75 else "weak")))
    alert = bucket in ("hard", "close")   # partial / weak matches are context, not alerts
    base = {"setup": setup, "direction": 1, "plan": plan, "rr": round(float(rr), 2),
            "match": round(float(match), 3), "hard": bool(hard), "bucket": bucket,
            "gaps": list(gaps or []), "provisional": provisional,
            "bar_complete": bool(bar_complete), "price_reaction": dict(price_reaction or {}),
            "holding": dict(position or {})}

    # Computed before any early exit so that blocked setups are still LOGGED with their probability and
    # news reading: you can later check whether the LLM's call and the blackout actually helped, and the
    # news weight is not learned only from the trades that happened to pass.
    eff = news_effect(setup, news)
    gamma = float(params["news_gamma"])
    log_fields = {}
    if p_info is not None:
        log_fields = {"p_pre_news": round(float(p_info["p_final"]), 3), "news": news,
                      "news_strength": round(eff["strength"], 3),
                      "p_technical": round(float(p_info.get("p_technical", p_info["p_final"])), 3),
                      "holding_shift": round(float(p_info.get("holding_shift", 0.0)), 3),
                      "llm_recommendation": eff["recommendation"], "ev_R": None}

    # Exit first: a rejected resistance is a SELL regardless of any entry probability.
    if resistance_rejected:
        detail = {**base, **log_fields, "watch": False,
                  "reason": f"resistance {plan['resistance']} rejected; exit the long if held"}
        return {"signal": "SELL", "confidence": 0.0, "score": 0.0, "detail": detail}

    # An explicit SELL recommendation is an exit: the model already weighed the news' materiality.
    if eff["sell_exit"]:
        detail = {**base, **log_fields, "watch": False,
                  "reason": f"LLM recommends SELL; exit the long if held"}
        return {"signal": "SELL", "confidence": 0.0, "score": 0.0, "detail": detail}

    # The bearish patterns are exit/avoid context, never short entries.
    if setup not in _BUYS:
        return _hold(f"{setup} is an exit/avoid pattern; this system does not short", **base, **log_fields, watch=False)

    # Earnings blackout blocks new buys, not exits.
    if days_to_earn is not None and np.isfinite(days_to_earn) and 0 <= days_to_earn <= cfg.signals.earnings_blackout_cal_days:
        return _hold(f"earnings in {days_to_earn:.0f} day(s): inside the {setups.MAX_CYCLE_BARS}-bar cycle", **base, **log_fields, watch=alert)
    if p_info is None:
        return _hold("setup active but no model/evidence available", **base, watch=alert)
    if eff["block_buy"]:
        return _hold(eff["why"], **base, **log_fields, watch=alert)

    p_pre = float(p_info["p_final"])
    p = _sigmoid(_logit(p_pre) + gamma * eff["strength"])

    cost_r = setups.COST_PCT / (setups.SL_ATR * atr_pct)
    r_win = float(p_info.get("r_win", rr))
    r_nw = float(p_info.get("r_nonwin", -1.0))
    ev = p * r_win + (1 - p) * r_nw - cost_r
    validated = bool(p_info.get("validated", False)) or not cfg.signals.require_validation

    detail = {
        **base,
        "p_any": round(p_info["p_any"], 3), "p_group": round(p_info["p_group"], 3),
        "p_model": None if not np.isfinite(p_info["p_cal"]) else round(p_info["p_cal"], 3),
        "setup_trust": round(p_info["setup_trust"], 2), "model_trust": round(p_info["model_trust"], 2),
        "p_pre_news": round(p_pre, 3), "p_final": round(p, 3),
        "p_technical": round(float(p_info.get("p_technical", p_pre)), 3),
        "holding_shift": round(float(p_info.get("holding_shift", 0.0)), 3),
        "news": news, "news_strength": round(eff["strength"], 3),
        "llm_recommendation": eff["recommendation"],
        "gamma": round(gamma, 3),
        "gamma_source": params.get("source", "prior") + (f" (n={params['n']})" if params.get("n") else ""),
        "r_win": round(r_win, 3), "r_nonwin": round(r_nw, 3),
        "cost_R": round(cost_r, 3), "ev_R": round(ev, 3),
        "validated": validated, "watch": False,
    }

    if room_R is not None and np.isfinite(room_R) and room_R < setups.MIN_REWARD_R and not at_new_high:
        detail.update(reason=f"only {room_R:.2f}R of room to resistance (needs {setups.MIN_REWARD_R:g}R)", watch=False)
        return {"signal": "HOLD", "confidence": round(p, 3), "score": round(ev, 3), "detail": detail}

    min_ev = cfg.signals.min_ev_r if bar_complete else max(
        cfg.signals.min_ev_r, cfg.signals.provisional_min_ev_r
    )
    if provisional and bucket not in ("hard", "close"):
        detail.update(reason=f"provisional setup is only {bucket}; waiting for a closer match", watch=False)
        return {"signal": "HOLD", "confidence": round(p, 3), "score": round(ev, 3), "detail": detail}

    if ev >= min_ev and p >= cfg.signals.min_confidence and validated:
        strong = ev >= cfg.signals.strong_ev_r
        label = ("STRONG_" if strong else "") + "BUY"
        return {"signal": label, "confidence": round(p, 3), "score": round(ev, 3), "detail": detail}

    form = "fully formed" if hard else f"{int(match * 100)}% formed ({bucket})"
    why = (f"{setup} {form}, but this kind of day is not validated out-of-sample (evidence too thin to act on)" if not validated
           else f"expected value {ev:+.2f}R is below the {min_ev:g}R {'provisional ' if provisional else ''}bar")
    detail.update(reason=why, watch=alert)
    return {"signal": "HOLD", "confidence": round(p, 3), "score": round(ev, 3), "detail": detail}


# ---------------------------------------------------------------------------
# Parameters + shadow log
# ---------------------------------------------------------------------------
def load_params(path: str = PARAMS_PATH) -> dict:
    params = dict(DEFAULT_PARAMS)
    try:
        with open(path) as f:
            params.update(json.load(f))
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    return params


def save_params(params: dict, path: str = PARAMS_PATH) -> None:
    with open(path, "w") as f:
        json.dump(params, f, indent=2)


def record(state: dict, out: dict, path: str = LOG_PATH) -> None:
    """Append a decision to the shadow log (only when a setup was active and had a probability).
    Never raises: logging must not break a run. Outcomes are labelled later from price history,
    so even calls that were HOLD teach the news weight."""
    d = out.get("detail", {})
    if "p_pre_news" not in d:
        return
    try:
        complete = bool(d.get("bar_complete", True))
        key = (state.get("ticker"), d.get("setup"), d.get("direction"))
        now = time.time()
        previous = _LAST_RECORD.get(key)
        if not complete and previous:
            age, last_signal, last_bucket = previous
            if (
                out["signal"] == last_signal
                and d.get("bucket") == last_bucket
                and now - age < cfg.runtime.intraday_cooldown_sec
            ):
                return
        _LAST_RECORD[key] = (now, out["signal"], d.get("bucket"))

        news = d.get("news") or {}
        holding = d.get("holding") or {}
        row = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "ticker": state.get("ticker"), "as_of": state.get("as_of"),
            "as_of_ts": state.get("as_of_ts"),
            "trigger": state.get("trigger"),
            "bar_complete": complete,
            "provisional": bool(d.get("provisional", not complete)),
            "setup": d["setup"], "direction": d["direction"], "atr_pct": state.get("indicators", {}).get("atr_pct"),
            "match": d.get("match"), "hard": d.get("hard"), "bucket": d.get("bucket"),
            "resistance": (d.get("plan") or {}).get("resistance"),
            "next_resistance": (d.get("plan") or {}).get("next_resistance"),
            "room_R": (d.get("plan") or {}).get("room_R"),
            "at_new_high": (d.get("plan") or {}).get("at_new_high"),
            "resistance_rejected": bool((d.get("plan") or {}).get("resistance_rejected", False)),
            "p_pre_news": d["p_pre_news"], "p_technical": d.get("p_technical"),
            "holding_shift": d.get("holding_shift"), "news_strength": d["news_strength"],
            "average_entry_price": holding.get("average_entry_price"),
            "quantity": holding.get("quantity"),
            "unrealized_pct": holding.get("unrealized_pct"),
            "unrealized_R": holding.get("unrealized_R"),
            "sentiment": news.get("sentiment"), "thesis": news.get("thesis"), "materiality": news.get("materiality"),
            "recommendation": news.get("recommendation"),
            "headline": (state.get("headlines") or [""])[0][:160],
            "price_reaction": state.get("price_reaction") or {},
            "signal": out["signal"], "ev_R": d.get("ev_R"), "reason": d.get("reason", "")[:120],
        }
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
    except Exception as e:
        print(f"   ⚠️  could not write decision log: {e}")


def read_log(path: str = LOG_PATH) -> list[dict]:
    rows: list[dict] = []
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    except FileNotFoundError:
        pass
    return rows


# ---------------------------------------------------------------------------
# Learning the news weight from the agent's own matured calls
# ---------------------------------------------------------------------------
def label_outcomes(rows: list[dict], fetch: Callable[[str], pd.DataFrame]) -> list[dict]:
    """Attach the swing-cycle outcome (y) of each logged long entry, using the SAME rules as training.

    Only long entry setups are scored; bearish rows are exit/avoid context and never trades. Skipped:
    rows whose cycle isn't complete, and rows that overlap an already-kept row for the same ticker
    (consecutive days share most of their outcome window).
    """
    uniq: dict[tuple, dict] = {}
    for r in rows:  # newest log entry wins for the same ticker/day/setup
        if (r.get("setup") not in setups.ENTRY_SETUPS or r.get("direction", 1) < 0
                or r.get("signal") == "SELL"):
            continue
        uniq[(r.get("ticker"), r.get("as_of"), r.get("setup"))] = r
    ordered = sorted(uniq.values(), key=lambda r: (str(r.get("ticker")), str(r.get("as_of"))))

    ohlc: dict[str, Optional[pd.DataFrame]] = {}
    last_kept: dict[str, int] = {}
    out: list[dict] = []
    for r in ordered:
        if not r.get("bar_complete", True):
            continue
        tkr = r.get("ticker")
        if tkr not in ohlc:
            try:
                df = fetch(tkr)
                ohlc[tkr] = df if df is not None and not df.empty else None
            except Exception as e:
                logging.info(f"   could not fetch prices for {tkr}: {e}")
                ohlc[tkr] = None
        df = ohlc[tkr]
        atr_pct = r.get("atr_pct")
        if df is None or not r.get("as_of") or atr_pct is None:
            continue
        i = int(df.index.get_indexer([pd.Timestamp(r["as_of"])])[0])
        if i < 0:
            continue
        if tkr in last_kept and i - last_kept[tkr] < setups.MAX_CYCLE_BARS:
            continue
        rf = resistance.resistance_frame(df, setups.atr(df), setups.RESISTANCE_PIVOT_K)
        ema50 = df["Close"].ewm(span=50, adjust=False, min_periods=50).mean().to_numpy(float)
        res = setups.cycle_outcome(
            df["Open"].to_numpy(float), df["High"].to_numpy(float), df["Low"].to_numpy(float),
            df["Close"].to_numpy(float), float(atr_pct), i,
            rf["resistance"].to_numpy(float), rf["next_resistance"].to_numpy(float), ema50,
        )
        if res is None:
            continue  # cycle hasn't played out yet
        last_kept[tkr] = i
        out.append({**r, "y": res[0], "R": res[1], "bars": res[2], "exit_reason": res[3]})
    return out


def posterior_gamma(x: np.ndarray, y: np.ndarray, offset: np.ndarray, prior_mean: float, prior_sd: float) -> tuple[float, float]:
    """Bayesian logistic regression with a fixed offset: P(y) = sigmoid(offset + gamma * x),
    gamma ~ N(prior_mean, prior_sd^2). Newton's method. Returns (posterior mean, posterior sd).
    With few outcomes it stays at the prior; with many it follows the data."""
    g = float(prior_mean)
    for _ in range(50):
        q = 1.0 / (1.0 + np.exp(-(offset + g * x)))
        grad = float(np.sum(x * (y - q))) - (g - prior_mean) / prior_sd ** 2
        hess = -float(np.sum(x * x * q * (1 - q))) - 1.0 / prior_sd ** 2
        step = grad / hess
        g -= step
        if abs(step) < 1e-9:
            break
    return g, math.sqrt(1.0 / -hess)


def refit_news(log_path: str = LOG_PATH, params_path: str = PARAMS_PATH,
               fetch: Optional[Callable[[str], pd.DataFrame]] = None) -> dict:
    """Update the news weight from logged setups whose outcomes are now known. Safe to call anytime."""
    fetch = fetch or (lambda t: features.fetch_history(t, "2y"))
    params = load_params(params_path)
    try:
        labeled = label_outcomes(read_log(log_path), fetch)
    except Exception as e:
        logging.info(f"  news refit skipped: {type(e).__name__}: {e}")
        return params
    labeled = [r for r in labeled if r.get("p_pre_news") and r.get("news_strength") is not None]
    if not labeled:
        return params
    x = np.array([r["news_strength"] for r in labeled], float)
    y = np.array([r["y"] for r in labeled], float)
    off = np.array([_logit(r["p_pre_news"]) for r in labeled], float)
    mean, sd = posterior_gamma(x, y, off, GAMMA_PRIOR_MEAN, GAMMA_PRIOR_SD)
    params.update(news_gamma=float(np.clip(mean, 0.0, GAMMA_MAX)),  # never invert the LLM's sign
                  news_gamma_sd=float(sd), n=len(labeled), source="learned",
                  updated=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    save_params(params, params_path)
    return params
