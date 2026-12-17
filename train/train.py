# =============================================================================
# TRAIN / LOAD THE SETUP MODEL
# =============================================================================
# The app is long-only: it buys pullback_buy / breakout_buy on the tickers YOU list (nothing else
# is trained on). rally_sell / breakdown_sell are detected only as exit/avoid context.
# This module learns, from those tickers' own history, how likely each long entry is to complete a
# profitable swing cycle -- sell into resistance, or leave on the stop / trend break / time cap
# (train/setups.py) -- and checks honestly whether the model has out-of-sample skill
# (train/setup_model.py). SPY and the VIX are reference series only; never training rows.
#
# The cache stores the feature list, strategy parameters, requested tickers and benchmarks, so a
# stale pickle is retrained instead of silently loaded.
# =============================================================================
import os
from typing import Optional
import logging

import joblib
import pandas as pd

from train import features, setup_model, setups
from config import get_config


cfg = get_config()

TRAIN_PERIOD = "10y"
MODEL_PATH = "setup_bundle_v1.pkl"
BUNDLE_VERSION = 2

BUNDLE: Optional[dict] = None


def _strategy_signature() -> dict:
    return {
        "tp_atr": setups.TP_ATR, "sl_atr": setups.SL_ATR, "max_hold": setups.MAX_HOLD,
        "max_cycle_bars": setups.MAX_CYCLE_BARS, "min_reward_r": setups.MIN_REWARD_R,
        "resistance_pivot_k": setups.RESISTANCE_PIVOT_K, "cost_pct": setups.COST_PCT,
        "pullback_min_atr": setups.PULLBACK_MIN_ATR, "breakout_lookback": setups.BREAKOUT_LOOKBACK,
        "breakout_min_rel_volume": setups.BREAKOUT_MIN_REL_VOLUME, "ema_touch_atr": setups.EMA_TOUCH_ATR, "close_match": setup_model.CLOSE_MATCH, "partial_match": setup_model.PARTIAL_MATCH,
    }


def get_bundle() -> Optional[dict]:
    return BUNDLE


def get_model():
    return BUNDLE["model"] if BUNDLE else None


def xgboost(tickers: list[str], force_retrain: bool = False) -> Optional[dict]:
    """Load the cached setup model for `tickers`, or train one. Returns the bundle.

    If there are too few labelled setups to learn from, the bundle has model=None: setups are still
    detected and reported (they are rules, not predictions), but no probability is produced.
    """
    global BUNDLE
    tickers = list(dict.fromkeys(tickers))
    want_benchmarks = {t: features.benchmark_for(t) for t in sorted(set(tickers))}

    if not force_retrain and os.path.exists(MODEL_PATH):
        cached = joblib.load(MODEL_PATH)
        fresh = (
            cached.get("version") == BUNDLE_VERSION
            and cached.get("feature_cols") == setups.SETUP_FEATURES
            and cached.get("strategy") == _strategy_signature()
            and cached.get("requested") == sorted(set(tickers))
            and cached.get("benchmarks") == want_benchmarks
        )
        if fresh:
            BUNDLE = cached
            logging.info(f"Loaded setup model from {MODEL_PATH} (trained through {cached['trained_through']})")
            setup_model.print_validation(cached["metrics"], cached["rules"], cached["baselines"])
            return BUNDLE
        logging.warning(f"{MODEL_PATH} is stale (features, strategy, tickers or benchmarks changed) -> retraining")

    logging.info(f"Building swing-setup dataset from your tickers (market-relative features, shared with live inference)...")
    D, A = setup_model.build_dataset(tickers, TRAIN_PERIOD)
    baselines = setup_model.baselines_from(A)
    logging.info(f"   {len(D)} labelled setups across {D['ticker'].nunique()} ticker(s), {D['date'].min().date()} → {D['date'].max().date()}")

    metrics = setup_model.walk_forward_validate(D)
    rules = setup_model.rule_validation(D, A)
    setup_model.print_validation(metrics, rules, baselines)

    if len(D) < setup_model.MIN_ROWS_TO_FIT:
        logging.warn(f"only {len(D)} labelled setups (< {setup_model.MIN_ROWS_TO_FIT}): not enough to learn from. "
              "Setups will still be detected and reported, without a model probability. "
              "Adding tickers is the only way to get more.")
        model = None
    else:
        model = setup_model.fit_classifier(D[setups.SETUP_FEATURES], D["y"])

    BUNDLE = {
        "version": BUNDLE_VERSION,
        "feature_cols": list(setups.SETUP_FEATURES),
        "strategy": _strategy_signature(),
        "model": model,
        "metrics": metrics,
        "rules": rules,
        "baselines": baselines,
        "requested": sorted(set(tickers)),
        "benchmarks": want_benchmarks,
        "trained_on": sorted(D["ticker"].unique().tolist()),
        "trained_through": str(D["date"].max().date()),
    }
    joblib.dump(BUNDLE, MODEL_PATH)
    logging.info(f"Saved to {MODEL_PATH}" + ("" if model is not None else "  (no model: too few setups)"))
    return BUNDLE


def flatten_columns(df):
    """Kept for backwards compatibility (other modules may import it)."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df