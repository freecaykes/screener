"""
train/setup_model.py -- learns WHEN a setup works, and says honestly whether it can.

For every long entry that fires on one of YOUR tickers we know what happened next: did the swing cycle
make money -- sell into resistance, or leave on the stop / trend break / time cap? (see
setups.cycle_outcome). The model predicts that probability from the long-only setup features.

Evidence, not hope:
  * Validation is walk-forward BY DATE with a purge (a cycle can run MAX_CYCLE_BARS bars ahead, so
    training rows too close to a test block are removed). Tickers share dates (market days), so rows
    are never split across train/test by ticker.
  * Skill = fold AUC computed WITHIN each entry setup (does it rank winners above losers among setups of
    the same kind?), so learning a base rate earns nothing. The gate needs both a meaningful edge over
    0.5 and a t-statistic across folds; fold-to-fold spread already reflects overlapping outcomes.
  * The model's probabilities are recalibrated (Platt) on the out-of-sample predictions and shrunk
    toward each setup's historical win rate by a soft trust weight, so a weak model can't swing a
    decision on its own.

With few tickers there are few entries (a ticker gives roughly 5-30 per year across all four patterns,
half of them long), so expect the gate to reject often. That is the correct answer when there isn't
enough evidence.
"""
from __future__ import annotations

from typing import Optional
import logging

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from train import features, setups
from train.setups import SETUP_FEATURES

# ---- gate (tune these) --------------------------------------------------------
# Measured on synthetic data (independent market paths): at t>=2.5 / IC>=0.03 this gate falsely trusted pure
# noise 5-8% of the time; at t>=3.0 / IC>=0.04 it did so 0-2% of the time. It has LITTLE POWER either way
# (it is diluted over all days), so treat it as a backstop. The rule-level gate below does the real work.
MIN_IC_EDGE = 0.04       # mean out-of-sample rank correlation (prediction vs realised R, within setup) at least this
MIN_T_STAT = 3.0         # ... and mean(IC) / stderr across folds must reach this
MIN_FOLDS = 5            # ... with at least this many scorable folds
MIN_TRAIN_ROWS = 100
MIN_TEST_ROWS = 12
MIN_ROWS_TO_FIT = 150    # below this many labelled setups there is nothing to learn from
BASE_SHRINK_N = 30       # a setup type with fewer rows than this leans on the pooled win rate

# Rule-level gate: does a setup beat entering on a RANDOM day (same direction, same barriers)?
MIN_RULE_N = 30          # labelled occurrences of the setup
MIN_RULE_MONTHS = 12     # distinct calendar months containing the setup
MIN_LIFT_R = 0.10        # net-of-cost lift over the any-day baseline, in R (stop distances)
RULE_MIN_T = 2.5         # month-clustered t-stat of that lift (raised from 2.0: there are now 8 testable groups)

# Match buckets (cut from the real distribution: the median day's best match is ~0.75, so a bucket
# starting at 0.75 would hold ~40% of days and mean nothing).
CLOSE_MATCH = 0.90
PARTIAL_MATCH = 0.75
BUCKETS = ["hard", "close", "partial", "weak"]
VALIDATABLE_BUCKETS = ("hard", "close")   # partial/weak matches claim no setup edge; only the model can validate them


def bucket_of(match: float, hard) -> str:
    if hard:
        return "hard"
    return "close" if match >= CLOSE_MATCH else ("partial" if match >= PARTIAL_MATCH else "weak")


def key_of(setup: str, bucket: str) -> str:
    return f"{setup}|{bucket}"


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class _ConstProb:
    """Stand-in when the training labels are all one class (a classifier can't be fit)."""
    def __init__(self, p: float):
        self.p = float(p)

    def predict_proba(self, X):
        n = len(X)
        return np.column_stack([np.full(n, 1 - self.p), np.full(n, self.p)])


def make_classifier() -> XGBClassifier:
    # Small and heavily regularised: a few hundred overlapping, noisy outcomes.
    return XGBClassifier(
        n_estimators=150, learning_rate=0.05, max_depth=3, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        eval_metric="logloss", random_state=42, n_jobs=-1,
    )


def fit_classifier(X: pd.DataFrame, y: pd.Series):
    if pd.Series(y).nunique() < 2:
        return _ConstProb(float(np.mean(y)))
    return make_classifier().fit(X, y)


def predict_p(model, X: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict_proba(X))[:, 1]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def build_dataset(tickers: list[str], period: Optional[str] = None):
    """Pooled labelled long entries for YOUR tickers only, plus the any-day long control.

    Only the two long entry setups (pullback_buy / breakout_buy) are rows; the bearish patterns are
    exit/avoid context and never training examples. Each row carries the features and the outcome of
    the actual swing cycle (train/setups.cycle_outcome): enter next open, sell into resistance on a
    rejection, hold through a breakout, or leave on the stop / trend break / time cap. R is measured in
    stop distances. `A` is the any-day long control -- the thing every entry group has to beat.
    """
    period = period or "10y"
    vix = features.fetch_vix(period)
    if vix.empty:
        raise RuntimeError("Could not download ^VIX; refusing to train without it.")
    benches: dict[str, pd.Series] = {}
    for sym in sorted({features.benchmark_for(t) for t in tickers}):
        hist = features.fetch_history(sym, period)
        if hist.empty:
            raise RuntimeError(f"Could not download benchmark {sym}.")
        benches[sym] = hist["Close"]

    frames, any_frames = [], []
    for tkr in tickers:
        try:
            prices = features.fetch_history(tkr, period)
            earnings = features.fetch_earnings_dates(tkr)
            table = setups.build_setup_table(prices, vix, benches[features.benchmark_for(tkr)], earnings)
        except Exception as e:
            logging.info(f"  ⚠️  {tkr}: skipped ({e})")
            continue
        if table.empty:
            logging.info(f"  ⚠️  {tkr}: no usable rows, skipped")
            continue

        # what entering long on ANY day would have done, same exit rules (the no-timing anchor)
        lab_a = setups.label_rows(prices, table.assign(direction=1.0))
        lab_a = lab_a[["direction", "atr_pct", "y", "R"]].copy()
        lab_a["ticker"], lab_a["date"] = tkr, lab_a.index
        any_frames.append(lab_a.reset_index(drop=True))

        lab = setups.label_rows(prices, table)
        lab = lab[lab["setup"].isin(setups.ENTRY_SETUPS) & (lab["direction"] > 0)].copy()
        lab["ticker"], lab["date"] = tkr, lab.index
        lab["bucket"] = np.select([lab["hard"] == 1, lab["match"] >= CLOSE_MATCH, lab["match"] >= PARTIAL_MATCH],
                                  ["hard", "close", "partial"], default="weak")
        frames.append(lab.reset_index(drop=True))
        logging.info(f"  → {tkr}: {len(lab)} long entries; strict setups (hard) {int((lab['hard'] == 1).sum())}, "
              f"close {int((lab['bucket'] == 'close').sum())}")

    if not frames:
        raise ValueError("No usable data for the given tickers")
    return pd.concat(frames, ignore_index=True), pd.concat(any_frames, ignore_index=True)


def baselines_from(A: pd.DataFrame) -> dict:
    """Any-day long win rate under the same cycle exits (the no-timing anchor)."""
    return {"long": float(A.loc[A["direction"] > 0, "y"].mean())}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def _auc(p, y) -> float:
    p, y = np.asarray(p, float), np.asarray(y, int)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(p).rank().to_numpy()  # average ranks handle ties
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _auc_within_groups(p, y, groups) -> float:
    """AUC computed WITHIN each group and combined by number of positive/negative pairs.

    Pooled AUC would reward the model for learning that setup types have different base win rates
    (e.g. shorts vs longs). The gate is about picking better instances within a setup, so only
    comparisons inside the same setup type count.
    """
    p, y, groups = np.asarray(p, float), np.asarray(y, int), np.asarray(groups)
    num = den = 0.0
    for g in np.unique(groups):
        m = groups == g
        n1 = int(y[m].sum()); n0 = int(m.sum()) - n1
        if n1 == 0 or n0 == 0:
            continue
        num += _auc(p[m], y[m]) * n1 * n0
        den += n1 * n0
    return float(num / den) if den > 0 else float("nan")


def _ic_within_groups(p, r, groups) -> float:
    """Spearman rank correlation between predicted probability and realised R, within each setup
    type, combined by group size. Ranking the money result (R) -- not just win/loss -- is what
    matters: wide barriers (high ATR) lower the win rate by causing time-outs, which an AUC on wins
    rewards even though nothing is earned by knowing it."""
    p, r, groups = np.asarray(p, float), np.asarray(r, float), np.asarray(groups)
    num = den = 0.0
    for g in np.unique(groups):
        m = groups == g
        if m.sum() < 8:
            continue
        c = pd.Series(p[m]).corr(pd.Series(r[m]), method="spearman")
        if pd.notna(c):
            num += float(c) * int(m.sum()); den += int(m.sum())
    return float(num / den) if den > 0 else float("nan")


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_platt(p, y, ridge: float = 1.0) -> tuple[float, float]:
    """Recalibrate probabilities: P(y) = sigmoid(a + b * logit(p)). b ~ 1 means well calibrated,
    b ~ 0 means the model's ranking carries no information. b is nudged toward 1 (weakly) and clipped."""
    y = np.asarray(y, float)
    z = _logit(p)
    a, b = float(_logit(y.mean())), 0.0
    for _ in range(30):
        q = _sigmoid(a + b * z); w = q * (1 - q)
        g = np.array([np.sum(y - q), np.sum((y - q) * z) - ridge * (b - 1.0)])
        H = np.array([[np.sum(w), np.sum(w * z)], [np.sum(w * z), np.sum(w * z * z) + ridge]])
        step = np.linalg.solve(H, g)
        a, b = a + step[0], b + step[1]
        if np.abs(step).max() < 1e-8:
            break
    b = float(np.clip(b, 0.0, 1.5))
    for _ in range(10):  # re-fit the intercept given the (possibly clipped) slope
        q = _sigmoid(a + b * z)
        a += float(np.sum(y - q) / max(np.sum(q * (1 - q)), 1e-9))
    return float(a), b


def walk_forward_validate(D: pd.DataFrame, n_folds: int = 8, first_test_frac: float = 0.4) -> dict:
    D = D.sort_values("date").reset_index(drop=True)
    dates = np.sort(D["date"].unique())
    n = len(dates)
    edges = np.linspace(int(n * first_test_frac), n, n_folds + 1).astype(int)
    purge = pd.offsets.BDay(setups.MAX_CYCLE_BARS + 2)

    ics, aucs, skills, oos = [], [], [], []
    for k in range(n_folds):
        lo, hi = int(edges[k]), int(edges[k + 1])
        if hi <= lo:
            continue
        t0, t1 = pd.Timestamp(dates[lo]), pd.Timestamp(dates[hi - 1])
        tr = D[D["date"] < t0 - purge]
        te = D[(D["date"] >= t0) & (D["date"] <= t1)]
        if len(tr) < MIN_TRAIN_ROWS or len(te) < MIN_TEST_ROWS or tr["y"].nunique() < 2 or te["y"].nunique() < 2:
            continue
        p = predict_p(fit_classifier(tr[SETUP_FEATURES], tr["y"]), te[SETUP_FEATURES])
        y = te["y"].to_numpy(float)
        base = float(tr["y"].mean())
        ic = _ic_within_groups(p, te["R"].to_numpy(), te["setup"].to_numpy())
        if not np.isfinite(ic):
            continue
        ics.append(ic)
        aucs.append(_auc_within_groups(p, y, te["setup"].to_numpy()))
        skills.append(1.0 - np.mean((p - y) ** 2) / max(np.mean((base - y) ** 2), 1e-9))  # Brier skill vs base rate
        oos.append(pd.DataFrame({"setup": te["setup"].to_numpy(), "p": p, "y": y, "R": te["R"].to_numpy()}))

    k = len(ics)
    ic_mean = float(np.mean(ics)) if k else float("nan")
    auc_mean = float(np.nanmean(aucs)) if k else float("nan")
    t_stat = float("nan")
    if k >= 2 and np.std(ics, ddof=1) > 0:
        t_stat = ic_mean / (np.std(ics, ddof=1) / np.sqrt(k))
    trusted = bool(k >= MIN_FOLDS and ic_mean >= MIN_IC_EDGE and t_stat >= MIN_T_STAT)
    trust_weight = float(np.clip(t_stat / MIN_T_STAT, 0.0, 1.0)) if (k >= MIN_FOLDS and ic_mean > 0 and np.isfinite(t_stat)) else 0.0

    pooled = pd.concat(oos, ignore_index=True) if oos else pd.DataFrame(columns=["setup", "p", "y", "R"])
    base_pooled = float(D["y"].mean())
    if len(pooled) >= 40 and pooled["y"].nunique() == 2:
        a, b = fit_platt(pooled["p"], pooled["y"])
    else:
        a, b = float(_logit(base_pooled)), 0.0

    per_setup = {}
    for s in setups.ENTRY_SETUPS:
        allr = D[D["setup"] == s]
        o = pooled[pooled["setup"] == s]
        per_setup[s] = {
            "n": int(len(allr)),
            "win_rate": float(allr["y"].mean()) if len(allr) else float("nan"),
            "mean_R": float(allr["R"].mean()) if len(allr) else float("nan"),
            "oos_n": int(len(o)),
            "oos_auc": _auc(o["p"], o["y"]) if len(o) >= 10 and o["y"].nunique() == 2 else float("nan"),
        }
    base_by_setup = {}
    for s, v in per_setup.items():
        if v["n"] > 0:
            base_by_setup[s] = float((v["n"] * v["win_rate"] + BASE_SHRINK_N * base_pooled) / (v["n"] + BASE_SHRINK_N))

    nw = D[D["y"] == 0]
    wins = D[D["y"] == 1]
    r_nw_pooled = float(nw["R"].mean()) if len(nw) else -1.0
    r_win_pooled = float(wins["R"].mean()) if len(wins) else 1.0
    r_nonwin_by_setup, r_win_by_setup = {}, {}
    for s_ in setups.ENTRY_SETUPS:
        sub = nw[nw["setup"] == s_]
        if len(sub):
            r_nonwin_by_setup[s_] = float((len(sub) * sub["R"].mean() + BASE_SHRINK_N * r_nw_pooled) / (len(sub) + BASE_SHRINK_N))
        wsub = wins[wins["setup"] == s_]
        if len(wsub):
            r_win_by_setup[s_] = float((len(wsub) * wsub["R"].mean() + BASE_SHRINK_N * r_win_pooled) / (len(wsub) + BASE_SHRINK_N))

    return {
        "r_nonwin_pooled": r_nw_pooled, "r_nonwin_by_setup": r_nonwin_by_setup,
        "r_win_pooled": r_win_pooled, "r_win_by_setup": r_win_by_setup,
        "n_rows": int(len(D)), "n_folds": k, "ic_by_fold": [round(x, 3) for x in ics],
        "ic_mean": ic_mean, "auc_mean": auc_mean, "t_stat": t_stat,
        "brier_skill_mean": float(np.mean(skills)) if skills else float("nan"),
        "trusted": trusted, "trust_weight": trust_weight,
        "calib_a": a, "calib_b": b,
        "base_pooled": base_pooled, "base_by_setup": base_by_setup, "per_setup": per_setup,
    }


def print_validation(m: dict, rules: dict, baselines: dict) -> None:
    r_win, r_nw = m.get("r_win_pooled", 1.0), m.get("r_nonwin_pooled", -1.0)
    be = -r_nw / (r_win - r_nw) if r_win > r_nw else float("nan")
    logging.info(f"\n Evidence 1 -- does each long setup, at each level of match, beat entering on a random day? (month-clustered, net of {setups.COST_PCT}% costs)")
    logging.info(f"   exits: sell at resistance / stop {setups.SL_ATR:g} ATR / max {setups.MAX_CYCLE_BARS} bars; mean win {r_win:+.2f}R, loss {r_nw:+.2f}R (break-even win rate {be:.0%}); any-day long win rate {baselines['long']:.1%}")
    logging.info(f"   only 'hard' (all conditions met) and 'close' (match >= {CLOSE_MATCH}) can be validated this way; gate: n >= {MIN_RULE_N}, months >= {MIN_RULE_MONTHS}, lift >= {MIN_LIFT_R}R, t >= {RULE_MIN_T}, net R > 0")
    logging.info(f"   {'group':<24} {'n':>5} {'win%':>6} {'anyday':>7} {'netR':>6} {'anyR':>6} {'liftR':>6} {'t':>5}  trusted")
    
    f = lambda x, fmt: (fmt % x) if np.isfinite(x) else "  n/a"
    for key, v in rules.items():
        if v["n"] == 0:
            continue
        flag = "YES" if v["trusted"] else ("no" if v["testable"] else "(not testable)")
        logging.info(f"   {key:<24} {v['n']:>5} {f(v['win_rate']*100,'%5.1f'):>6} {f(v['any_win_rate']*100,'%6.1f'):>7} {f(v['net_R'],'%+5.2f'):>6} {f(v['any_net_R'],'%+5.2f'):>6} {f(v['lift_R'],'%+5.2f'):>6} {f(v['t_lift'],'%4.1f'):>5}  {flag}")
    
    logging.info(f"\n Evidence 2 -- can the model pick better days WITHIN a setup? (walk-forward by date, purged)")
    logging.info(f"   labelled days: {m['n_rows']}   scorable folds: {m['n_folds']} (need {MIN_FOLDS})   gate: mean IC >= {MIN_IC_EDGE}, t >= {MIN_T_STAT}")
    logging.info(f"   IC (prediction vs realised R, within setup) by fold: {m['ic_by_fold']}")
    logging.info(f"   mean IC {m['ic_mean']:+.3f}  t {m['t_stat']:.2f}  (win-rate AUC {m['auc_mean']:.3f}, Brier skill {m['brier_skill_mean']:+.3f}, "
          f"calibration slope {m['calib_b']:.2f})  trust {m['trust_weight']:.2f}  -> {'TRUSTED' if m['trusted'] else 'NOT trusted'}")
    print()


def rule_validation(D: pd.DataFrame, A: pd.DataFrame) -> dict:
    """Does each (setup, match bucket) beat entering on a random day? (no model involved)

    The setup rules have no fitted parameters, so their whole history is a fair test. Results are in
    R (units of the stop distance), net of the cost assumption.

    Baseline: the unconditional mean net R of entering on ANY day in the same direction. (Matching by
    calendar month instead is biased: a breakout is caused by a big up-day, so months with breakouts
    are strong months, and random-day entries in them include days BEFORE the jump that ride it,
    while setup entries come only after it.)

    Significance: trades overlap in time and tickers move together, so the standard error is
    cluster-robust by calendar month (clusters are summed before squaring), not the naive n.

    Only the 'hard' and 'close' buckets can be validated this way. 'partial' and 'weak' days are by
    definition not the setup, so no setup edge is claimed for them (their numbers are still reported).
    """
    out = {}
    for s in setups.ENTRY_SETUPS:
        a = A[A["direction"] > 0]
        for b in BUCKETS:
            r = D[(D["setup"] == s) & (D["bucket"] == b)]
            testable = b in VALIDATABLE_BUCKETS
            res = {"n": int(len(r)), "months": 0, "testable": testable, "win_rate": float("nan"),
                   "any_win_rate": float(a["y"].mean()) if len(a) else float("nan"),
                   "net_R": float("nan"), "any_net_R": float("nan"), "lift_R": float("nan"), "t_lift": float("nan"),
                   "trusted": False, "trust_weight": 0.0}
            if len(r) and len(a):
                net = lambda f: f["R"] - setups.COST_PCT / (setups.SL_ATR * f["atr_pct"])
                base = float(net(a).mean())
                e = (net(r) - base).to_numpy()
                ym = r["date"].dt.to_period("M").to_numpy()
                lift = float(e.mean())
                sums = pd.Series(e - lift).groupby(ym).sum()          # centred cluster sums
                m = len(sums)
                se = float(np.sqrt((sums ** 2).sum() * m / max(m - 1, 1)) / len(e)) if m >= 2 else float("nan")
                res.update(win_rate=float(r["y"].mean()), net_R=float(net(r).mean()), any_net_R=base,
                           months=int(m), lift_R=lift, t_lift=float(lift / se) if se and se > 0 else float("nan"))
                ok = np.isfinite(res["t_lift"]) and testable
                res["trusted"] = bool(ok and res["n"] >= MIN_RULE_N and m >= MIN_RULE_MONTHS
                                      and lift >= MIN_LIFT_R and res["t_lift"] >= RULE_MIN_T and res["net_R"] > 0)
                if ok and m >= MIN_RULE_MONTHS and lift > 0:
                    res["trust_weight"] = float(np.clip(res["t_lift"] / RULE_MIN_T, 0.0, 1.0))
            out[key_of(s, b)] = res
    return out


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def predict_final(bundle: dict, x: dict, setup: str, hard: bool = False) -> dict:
    """Probability this long entry has a profitable swing cycle, built from evidence in layers.

    group     (setup, match bucket) the day falls in, e.g. "pullback_buy|close"
    p_any     win rate of entering long on a random day with the same exits (the no-edge anchor)
    p_group   that group's own historical win rate (shrunk toward p_any when the group is rare)
    p_anchor  p_any + u * (p_group - p_any)         u = rule-level trust weight of the group (0..1)
    p_model   the classifier, recalibrated out-of-sample (Platt); its deviation from p_group is the
              within-group adjustment, counted in proportion to the model trust weight w
    p_final = p_anchor + w * (p_cal - p_group)

    With no evidence for either layer this collapses to the any-day long win rate (no edge claimed).
    r_win / r_nonwin are the mean cycle R of winning / losing entries and drive the EV.
    """
    m, rules = bundle["metrics"], bundle["rules"]
    p_any = bundle["baselines"]["long"]
    bucket = bucket_of(float(x["match"]), bool(hard))
    r = rules.get(key_of(setup, bucket), {})
    n, win = r.get("n", 0), r.get("win_rate", float("nan"))
    p_group = float((n * win + BASE_SHRINK_N * p_any) / (n + BASE_SHRINK_N)) if n and np.isfinite(win) else float(p_any)
    u = float(r.get("trust_weight", 0.0))
    p_anchor = p_any + u * (p_group - p_any)

    p_raw = p_cal = float("nan"); w = 0.0; adj = 0.0
    if bundle.get("model") is not None:
        X = pd.DataFrame([{c: x.get(c, float("nan")) for c in SETUP_FEATURES}], columns=SETUP_FEATURES)
        p_raw = float(predict_p(bundle["model"], X)[0])
        p_cal = float(_sigmoid(m["calib_a"] + m["calib_b"] * _logit(p_raw)))
        w = float(m["trust_weight"])
        adj = w * (p_cal - p_group)
    return {
        "bucket": bucket, "p_any": p_any, "p_group": p_group, "p_raw": p_raw, "p_cal": p_cal,
        "setup_trust": u, "model_trust": w,
        "p_final": float(np.clip(p_anchor + adj, 0.01, 0.99)),
        "r_win": float(m.get("r_win_by_setup", {}).get(setup, m.get("r_win_pooled", 1.0))),
        "r_nonwin": float(m["r_nonwin_by_setup"].get(setup, m["r_nonwin_pooled"])),
        "validated": bool(r.get("trusted", False) or m["trusted"]),
    }