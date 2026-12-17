import asyncio
import json
import os
import re
import time
from enum import Enum

import pandas as pd

import warnings

warnings.filterwarnings(
    "ignore",
    message=r".*deprecated*",
    module=r"yfinance",
)

import logging

import yfinance as yf
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import CompiledStateGraph
from typing_extensions import TypedDict, Optional, Any

from agent import decision, newsfeed
from train import features, setup_model, setups, train
from config import get_config

cfg = get_config()


class AgentState(TypedDict):
    ticker: str
    trigger: str                 # "news", "scan" (daily technical scan), or "price"
    news: list[dict]
    headlines: list[str]
    headline_relevance: dict    # early LLM gate: {"relevant": bool, "reason": str}
    price_data: Optional[pd.DataFrame]
    indicators: dict            # setup features of the last COMPLETED session (+ Close)
    position: Optional[dict]    # Questrade holding: quantity, average_entry_price, derived metrics
    as_of: str                  # that session's date
    bar_complete: bool          # always True: decisions use completed daily bars only
    risk_atr_pct: float         # ATR from completed daily bars, used for stops/targets
    benchmark: str              # reference for the relative-strength features (e.g. SPY)
    setup: str                  # best-matching setup: pullback_buy | breakout_buy | rally_sell | breakdown_sell
    setup_match: float          # how fully formed it is, 0-1 (1 = every condition of the strict rule is met)
    setup_hard: bool            # True when the strict rule fired
    setup_gaps: list            # what the setup is still missing (empty when fully formed)
    resistance: float           # nearest confirmed swing high above price (NaN if at a new high)
    next_resistance: float      # next confirmed swing high above that
    room_R: float               # reward to resistance in stop distances
    at_new_high: bool
    resistance_rejected: bool   # the last completed bar touched resistance and closed below it
    p_info: Optional[dict]      # layered probability the swing cycle is profitable
    news_analysis: Optional[dict]  # LLM reading of the headlines in the context of the setup (incl. recommendation)
    sentiment_score: float      # news_analysis["sentiment"] (0 if none)
    signal: str
    signal_confidence: float    # P(target before stop) after news; 0 when abstaining before estimating
    signal_score: float         # expected R per trade after costs
    signal_detail: dict         # why: evidence, weights, plan (entry / stop / target / time stop)


class TickerAgent:
    llm: BaseChatModel
    workflow: StateGraph
    app: CompiledStateGraph[AgentState, Any, Any, Any]
    newsLimit: int

    def __init__(
        self,
        model: str,
        temp: float,
        newsLimit: int = 5
    ):
        logging.info(f"Initializing TickerAgent for model {model}...")
        api_key = os.getenv("API_KEY")
        provider = os.getenv("LLM_PROVIDER")
        logging.info(f"   Provider: {provider}")
        self.newsLimit = newsLimit
        self._news_items: dict[str, list] = {}
        self._news_analysis_cache: dict[str, tuple[str, dict, float]] = {}

        # Determine the correct API key parameter based on provider
        kwargs = {
            "model": model,
            "temperature": temp,
        }
        if provider:
            kwargs["model_provider"] = provider

        if provider == "google_genai":
            kwargs["google_api_key"] = api_key
        elif provider == "openai":
            kwargs["api_key"] = api_key
        else:
            # Fallback
            kwargs["api_key"] = api_key

        logging.info(f"   init_chat_model kwargs: { {k: v for k, v in kwargs.items() if 'key' not in k} }")
        self.llm = init_chat_model(**kwargs)

        workflow = StateGraph(state_schema=AgentState)

        workflow.add_node("fetch_news", self._fetch_news)
        workflow.add_node("extract_headline", self._extract_headline)
        workflow.add_node("check_headline_relevance", self._check_headline_relevance)
        workflow.add_node("skip_irrelevant", self._skip_irrelevant)
        workflow.add_node("compute_indicators", self._compute_indicators)
        workflow.add_node("setup_probability", self._setup_probability)
        workflow.add_node("news_analysis", self._news_analysis)
        workflow.add_node("generate_signal", self._generate_signal)

        workflow.add_edge(START, "fetch_news")
        workflow.add_edge("fetch_news", "extract_headline")
        workflow.add_edge("extract_headline", "check_headline_relevance")
        workflow.add_conditional_edges(
            "check_headline_relevance",
            self._route_after_headline_relevance,
            {"relevant": "compute_indicators", "irrelevant": "skip_irrelevant"},
        )
        workflow.add_edge("compute_indicators", "setup_probability")
        workflow.add_edge("setup_probability", "news_analysis")
        workflow.add_edge("news_analysis", "generate_signal")
        workflow.add_edge("generate_signal", END)
        workflow.add_edge("skip_irrelevant", END)

        self.workflow = workflow
        self.app = self.workflow.compile()
        logging.debug(f"TickerAgent workflow compiled.")

    async def run(self, ticker: str, trigger: str = "news", position: Optional[dict] = None) -> AgentState:
        logging.info(f"Running agent for {ticker} ({trigger})...")
        initial_state: AgentState = {"ticker": ticker, "trigger": trigger, "position": position}
        try:
            result = await self.app.ainvoke(initial_state)
            logging.info(f"Finished agent for {ticker}.")
            return result
        except Exception as e:
            logging.error(f"Error in TickerAgent.run for {ticker}: {e}")
            raise

    async def _fetch_news(self, state: AgentState) -> AgentState:
        ticker = state["ticker"]
        if state.get("trigger") == "price" and ticker in self._news_items:
            state["news"] = self._news_items[ticker]
            return state
        logging.info(f"  [node] fetching news for {ticker}")
        try:
            state["news"] = await asyncio.wait_for(
                asyncio.to_thread(newsfeed.fetch_news, ticker, self.newsLimit),
                timeout=cfg.runtime.news_fetch_timeout_sec

            )
        except asyncio.TimeoutError:
            logging.error(f"   news fetch timed out after {cfg.runtime.news_fetch_timeout_sec}s for {ticker}")
            state["news"] = []
        except Exception as e:  # keep the pipeline alive: no news just means sentiment = 0
            logging.error(f"   news fetch failed for {ticker}: {type(e).__name__}: {e}")
            state["news"] = []
        self._news_items[ticker] = state["news"]
        if not state["news"]:
            logging.warning(f"   no news items for {ticker}")
        return state

    async def _extract_headline(self, state: AgentState) -> AgentState:
        logging.info(f"   [node] extracting headline for {state['ticker']}...")
        state["headlines"] = []
        for item in state.get("news") or []:
            n = newsfeed.normalize(item)
            text = n["summary"] or n["title"]
            if text:
                state["headlines"].append(text)
        return state

    async def _check_headline_relevance(self, state: AgentState) -> AgentState:
        """Early LLM gate: stop before the expensive analysis when the news cannot move this ticker.

        Daily technical scans are never gated: they must still run when the latest headline is
        unrelated (or there is no news at all).
        """
        state["headline_relevance"] = {"relevant": True, "reason": ""}
        if state.get("trigger") == "scan":
            return state

        headlines = state.get("headlines") or []
        if not headlines:
            return state

        logging.debug(
            f"   [node] checking whether the headline is price-relevant for {state['ticker']}..."
        )
        headline_text = "\n".join(f"- {h}" for h in headlines)
        prompt = f"""
You are screening news for a swing-trading screener.
Ticker: {state['ticker']}

Headlines:
{headline_text}

State the relevancy if this news could plausibly affect {state['ticker']}'s price
Reply with ONLY this JSON object:
{{"relevant": <true or false>, "reason": "<one short sentence>"}}
        """
        try:
            response = await self.llm.ainvoke([HumanMessage(content=prompt)])
        except Exception as e:
            logging.error(
                f"   headline relevance check failed for {state['ticker']}: {type(e).__name__}: {e}"
            )
            return state  # fail open: a broken gate must not suppress the setup analysis

        state["headline_relevance"] = self._parse_relevance(self._response_text(response))
        rel = state["headline_relevance"]
        logging.info(f"   price relevance: {rel['relevant']} -- {rel['reason']}")
        return state

    @staticmethod
    def _parse_relevance(text: str) -> dict:
        """Parse the model's relevance JSON; fail open (relevant=True) on malformed output."""
        out = {"relevant": True, "reason": ""}
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return out
        try:
            payload = json.loads(match.group())
        except (ValueError, TypeError):
            return out
        if not isinstance(payload, dict):
            return out

        value = payload.get("relevant", True)
        if value is None:
            out["relevant"] = True
        elif isinstance(value, str):
            out["relevant"] = value.strip().lower() in ("true", "yes", "1")
        else:
            out["relevant"] = bool(value)
        out["reason"] = str(payload.get("reason", ""))[:200]
        return out

    @staticmethod
    def _route_after_headline_relevance(state: AgentState) -> str:
        relevance = state.get("headline_relevance") or {}
        return "irrelevant" if relevance.get("relevant") is False else "relevant"

    async def _skip_irrelevant(self, state: AgentState) -> AgentState:
        """Short-circuit an unrelated headline: report HOLD without fetching indicators or calling the LLM again."""
        relevance = state.get("headline_relevance") or {}
        reason = relevance.get("reason") or "news is not price-relevant"
        logging.info(f"   [{state['ticker']}] skipping pipeline: {reason}")
        state["signal"] = "HOLD"
        state["signal_confidence"] = 0.0
        state["signal_score"] = 0.0
        state["signal_detail"] = {
            "reason": f"headline not price-relevant for {state['ticker']}: {reason}",
            "headline_relevance": relevance,
        }
        return state

    async def _compute_indicators(self, state: AgentState) -> AgentState:
        """Build the setup table from completed daily bars. Decisions are daily only: never intraday.

        Uses train/setups.py + train/features.py -- the exact code the model was trained with.
        Blocking yfinance calls run in threads so they don't stall the event loop.
        """
        ticker = state["ticker"]
        trigger = state.get("trigger", "news")
        benchmark = features.benchmark_for(ticker)
        force = trigger == "scan"

        state["benchmark"] = benchmark
        state["setup"], state["indicators"], state["price_data"] = "", {}, None
        state["setup_match"], state["setup_hard"], state["setup_gaps"] = 0.0, False, []
        state["resistance"], state["next_resistance"] = float("nan"), float("nan")
        state["room_R"], state["at_new_high"], state["resistance_rejected"] = float("nan"), False, False
        state["bar_complete"] = True

        prices, vix_df, bench_df, earnings = await asyncio.gather(
            asyncio.to_thread(
                features.fetch_history_cached,
                ticker,
                features.LIVE_PERIOD,
                None,
                900,
                force,
            ),
            asyncio.to_thread(
                features.fetch_history_cached,
                "^VIX",
                features.LIVE_PERIOD,
                None,
                900,
                force,
            ),
            asyncio.to_thread(
                features.fetch_history_cached,
                benchmark,
                features.LIVE_PERIOD,
                None,
                900,
                force,
            ),
            asyncio.to_thread(features.fetch_earnings_dates_cached, ticker),
        )
        vix = vix_df["Close"] if not vix_df.empty else pd.Series(dtype=float)
        bench = bench_df["Close"] if not bench_df.empty else pd.Series(dtype=float)
        prices = features.drop_incomplete_last_bar(prices)
        table = await asyncio.to_thread(
            setups.build_setup_table, prices, vix, bench, earnings
        )

        if table.empty:
            logging.warning(
                f"   no usable data for {ticker} (price/VIX/{benchmark} missing or too short)"
            )
            return state

        latest = table.iloc[-1]
        state["price_data"] = prices
        state["as_of"] = table.index[-1].date().isoformat()
        state["setup"] = str(latest["setup"])            # always one of the four: the best match
        state["setup_match"] = float(latest["match"])
        state["setup_hard"] = bool(latest["hard"] == 1)
        state["setup_gaps"] = setups.describe_gaps(latest, state["setup"])
        state["indicators"] = {c: float(latest[c]) for c in setups.SETUP_FEATURES}  # days_to_earn may be NaN
        state["indicators"]["Close"] = float(latest["Close"])
        state["resistance"] = float(latest["resistance"])
        state["next_resistance"] = float(latest["next_resistance"])
        state["room_R"] = float(latest["room_R"])
        state["at_new_high"] = bool(latest["at_new_high"])
        state["resistance_rejected"] = bool(latest["resistance_rejected"])

        risk_atr = float(latest["atr_pct"])
        if len(prices) > 20:
            completed_atr = setups.atr(prices)
            last_atr = completed_atr.iloc[-1]
            last_close = prices["Close"].iloc[-1]
            if pd.notna(last_atr) and last_close > 0:
                risk_atr = float(last_atr / last_close * 100.0)
        state["risk_atr_pct"] = risk_atr
        state["position"] = self._position_metrics(
            state.get("position"), state["indicators"].get("Close"), risk_atr
        )
        return state

    @staticmethod
    def _position_metrics(
        position: Optional[dict], close: Optional[float], atr_pct: Optional[float]
    ) -> Optional[dict]:
        if not position:
            return position
        out = dict(position)
        try:
            avg = float(out.get("average_entry_price"))
            close = float(close)
            atr_pct = float(atr_pct)
        except (TypeError, ValueError):
            return out
        if not pd.notna(avg) or avg <= 0 or not pd.notna(close) or close <= 0:
            return out
        if not pd.notna(atr_pct) or atr_pct <= 0:
            return out
        stop_dist = close * setups.SL_ATR * atr_pct / 100.0
        if stop_dist <= 0:
            return out
        out["unrealized_pct"] = (close / avg - 1.0) * 100.0
        out["unrealized_R"] = (close - avg) / stop_dist
        out["breakeven_R"] = (avg - close) / stop_dist
        return out

    async def _setup_probability(self, state: AgentState) -> AgentState:
        """P(this setup reaches its target before its stop), layered by how much evidence supports each part."""
        state["p_info"] = None
        bundle = train.get_bundle()
        if not state.get("setup") or bundle is None:
            return state
        state["p_info"] = setup_model.predict_final(bundle, state["indicators"], state["setup"], state["setup_hard"])
        state["p_info"] = decision.apply_holding(
            state["p_info"],
            state.get("position"),
            state["indicators"].get("Close"),
            state.get("risk_atr_pct") or state["indicators"].get("atr_pct"),
        )
        p = state["p_info"]
        logging.info(f"   [{state['ticker']}] {state['setup']} match {state['setup_match']:.2f} ({p['bucket']}): p(any day)={p['p_any']:.2f}  p(this kind of day)={p['p_group']:.2f}  -> p(final)={p['p_final']:.2f} (evidence {p['setup_trust']:.2f}, model {p['model_trust']:.2f}, validated={p['validated']}, holding shift {p.get('holding_shift', 0.0):+.3f})")
        return state

    _SETUP_BRIEF = {
        "pullback_buy": "a pullback inside an uptrend that has just shown a reversal candle. The trader is deciding "
                        "whether to BUY the dip: is the dip noise or an overreaction, or has something lasting damaged the business?",
        "breakout_buy": "a breakout above the 20-day high on heavy volume. The trader is deciding whether to BUY: "
                        "is there a real catalyst behind the move, or is it unexplained?",
        "rally_sell":   "a stalled bounce inside a downtrend. This system is long-only, so the question is whether to "
                        "AVOID new buys / exit an existing long, not whether to short the bounce.",
        "breakdown_sell": "a breakdown below the 20-day low on heavy volume. This system is long-only, so the question "
                          "is whether to AVOID new buys / exit an existing long, not whether to short the weakness.",
    }

    async def _news_analysis(self, state: AgentState) -> AgentState:
        """Read the headlines in the context of the completed-bar setup.

        Identical headlines reuse the cached analysis, so repeated polls do not call the LLM again.
        """
        state["news_analysis"], state["sentiment_score"] = None, 0.0
        if not state.get("setup") or not state.get("headlines"):
            return state

        position = state.get("position") or {}
        position_key = "|".join(
            str(position.get(k)) for k in ("quantity", "average_entry_price", "unrealized_pct")
        )
        headline_key = (
            f"{state['setup']}|{position_key}|" + "|".join(state.get("headlines") or [])
        )
        cached = self._news_analysis_cache.get(state["ticker"])
        if (
            cached
            and cached[0] == headline_key
            and time.time() - cached[2] < cfg.runtime.intraday_cooldown_sec
        ):
            state["news_analysis"] = cached[1]
            state["sentiment_score"] = cached[1]["sentiment"]
            return state

        logging.info(f"   [node] reading news for {state['ticker']} in the context of {state['setup']}...")
        formed = ("fully formed" if state.get("setup_hard") else
                  f"{int(state.get('setup_match', 0) * 100)}% of the way there; still missing: " + ("; ".join(state.get("setup_gaps") or ["nothing specific"])))

        resistance = state.get("resistance")
        room_R = state.get("room_R")
        if state.get("at_new_high"):
            resistance_text = "price is at a new high with no confirmed resistance overhead"
        elif resistance is not None and resistance == resistance:  # NaN-safe
            resistance_text = (
                f"nearest confirmed resistance {resistance:.2f} "
                f"({room_R:.2f}R of room)" if room_R is not None and room_R == room_R
                else f"nearest confirmed resistance {resistance:.2f}"
            )
        else:
            resistance_text = "no confirmed resistance overhead"

        if position and position.get("average_entry_price") is not None:
            close = (state.get("indicators") or {}).get("Close")
            position_text = (
                f"the account holds {position.get('quantity', 0):g} shares at average entry "
                f"{float(position['average_entry_price']):.2f}"
            )
            if close is not None:
                position_text += f"; latest close {float(close):.2f}"
            if position.get("unrealized_pct") is not None:
                position_text += f"; unrealized {float(position['unrealized_pct']):+.1f}%"
            if position.get("unrealized_R") is not None:
                position_text += f" ({float(position['unrealized_R']):+.2f}R)"
            position_text += ". BUY means add, HOLD means keep, SELL means exit this position."
        else:
            position_text = (
                "no open position in this ticker; BUY means open a new long, "
                "SELL means avoid/exit an existing long."
            )

        prompt = f"""
You are assisting a long-only swing trader looking at {state['ticker']}.
Closest setup: {self._SETUP_BRIEF[state['setup']]}
Chart status: the pattern is {formed}.
Resistance: {resistance_text}.
Position: {position_text}

Headlines: {' | '.join(state['headlines'])}

Use ONLY the headlines above. Do not invent or recall other news.
`recommendation` is your synthesis of sentiment, thesis, materiality and the position: commit to exactly one action.
Respond with ONLY a single valid JSON object -- no markdown, no code fences, no text before or after it.
Every field below is required:
{{"sentiment": <number from -1 (very negative for the stock) to 1 (very positive)>,
 "thesis": "improved" | "intact" | "damaged" | "unclear"   (effect of this news on the company's business outlook),
 "materiality": <number 0 to 1: how much this could lastingly change the outlook; 0 = noise>,
 "recommendation": "BUY" | "SELL" | "HOLD"   (the action you recommend for this long-only trader),
 "reason": "<one short sentence>",
 "plan": "<one short sentence: act now, wait for confirmation, or avoid>"}}
        """

        response = await self.llm.ainvoke([HumanMessage(content=prompt)])
        state["news_analysis"] = self._parse_news(self._response_text(response))
        state["sentiment_score"] = state["news_analysis"]["sentiment"]
        self._news_analysis_cache[state["ticker"]] = (
            headline_key,
            state["news_analysis"],
            time.time(),
        )
        return state

    @staticmethod
    def _parse_news(text: str) -> dict:
        """Parse the model's JSON; fall back to a bare number (sentiment only) if it didn't comply."""
        out = {
            "sentiment": 0.0, "thesis": "unclear", "materiality": 0.0,
            "recommendation": None, "reason": "", "plan": "",
        }
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                j = json.loads(m.group())
                out["sentiment"] = float(max(min(float(j.get("sentiment", 0.0)), 1.0), -1.0))
                out["materiality"] = float(max(min(float(j.get("materiality", 0.0)), 1.0), 0.0))
                th = str(j.get("thesis", "unclear")).lower()
                out["thesis"] = th if th in ("improved", "intact", "damaged", "unclear") else "unclear"
                rec = str(j.get("recommendation", "")).strip().upper()
                out["recommendation"] = rec if rec in ("BUY", "SELL", "HOLD") else None
                out["reason"] = str(j.get("reason", ""))[:200]
                out["plan"] = str(j.get("plan", ""))[:200]
                return out
            except (ValueError, TypeError):
                pass
        num = re.search(r"-?\d+(?:\.\d+)?", text)
        if num:
            out["sentiment"] = float(max(min(float(num.group()), 1.0), -1.0))
        return out

    @staticmethod
    def _response_text(response) -> str:
        """LangChain returns .content as a str for some providers and a list of blocks for others."""
        content = response.content
        if isinstance(content, str):
            return content.strip()
        parts = []
        for block in content or []:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", "")))
        return " ".join(parts).strip()

    async def _generate_signal(self, state: AgentState) -> AgentState:
        """BUY only when the evidence for this long setup holds out of sample and the expected value
        after costs clears the bar; SELL only on a resistance rejection; otherwise HOLD
        (agent/decision.py)."""
        ind = state.get("indicators") or {}
        if not ind:  # data outage / too little history: say so, rather than "no setup"
            state["signal"], state["signal_confidence"], state["signal_score"] = "HOLD", 0.0, 0.0
            state["signal_detail"] = {"reason": "no usable data (prices, VIX or benchmark missing or too short)"}
            return state

        out = decision.decide(
            setup=state.get("setup", ""),
            p_info=state.get("p_info"),
            atr_pct=state.get("risk_atr_pct") or ind.get("atr_pct"),
            last_close=ind.get("Close"),
            as_of=state.get("as_of"),
            news=state.get("news_analysis"),
            params=decision.load_params(),
            days_to_earn=ind.get("days_to_earn"),
            match=state.get("setup_match", 1.0),
            hard=state.get("setup_hard", True),
            gaps=state.get("setup_gaps"),
            intraday=False,
            bar_complete=True,
            resistance=state.get("resistance"),
            next_resistance=state.get("next_resistance"),
            room_R=state.get("room_R"),
            at_new_high=state.get("at_new_high", False),
            resistance_rejected=state.get("resistance_rejected", False),
            position=state.get("position"),
        )

        state["signal"] = out["signal"]
        state["signal_confidence"] = out["confidence"]
        state["signal_score"] = out["score"]
        state["signal_detail"] = out["detail"]
        decision.record(state, out)  # shadow log: outcomes later teach the news weight
        return state
