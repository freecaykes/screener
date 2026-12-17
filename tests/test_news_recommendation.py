import json

from agent import decision
from agent.agent import TickerAgent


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


def _news(recommendation, sentiment: float = 0.0, materiality: float = 0.2) -> dict:
    return {
        "sentiment": sentiment,
        "thesis": "intact",
        "materiality": materiality,
        "recommendation": recommendation,
        "reason": "test",
        "plan": "test",
    }


def _decide(news, **overrides):
    kwargs = {
        "setup": "breakout_buy",
        "p_info": _p_info(),
        "atr_pct": 2.0,
        "last_close": 100.0,
        "as_of": "2026-11-11",
        "news": news,
        "intraday": False,
        "bar_complete": True,
    }
    kwargs.update(overrides)
    return decision.decide(**kwargs)


def test_parse_news_recommendation():
    out = TickerAgent._parse_news(
        json.dumps(
            {
                "sentiment": 0.5,
                "thesis": "improved",
                "materiality": 0.4,
                "recommendation": "buy",
                "reason": "r",
                "plan": "p",
            }
        )
    )
    assert out["recommendation"] == "BUY"

    out = TickerAgent._parse_news('{"recommendation": "MAYBE"}')
    assert out["recommendation"] is None

    out = TickerAgent._parse_news("0.5")
    assert out["recommendation"] is None


def test_news_effect_recommendation_actions():
    sell = decision.news_effect("breakout_buy", _news("SELL", materiality=0.0))
    assert sell["sell_exit"] is True
    assert sell["block_buy"] is True

    hold = decision.news_effect("pullback_buy", _news("HOLD"))
    assert hold["sell_exit"] is False
    assert hold["block_buy"] is True

    buy = decision.news_effect("pullback_buy", _news("BUY"))
    assert buy["sell_exit"] is False
    assert buy["block_buy"] is False

    missing = decision.news_effect(
        "pullback_buy", {"sentiment": -0.9, "thesis": "damaged", "materiality": 1.0}
    )
    assert missing["recommendation"] is None
    assert missing["sell_exit"] is False
    assert missing["block_buy"] is False


def test_decide_buy_recommendation_permits_buy():
    out = _decide(_news("BUY"))
    assert out["signal"] == "BUY"
    assert out["detail"]["llm_recommendation"] == "BUY"


def test_decide_hold_recommendation_blocks_buy():
    out = _decide(_news("HOLD"))
    assert out["signal"] == "HOLD"
    assert out["detail"]["llm_recommendation"] == "HOLD"
    assert "recommends HOLD" in out["detail"]["reason"]


def test_decide_sell_recommendation_emits_sell_without_resistance_rejection():
    out = _decide(_news("SELL", materiality=0.0))
    assert out["signal"] == "SELL"
    assert out["detail"]["llm_recommendation"] == "SELL"
    assert "LLM recommends SELL" in out["detail"]["reason"]


def test_decide_missing_recommendation_does_not_block_or_sell():
    out = _decide({"sentiment": 0.0, "thesis": "intact", "materiality": 0.2})
    assert out["signal"] == "BUY"
    assert out["detail"]["llm_recommendation"] is None


def test_record_logs_recommendation(tmp_path):
    log = tmp_path / "signal_log.jsonl"
    state = {
        "ticker": "TESTREC",
        "as_of": "2026-11-11",
        "indicators": {"atr_pct": 2.0},
        "headlines": ["a headline"],
    }
    out = _decide(_news("HOLD"))
    decision.record(state, out, path=str(log))
    row = json.loads(log.read_text().splitlines()[0])
    assert row["recommendation"] == "HOLD"
