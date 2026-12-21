"""Long-term fake-money portfolio: holds the top long-term candidates, reviewed once a month.

  * Starts with $1,000 split evenly across the top 5 long-term candidates (fractional shares).
  * First trading day of each month: sell anything that's no longer in the top 20 long-term ranking
    (lost its uptrend, momentum or calm), and replace it with the best candidate not already held.
  * "After fees" subtracts Wealthsimple's 1.5% currency conversion on each US buy and US sell (CAD account).
"""
import numpy as np
import pandas as pd

SLOTS = 5
KEEP_RANK = 20
FX_FEE = 0.015


def _px(closes, market, t, d):
    s = closes[market][t].loc[:d].dropna()
    return float(s.iloc[-1]) if len(s) else np.nan


def update(state, lt_ranked, closes, today, spy, start_date="2026-12-21", start_cash=1000.0):
    """lt_ranked: list of dicts (ticker, market) for today's long-term ranking, best first."""
    if state is None:
        state = {"start_date": start_date, "start_cash": start_cash, "cash": start_cash, "fees": 0.0,
                 "holdings": [], "trades": [], "history": [], "last_review": None, "spy_start": None}
    if today < state["start_date"] or not lt_ranked:
        return state
    d = pd.Timestamp(today)
    month = today[:7]
    top = [r["ticker"] for r in lt_ranked[:KEEP_RANK]]
    info = {r["ticker"]: r for r in lt_ranked}

    def sell(h, why):
        px = _px(closes, h["market"], h["ticker"], d)
        value = h["shares"] * px
        fee = value * FX_FEE if h["market"] == "US" else 0.0
        state["cash"] += value
        state["fees"] += fee
        state["trades"].append({"date": today, "action": "sell", "ticker": h["ticker"], "price": round(px, 2),
                                "value": round(value, 2), "ret": round(px / h["entry"] - 1, 4), "why": why})

    def buy(r, amount):
        px = _px(closes, r["market"], r["ticker"], d)
        if np.isnan(px) or amount < 10:
            return
        fee = amount * FX_FEE if r["market"] == "US" else 0.0
        state["cash"] -= amount
        state["fees"] += fee
        state["holdings"].append({"ticker": r["ticker"], "market": r["market"], "name": r.get("name", ""),
                                  "shares": amount / px, "entry": px, "date": today})
        state["trades"].append({"date": today, "action": "buy", "ticker": r["ticker"], "price": round(px, 2),
                                "value": round(amount, 2), "why": "new pick" if state["last_review"] else "starting portfolio"})

    if state["last_review"] is None or month > state["last_review"][:7]:
        keep = []
        for h in state["holdings"]:
            if h["ticker"] in top:
                keep.append(h)
            else:
                sell(h, "dropped out of the long-term top 20")
        state["holdings"] = keep
        free = SLOTS - len(keep)
        if free > 0:
            held = {h["ticker"] for h in keep}
            new = [r for r in lt_ranked if r["ticker"] not in held][:free]
            per = state["cash"] / max(len(new), 1)
            for r in new:
                buy(r, per)
        state["last_review"] = today

    value = state["cash"] + sum(h["shares"] * _px(closes, h["market"], h["ticker"], d) for h in state["holdings"])
    if state["spy_start"] is None and spy is not None:
        state["spy_start"] = float(spy.loc[:d].dropna().iloc[-1])
    spy_val = state["start_cash"] * float(spy.loc[:d].dropna().iloc[-1]) / state["spy_start"] if spy is not None else None
    state["history"] = [h for h in state["history"] if h["d"] != today] + [
        {"d": today, "value": round(value, 2), "net": round(value - state["fees"], 2), "spy": round(spy_val, 2) if spy_val else None}]
    for h in state["holdings"]:
        h["now"] = round(_px(closes, h["market"], h["ticker"], d), 2)
        h["ret"] = round(h["now"] / h["entry"] - 1, 4)
        h["value"] = round(h["shares"] * h["now"], 2)
    state["value"], state["net"] = round(value, 2), round(value - state["fees"], 2)
    state["updated"] = today
    return state
