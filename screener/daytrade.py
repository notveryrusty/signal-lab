"""Fake-money day trading on 5-minute bars.

Rules (opening-range breakout, long only, flat by the close):
  * The first 30 minutes (9:30-10:00) set the "opening range" high and low.
  * After 10:00, buy a stock when a 5-minute bar closes above the opening-range high, above VWAP,
    on at least 1.5x the day's average 5-minute volume so far. Max 3 positions, one trade per stock per day.
  * Stop: opening-range low, but never more than 1.5% below entry. Target: 2x the risk.
  * No new trades in the last hour. Everything is sold 10 minutes before the close.
Fills are at 5-minute bar closes plus slippage. "With fees" adds Wealthsimple's 1.5% currency
conversion on each US buy and each US sell (CAD account); TSX trades have no fee.
"""
from datetime import datetime, time as dtime, timedelta

import numpy as np
import pandas as pd

TZ = "America/Toronto"
MAX_POS = 3
SLIP = 0.0005           # 0.05% per side
FX_FEE = 0.015          # Wealthsimple CAD account, per US buy and per US sell
VOL_MULT = 1.5
MAX_RISK = 0.015
REWARD = 2.0
EARLY_CLOSE = {"2026-11-27": "13:00", "2026-12-24": "13:00", "2027-11-26": "13:00", "2027-12-24": "13:00"}


def session_end(day):
    hhmm = EARLY_CLOSE.get(str(day), "16:00")
    return datetime.combine(pd.Timestamp(day).date(), dtime.fromisoformat(hhmm))


def fetch_bars(tickers, period):
    import yfinance as yf
    df = yf.download(sorted(set(tickers)), period=period, interval="5m", group_by="ticker",
                     auto_adjust=False, prepost=False, threads=True, progress=False)
    out = {}
    for t in df.columns.get_level_values(0).unique():
        b = df[t][["Open", "High", "Low", "Close", "Volume"]].dropna()
        if len(b):
            b.index = b.index.tz_convert(TZ).tz_localize(None)
            out[t] = b
    print(f"intraday: {len(out)} of {len(set(tickers))} tickers, period {period}")
    return out


def day_slice(bars, day):
    d = pd.Timestamp(day).date()
    out = {}
    for t, b in bars.items():
        x = b[b.index.date == d]
        if len(x) >= 6:
            out[t] = x
    return out


MODES = {"gross": "All stocks, before fees", "ws": "All stocks, Wealthsimple fees", "tsx": "TSX only (no conversion fee)"}


def sim_day(day_bars, start_equity, day, mode, now=None):
    fees_on = mode == "ws"
    if mode == "tsx":
        day_bars = {t: b for t, b in day_bars.items() if t.endswith(".TO")}
    end = session_end(day)
    or_end = datetime.combine(pd.Timestamp(day).date(), dtime(10, 0))
    last_entry, flat_at = end - timedelta(minutes=60), end - timedelta(minutes=10)
    prep = {}
    for t, b in day_bars.items():
        orb = b[b.index < or_end]
        if len(orb) < 4:
            continue
        tp = (b["High"] + b["Low"] + b["Close"]) / 3
        prep[t] = {"b": b, "orh": orb["High"].max(), "orl": orb["Low"].min(),
                   "vwap": (tp * b["Volume"]).cumsum() / b["Volume"].cumsum().replace(0, np.nan),
                   "avgvol": b["Volume"].expanding().mean().shift(1), "us": not t.endswith(".TO")}
    cash, fees, pos, traded, trades, curve = float(start_equity), 0.0, {}, set(), [], []
    last_px = {}
    times = sorted(set().union(*[set(p["b"].index) for p in prep.values()])) if prep else []
    for ts in times:
        bar_end = ts + timedelta(minutes=5)
        if now is not None and bar_end > now:
            break
        for t, p in prep.items():
            if ts in p["b"].index:
                last_px[t] = p["b"].at[ts, "Close"]
        # exits
        for t in list(pos):
            p, P = pos[t], prep[t]
            if ts not in P["b"].index:
                continue
            bar = P["b"].loc[ts]
            px = why = None
            if bar["Low"] <= p["stop"]:
                px, why = min(p["stop"], bar["Open"]), "stop"
            elif bar["High"] >= p["target"]:
                px, why = max(p["target"], bar["Open"]), "target"
            elif bar_end >= flat_at:
                px, why = bar["Close"], "end of day"
            if px is not None:
                px *= (1 - SLIP)
                value = p["shares"] * px
                fee = value * FX_FEE if (fees_on and P["us"]) else 0.0
                cash += value - fee
                fees += fee
                pnl = value - fee - p["cost"]
                trades.append({"ticker": t, "in": p["time"], "out": bar_end.strftime("%H:%M"), "entry": round(p["entry"], 2),
                               "exit": round(px, 2), "pnl": round(pnl, 2), "ret": round(pnl / p["cost"], 4), "why": why})
                del pos[t]
        # entries
        equity = cash + sum(p["shares"] * last_px.get(t, p["entry"]) for t, p in pos.items())
        if ts >= or_end and bar_end <= last_entry and len(pos) < MAX_POS:
            cands = []
            for t, P in prep.items():
                if t in traded or t in pos or ts not in P["b"].index:
                    continue
                bar = P["b"].loc[ts]
                av = P["avgvol"].get(ts, np.nan)
                if (bar["Close"] > P["orh"] * 1.001 and bar["Close"] > P["vwap"].get(ts, np.inf)
                        and av and not np.isnan(av) and bar["Volume"] >= VOL_MULT * av):
                    cands.append((bar["Volume"] / av, t, bar["Close"]))
            for _, t, close in sorted(cands, reverse=True)[:MAX_POS - len(pos)]:
                amt = min(cash, equity / MAX_POS)
                if amt < 20:
                    break
                fee = amt * FX_FEE if (fees_on and prep[t]["us"]) else 0.0
                entry = close * (1 + SLIP)
                shares = (amt - fee) / entry
                stop = max(prep[t]["orl"], entry * (1 - MAX_RISK))
                if stop >= entry:
                    stop = entry * (1 - MAX_RISK)
                pos[t] = {"shares": shares, "entry": entry, "stop": stop, "target": entry + REWARD * (entry - stop),
                          "time": bar_end.strftime("%H:%M"), "cost": amt}
                cash -= amt
                fees += fee
                traded.add(t)
        equity = cash + sum(p["shares"] * last_px.get(t, p["entry"]) for t, p in pos.items())
        curve.append([bar_end.strftime("%H:%M"), round(equity, 2)])
    open_pos = [{"ticker": t, "in": p["time"], "entry": round(p["entry"], 2), "now": round(float(last_px.get(t, p["entry"])), 2),
                 "stop": round(p["stop"], 2), "target": round(p["target"], 2),
                 "pnl": round(p["shares"] * last_px.get(t, p["entry"]) - p["cost"], 2)} for t, p in pos.items()]
    end_eq = curve[-1][1] if curve else float(start_equity)
    return {"start": round(float(start_equity), 2), "end": end_eq, "fees": round(fees, 2),
            "trades": trades, "open": open_pos, "curve": curve}


def candidates(liquid, top_flags):
    return list(dict.fromkeys(list(top_flags) + list(liquid)))


def backtest(liquid, flags, spy_daily, start_cash=1000.0):
    """Replays the rules over the ~60 days of 5-minute history Yahoo provides."""
    flags = flags[flags["top"] == 1]
    recent = flags[flags["date"] >= (pd.Timestamp.today() - pd.Timedelta(days=95)).strftime("%Y-%m-%d")]
    bars = fetch_bars(list(liquid) + list(recent["ticker"].unique()), "59d")
    days = sorted({d for b in bars.values() for d in b.index.date})
    if not days:
        return None
    flag_dates = sorted(flags["date"].unique())
    eq = {m: start_cash for m in MODES}
    rows, all_trades = [], []
    for day in days:
        prev = [d for d in flag_dates if d < str(day)]
        top = flags[flags["date"] == prev[-1]]["ticker"].head(10).tolist() if prev else []
        cands = candidates(liquid, top)
        db = day_slice({t: bars[t] for t in cands if t in bars}, day)
        if not db:
            continue
        res = {m: sim_day(db, eq[m], day, m) for m in MODES}
        eq = {m: float(r["end"]) for m, r in res.items()}
        g = res["gross"]
        rows.append({"date": str(day), **eq, "trades": len(g["trades"]), "tsx_trades": len(res["tsx"]["trades"]),
                     "wins": int(sum(t["pnl"] > 0 for t in g["trades"])), "fees": float(res["ws"]["fees"])})
        all_trades += [dict(t, date=str(day)) for t in g["trades"]]
    spy = None
    if spy_daily is not None and len(rows):
        s = spy_daily[(spy_daily.index >= pd.Timestamp(rows[0]["date"])) & (spy_daily.index <= pd.Timestamp(rows[-1]["date"]))]
        if len(s) > 1:
            before = spy_daily[spy_daily.index < pd.Timestamp(rows[0]["date"])].dropna()
            base = before.iloc[-1] if len(before) else s.iloc[0]
            spy = {r["date"]: round(start_cash * float(s.asof(pd.Timestamp(r["date"]))) / float(base), 2) for r in rows}
    rets = [t["ret"] for t in all_trades]
    return {
        "days": rows, "spy": spy, "recent_trades": all_trades[-40:][::-1],
        "summary": {"start": rows[0]["date"], "end": rows[-1]["date"], "n_days": len(rows), "start_cash": start_cash,
                    **eq, "trades": len(all_trades), "modes": MODES,
                    "win_rate": float(np.mean([r > 0 for r in rets])) if rets else None,
                    "avg_trade": float(np.mean(rets)) if rets else None,
                    "green_days": sum(1 for i, r in enumerate(rows) if r["gross"] > (rows[i - 1]["gross"] if i else start_cash)),
                    "spy_end": list(spy.values())[-1] if spy else None},
    }
