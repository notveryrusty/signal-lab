"""Grading past flags, learning signal weights, and the fake-money portfolio."""
import numpy as np
import pandas as pd

from . import config as C


def grade(flags, closes):
    """Fill ret_h / ex_h: the stock's return h trading days after the flag, and how much it beat its benchmark."""
    flags = flags.copy()
    for h in C.HORIZONS:
        flags[f"ret_{h}"] = np.nan
        flags[f"ex_{h}"] = np.nan
    for market, c in closes.items():
        bench = C.BENCH[market]
        mask = flags["market"] == market
        if not mask.any() or bench not in c.columns:
            continue
        key = pd.MultiIndex.from_arrays([pd.to_datetime(flags.loc[mask, "date"]), flags.loc[mask, "ticker"]])
        for h in C.HORIZONS:
            fwd = c.shift(-h) / c - 1
            ex = fwd.sub(fwd[bench], axis=0)
            flags.loc[mask, f"ret_{h}"] = fwd.stack().reindex(key).values
            flags.loc[mask, f"ex_{h}"] = ex.stack().reindex(key).values
    return flags


def learn(flags):
    stats = {}
    ev = flags.dropna(subset=["ex_5"])
    split = ev["signals"].fillna("").str.split("|")
    for k, label in C.SIGNALS.items():
        sub = ev[split.apply(lambda s: k in s)]
        n = len(sub)
        mean5 = float(sub["ex_5"].mean()) if n else 0.0
        e20 = sub["ex_20"].dropna()
        shrink = n / (n + C.SHRINK_N)
        weight = float(np.clip(1 + shrink * mean5 / C.WEIGHT_SCALE, C.WEIGHT_MIN, C.WEIGHT_MAX)) if n else 1.0
        stats[k] = {
            "label": label, "n": n, "n_live": int((sub["source"] != "backfill").sum()),
            "hit5": float((sub["ex_5"] > 0).mean()) if n else None,
            "mean_ex1": float(sub["ex_1"].mean()) if n else None,
            "mean_ex5": mean5 if n else None,
            "mean_ex20": float(e20.mean()) if len(e20) else None,
            "trust": round(shrink, 3), "weight": round(weight, 3),
        }
    top = ev[ev["top"] == 1]
    summary = {
        "graded": len(ev), "total_flags": len(flags),
        "all_hit5": float((ev["ex_5"] > 0).mean()) if len(ev) else None,
        "all_mean_ex5": float(ev["ex_5"].mean()) if len(ev) else None,
        "top_hit5": float((top["ex_5"] > 0).mean()) if len(top) else None,
        "top_mean_ex5": float(top["ex_5"].mean()) if len(top) else None,
        "top_graded": len(top),
    }
    return stats, summary


def simulate(picks, closes, calendar):
    """Fake-money portfolio: buy each day's top picks at the close, sell HOLD_DAYS trading days later."""
    if picks.empty:
        return None
    dates = calendar[calendar >= picks["date"].min()]
    if len(dates) == 0:
        return None
    ff = {m: c.reindex(c.index.union(dates)).ffill().reindex(dates) for m, c in closes.items()}
    picks = picks.copy()
    pos_idx = np.searchsorted(dates.values, picks["date"].values)
    picks = picks[pos_idx < len(dates)]
    picks["di"] = pos_idx[pos_idx < len(dates)]
    by_day = {i: g for i, g in picks.groupby("di")}

    bench_px = ff["US"][C.BENCH["US"]] if C.BENCH["US"] in ff.get("US", pd.DataFrame()).columns else None
    cash, positions, trades, curve = float(C.START_CASH), [], [], []
    for i, d in enumerate(dates):
        px = lambda p: ff[p["market"]].at[d, p["ticker"]]
        for p in [p for p in positions if p["exit_i"] <= i]:
            price = px(p)
            if np.isnan(price):
                price = p["entry_price"]
            cash += p["shares"] * price * (1 - C.COST)
            trades.append({"ticker": p["ticker"], "market": p["market"], "entry_date": p["entry_date"],
                           "exit_date": d.strftime("%Y-%m-%d"),
                           "ret": price * (1 - C.COST) / (p["entry_price"] / (1 - C.COST)) - 1})
            positions.remove(p)
        value = lambda: sum(p["shares"] * (px(p) if not np.isnan(px(p)) else p["entry_price"]) for p in positions)
        equity = cash + value()
        for _, r in (by_day.get(i, pd.DataFrame()).iterrows()):
            price = ff[r["market"]].at[d, r["ticker"]]
            amt = min(equity * C.SLOT_FRACTION, cash)
            if np.isnan(price) or amt < 50:
                continue
            positions.append({"ticker": r["ticker"], "market": r["market"], "entry_date": d.strftime("%Y-%m-%d"),
                              "entry_price": price, "shares": amt * (1 - C.COST) / price, "exit_i": i + C.HOLD_DAYS})
            cash -= amt
        equity = cash + value()
        b = float(C.START_CASH * bench_px.iloc[i] / bench_px.iloc[0]) if bench_px is not None else None
        curve.append({"d": d.strftime("%Y-%m-%d"), "eq": round(equity, 2), "bench": round(b, 2) if b else None})

    last = curve[-1]
    rets = [t["ret"] for t in trades]
    open_pos = [{"ticker": p["ticker"], "market": p["market"], "entry_date": p["entry_date"],
                 "entry_price": round(p["entry_price"], 2),
                 "now": round(float(ff[p["market"]].at[dates[-1], p["ticker"]]), 2),
                 "days_left": max(p["exit_i"] - (len(dates) - 1), 0)} for p in positions]
    return {
        "curve": curve, "open": open_pos,
        "closed": [dict(t, ret=round(t["ret"], 4)) for t in trades[-40:]][::-1],
        "summary": {
            "start": curve[0]["d"], "days": len(curve), "equity": last["eq"],
            "ret": last["eq"] / C.START_CASH - 1,
            "bench_ret": (last["bench"] / C.START_CASH - 1) if last["bench"] else None,
            "trades": len(trades), "win_rate": float(np.mean([r > 0 for r in rets])) if rets else None,
            "avg_trade": float(np.mean(rets)) if rets else None,
        },
    }
