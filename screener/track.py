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
    flags["peak_ret"] = np.nan
    flags["peak_day"] = np.nan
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
        # Best close within the next 20 trading days, and which day it came on (for timing estimates)
        cube = np.stack([(c.shift(-h) / c - 1).values for h in range(1, 21)])
        full = c.shift(-20).notna().values
        filled = np.where(np.isnan(cube), -np.inf, cube)
        peak = np.where(full, filled.max(axis=0), np.nan)
        pday = np.where(full, filled.argmax(axis=0) + 1, np.nan)
        flags.loc[mask, "peak_ret"] = pd.DataFrame(peak, c.index, c.columns).stack().reindex(key).values
        flags.loc[mask, "peak_day"] = pd.DataFrame(pday, c.index, c.columns).stack().reindex(key).values
    return flags


def timing(graded, sigs, stats, min_n=30):
    """How past flags like this one played out: typical day of the best close, and outcomes."""
    ev = graded.dropna(subset=["peak_day"])
    same = ev[ev["signals"] == "|".join(sigs)]
    basis = "past flags with the same signals"
    if len(same) < min_n:
        lead = max(sigs, key=lambda k: stats.get(k, {}).get("n", 0))
        same = ev[ev["signals"].fillna("").str.split("|").apply(lambda s: lead in s)]
        basis = f"past '{C.SIGNALS[lead]}' flags"
    n = len(same)
    if n < 10:
        return None
    return {
        "n": n, "basis": basis,
        "peak_day_median": int(same["peak_day"].median()),
        "peak_day_q1": int(same["peak_day"].quantile(0.25)), "peak_day_q3": int(same["peak_day"].quantile(0.75)),
        "peak_ret_median": float(same["peak_ret"].median()),
        "hit5_in20": float((same["peak_ret"] >= 0.05).mean()),
        "ret5_median": float(same["ret_5"].median()), "ret20_median": float(same["ret_20"].median()),
        "down20": float((same["ret_20"] < 0).mean()),
    }


def grade_lt(lt, closes, horizons=(20, 60, 120)):
    lt = lt.copy()
    for h in horizons:
        lt[f"ret_{h}"] = np.nan
        lt[f"ex_{h}"] = np.nan
    for market, c in closes.items():
        bench = C.BENCH[market]
        mask = lt["market"] == market
        if not mask.any() or bench not in c.columns:
            continue
        key = pd.MultiIndex.from_arrays([pd.to_datetime(lt.loc[mask, "date"]), lt.loc[mask, "ticker"]])
        for h in horizons:
            fwd = c.shift(-h) / c - 1
            lt.loc[mask, f"ret_{h}"] = fwd.stack().reindex(key).values
            lt.loc[mask, f"ex_{h}"] = fwd.sub(fwd[bench], axis=0).stack().reindex(key).values
    return lt


def lt_summary(lt):
    out = {}
    for h in (20, 60, 120):
        e = lt[f"ex_{h}"].dropna()
        out[str(h)] = {"n": len(e), "hit": float((e > 0).mean()) if len(e) else None,
                       "mean_ex": float(e.mean()) if len(e) else None,
                       "median_ret": float(lt[f"ret_{h}"].dropna().median()) if len(e) else None}
    return out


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


def baseline(closes, days=250):
    """What any stock does on a random day, so flag results have something to be compared against."""
    peaks, pdays, r20 = [], [], []
    for market, c in closes.items():
        c = c.drop(columns=[C.BENCH[market]], errors="ignore").iloc[-(days + 20):]
        cube = np.stack([(c.shift(-h) / c - 1).values for h in range(1, 21)])[:, :-20]
        ok = ~np.isnan(cube).any(axis=0)
        peaks.append(cube.max(axis=0)[ok]); pdays.append(cube.argmax(axis=0)[ok] + 1); r20.append(cube[-1][ok])
    peaks, pdays, r20 = map(np.concatenate, (peaks, pdays, r20))
    if not len(peaks):
        return None
    return {"hit5_in20": float((peaks >= 0.05).mean()), "peak_day_median": int(np.median(pdays)),
            "ret20_median": float(np.median(r20)), "down20": float((r20 < 0).mean())}
