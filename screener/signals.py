"""Signal rules. Each returns a True/False table (dates x tickers) so history and today use the same code."""
import pandas as pd

from . import config as C


def rsi(c, n=14):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def compute(P):
    c, o, h, v = P["close"], P["open"], P["high"], P["volume"]
    pc = c.shift(1)
    r1 = c / pc - 1
    vol_ratio = v / v.rolling(50, min_periods=40).mean().shift(1)
    dollar_vol = (c * v).rolling(20, min_periods=15).mean()
    liquid = (c >= C.MIN_PRICE) & (dollar_vol >= C.MIN_DOLLAR_VOLUME)
    sma50 = c.rolling(50).mean()
    sma200 = c.rolling(200).mean()
    hi50 = h.rolling(50).max().shift(1)
    hi252 = h.rolling(252, min_periods=200).max().shift(1)
    mom = c / c.shift(63) - 1
    mrank = mom.rank(axis=1, pct=True)
    gap = o / pc - 1
    R = rsi(c)

    new_high = c > hi252
    S = {
        "vol_spike": (vol_ratio >= 2.5) & (r1 >= 0.01),
        "breakout_50d": (c > hi50) & ~new_high,
        "high_52w": new_high,
        "momentum_entry": (mrank >= 0.9) & (mrank.shift(1) < 0.9) & (c > sma50),
        "gap_up": (gap >= 0.04) & (c >= o),
        "rsi_bounce": (R >= 30) & (R.shift(1) < 30) & (c > sma200),
    }
    S = {k: (x & liquid).fillna(False).astype(bool) for k, x in S.items()}
    M = {"close": c, "ret1": r1, "vol_ratio": vol_ratio, "gap": gap, "rsi": R,
         "mom63": mom, "mom_rank": mrank, "liquid": liquid}
    return S, M


def add_buzz(S, M, buzz, market):
    """Reddit buzz only exists for today, so it's added to the latest row only (US stocks)."""
    b = pd.DataFrame(False, index=S["vol_spike"].index, columns=S["vol_spike"].columns)
    hits = {}
    if buzz and market == "US":
        last = b.index[-1]
        for t in b.columns:
            x = buzz.get(t)
            if x and x["mentions"] >= 15 and x["mentions"] >= 3 * max(x["prev"], 1) and bool(M["liquid"].at[last, t]):
                b.at[last, t] = True
                hits[t] = x
    S["reddit_buzz"] = b
    return hits


def flags_table(S, M, dates, weights):
    parts = {k: S[k].loc[dates].stack() for k in S}
    F = pd.DataFrame(parts).fillna(False).astype(bool)
    F = F[F.any(axis=1)]
    cols = ["date", "ticker", "score", "signals", "entry", "vol_ratio"]
    if F.empty:
        return pd.DataFrame(columns=cols)
    F.index.names = ["date", "ticker"]
    w = pd.Series({k: weights.get(k, 1.0) for k in F.columns})
    out = pd.DataFrame({
        "score": (F.astype(float) * w).sum(axis=1).round(3),
        "signals": F.apply(lambda r: "|".join(k for k in F.columns if r[k]), axis=1),
        "entry": M["close"].stack().reindex(F.index),
        "vol_ratio": M["vol_ratio"].stack().reindex(F.index).round(2),
    })
    return out.reset_index()[cols]


def reasons(sigs, t, d, M, buzz_hits):
    """Plain-English 'why it was flagged' lines for the watchlist."""
    g = lambda k: M[k].at[d, t]
    out = []
    for s in sigs:
        if s == "vol_spike":
            out.append(f"Volume {g('vol_ratio'):.1f}x its 50-day average on a {g('ret1'):+.1%} day")
        elif s == "breakout_50d":
            out.append("Closed above its highest price of the last 50 days")
        elif s == "high_52w":
            out.append("Closed at a new 52-week high")
        elif s == "momentum_entry":
            out.append(f"3-month return {g('mom63'):+.1%} just moved into the top 10% of its market")
        elif s == "gap_up":
            out.append(f"Opened {g('gap'):+.1%} above yesterday's close and held it")
        elif s == "rsi_bounce":
            out.append(f"RSI climbed back above 30 ({g('rsi'):.0f}) while still above its 200-day average")
        elif s == "reddit_buzz":
            x = buzz_hits.get(t, {})
            out.append(f"Reddit mentions {x.get('mentions', 0)} vs {x.get('prev', 0)} the day before")
    return out


def longterm(P):
    """Long-term candidates: steady uptrend, strong 12-month momentum, calmer than average, near highs."""
    c, v = P["close"], P["volume"]
    r1 = c / c.shift(1) - 1
    sma200 = c.rolling(200).mean()
    liquid = (c >= C.MIN_PRICE) & ((c * v).rolling(20, min_periods=15).mean() >= C.MIN_DOLLAR_VOLUME)
    mom = c.shift(21) / c.shift(252) - 1                    # 12-month return, skipping the last month
    vol = r1.rolling(252, min_periods=200).std() * (252 ** 0.5)
    dd = c / c.rolling(252, min_periods=200).max() - 1
    ok = (c > sma200) & (sma200 > sma200.shift(20)) & (dd >= -0.15) & liquid
    mrank = mom.rank(axis=1, pct=True)
    vrank = vol.rank(axis=1, pct=True)
    score = (0.6 * mrank + 0.4 * (1 - vrank)).where(ok & (mrank >= 0.6))
    return score, {"mom12": mom, "vol": vol, "dd": dd, "above200": c / sma200 - 1, "close": c}
