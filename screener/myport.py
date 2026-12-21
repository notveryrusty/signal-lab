"""Daily data for your own holdings: prices, trend, vs-market, analyst views, payouts and news.
Only tickers live in the repo (my_tickers.txt). Share counts and costs are kept in the browser."""
import numpy as np
import pandas as pd

PERIODS = {"1d": 1, "1w": 5, "1m": 21, "3m": 63, "1y": 252}


def _news(tk):
    out = []
    try:
        for n in (tk.news or [])[:6]:
            c = n.get("content", n)
            url = (c.get("canonicalUrl") or {}).get("url") or c.get("link")
            out.append({"title": c.get("title"), "url": url,
                        "source": (c.get("provider") or {}).get("displayName") or c.get("publisher"),
                        "date": str(c.get("pubDate") or c.get("providerPublishTime") or "")[:10]})
    except Exception as e:
        print(f"news: {e}")
    return [x for x in out if x["title"]]


def build(tickers, flags_today=None, fetch=True, closes=None):
    if fetch or closes is None:
        import yfinance as yf
    if closes is None:
        df = yf.download(list(tickers) + ["SPY"], period="2y", interval="1d", auto_adjust=True, progress=False)
        closes = df["Close"]
        closes.index = pd.to_datetime(closes.index).tz_localize(None)
    spy = closes["SPY"].dropna()
    out = {"date": closes.index[-1].strftime("%Y-%m-%d"), "holdings": {}}
    for t in tickers:
        if t not in closes or closes[t].dropna().empty:
            continue
        c = closes[t].dropna()
        px = float(c.iloc[-1])
        r = {"close": round(px, 2), "returns": {}, "vs_spy": {}}
        for k, n in PERIODS.items():
            if len(c) > n:
                a = px / float(c.iloc[-1 - n]) - 1
                s = float(spy.iloc[-1]) / float(spy.asof(c.index[-1 - n])) - 1
                r["returns"][k], r["vs_spy"][k] = round(a, 4), round(a - s, 4)
        last = c.iloc[-252:]
        r["hi52"], r["lo52"] = round(float(last.max()), 2), round(float(last.min()), 2)
        r["off_high"] = round(px / float(last.max()) - 1, 4)
        sma50, sma200 = c.rolling(50).mean().iloc[-1], c.rolling(200).mean().iloc[-1]
        r["above50"] = bool(px > sma50) if not np.isnan(sma50) else None
        r["above200"] = bool(px > sma200) if not np.isnan(sma200) else None
        r["vol"] = round(float(c.pct_change().iloc[-252:].std() * np.sqrt(252)), 4)
        r["spark"] = [round(float(x), 2) for x in c.iloc[-63:]]
        r["flagged"] = (flags_today or {}).get(t)
        if fetch:
            tk = yf.Ticker(t)
            try:
                i = tk.info or {}
                r["info"] = {k: i.get(k) for k in ("shortName", "longName", "quoteType", "sector", "industry", "targetMeanPrice",
                                                   "targetLowPrice", "targetHighPrice", "numberOfAnalystOpinions",
                                                   "recommendationKey", "trailingPE", "forwardPE", "marketCap", "yield",
                                                   "dividendYield", "longBusinessSummary")}
                if r["info"].get("longBusinessSummary"):
                    r["info"]["longBusinessSummary"] = r["info"]["longBusinessSummary"][:600]
            except Exception as e:
                print(f"info {t}: {e}")
            try:
                d = tk.dividends
                if len(d):
                    d.index = pd.to_datetime(d.index).tz_localize(None)
                    yr = d[d.index >= d.index[-1] - pd.Timedelta(days=365)]
                    r["payouts"] = {"last12m_per_share": round(float(yr.sum()), 4), "count12m": int(len(yr)),
                                    "yield12m": round(float(yr.sum()) / px, 4),
                                    "recent": [{"date": x.strftime("%Y-%m-%d"), "amount": round(float(v), 4)} for x, v in d.iloc[-6:].items()],
                                    "all": [{"date": x.strftime("%Y-%m-%d"), "amount": round(float(v), 4)} for x, v in d.iloc[-60:].items()]}
            except Exception as e:
                print(f"dividends {t}: {e}")
            r["news"] = _news(tk)
        out["holdings"][t] = r
    print(f"my portfolio: {len(out['holdings'])} holdings")
    return out
