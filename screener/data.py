"""Price data (Yahoo Finance via yfinance) and Reddit mention counts (ApeWisdom)."""
import time

import pandas as pd
import requests

FIELDS = ["Open", "High", "Low", "Close", "Volume"]


def download_prices(tickers, period="2y", chunk=100):
    import yfinance as yf

    frames = []
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        for attempt in range(3):
            try:
                df = yf.download(part, period=period, interval="1d", group_by="ticker",
                                 auto_adjust=True, threads=True, progress=False)
                frames.append(df)
                break
            except Exception as e:
                print(f"download retry {attempt + 1}: {e}")
                time.sleep(5)
    df = pd.concat(frames, axis=1)
    panels = {}
    for f in FIELDS:
        p = df.xs(f, axis=1, level=1)
        p.index = pd.to_datetime(p.index).tz_localize(None).normalize()
        panels[f.lower()] = p.astype(float)
    good = panels["close"].columns[panels["close"].notna().sum() > 60]
    for k in panels:
        panels[k] = panels[k][good]
    print(f"prices: {len(good)} of {len(tickers)} tickers have data")
    return panels


def reddit_buzz(pages=4):
    """Ticker -> {mentions, prev} from ApeWisdom (Reddit stock-subreddit mention counts, last 24h)."""
    out = {}
    try:
        for page in range(1, pages + 1):
            r = requests.get(f"https://apewisdom.io/api/v1.0/filter/all-stocks/page/{page}", timeout=20,
                             headers={"User-Agent": "Mozilla/5.0 (personal stock screener)"})
            r.raise_for_status()
            for it in r.json().get("results", []):
                t = str(it.get("ticker", "")).upper().replace(".", "-")
                out[t] = {"mentions": int(it.get("mentions") or 0), "prev": int(it.get("mentions_24h_ago") or 0)}
        print(f"buzz: {len(out)} tickers")
        return out
    except Exception as e:
        print(f"buzz unavailable: {e}")
        return out or None


def analyst_info(tickers):
    """Analyst consensus + basics from Yahoo for a short list of tickers. Missing fields are fine."""
    import yfinance as yf
    out = {}
    for t in tickers:
        try:
            i = yf.Ticker(t).info or {}
            out[t] = {k: i.get(k) for k in ("targetMeanPrice", "targetLowPrice", "targetHighPrice",
                                             "numberOfAnalystOpinions", "recommendationKey", "sector",
                                             "industry", "trailingPE", "forwardPE", "dividendYield", "marketCap")}
            time.sleep(0.3)
        except Exception as e:
            print(f"info {t}: {e}")
    return out
