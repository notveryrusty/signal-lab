"""Which stocks to scan: S&P 500 (US) + S&P/TSX 60 (Canada), pulled from Wikipedia with fallbacks."""
import io
import json
import os

import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0 (personal stock screener)"}
SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
TSX60_URL = "https://en.wikipedia.org/wiki/S%26P/TSX_60"

FALLBACK = {
    "US": [("AAPL", "Apple"), ("MSFT", "Microsoft"), ("NVDA", "Nvidia"), ("AMZN", "Amazon"),
           ("GOOGL", "Alphabet"), ("META", "Meta Platforms"), ("TSLA", "Tesla"), ("AVGO", "Broadcom"),
           ("JPM", "JPMorgan Chase"), ("V", "Visa"), ("LLY", "Eli Lilly"), ("XOM", "ExxonMobil"),
           ("COST", "Costco"), ("NFLX", "Netflix"), ("AMD", "AMD"), ("CRM", "Salesforce")],
    "CA": [("RY.TO", "Royal Bank of Canada"), ("TD.TO", "TD Bank"), ("SHOP.TO", "Shopify"),
           ("ENB.TO", "Enbridge"), ("CNR.TO", "CN Rail"), ("CP.TO", "CPKC"), ("BMO.TO", "BMO"),
           ("BNS.TO", "Scotiabank"), ("CNQ.TO", "Canadian Natural"), ("SU.TO", "Suncor"),
           ("ATD.TO", "Couche-Tard"), ("WCN.TO", "Waste Connections"), ("CSU.TO", "Constellation Software"),
           ("BAM.TO", "Brookfield Asset Mgmt"), ("MFC.TO", "Manulife"), ("TRI.TO", "Thomson Reuters")],
}


def _tables(url):
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    return pd.read_html(io.StringIO(r.text))


def _col(df, *words):
    for c in df.columns:
        if any(w in str(c).lower() for w in words):
            return c
    return None


def sp500():
    for t in _tables(SP500_URL):
        sym = _col(t, "symbol", "ticker")
        if sym is not None and len(t) > 400:
            name = _col(t, "security", "company") or t.columns[1]
            return [(str(s).strip().upper().replace(".", "-"), str(n)) for s, n in zip(t[sym], t[name])]
    raise ValueError("S&P 500 table not found")


def tsx60():
    for t in _tables(TSX60_URL):
        sym = _col(t, "symbol", "ticker")
        if sym is not None and 50 <= len(t) <= 75:
            name = _col(t, "company", "name", "constituent") or next(c for c in t.columns if c != sym)
            out = []
            for s, n in zip(t[sym], t[name]):
                s = str(s).strip().upper().replace("TSX:", "").strip().replace(".", "-")
                if s.endswith("-TO"):
                    s = s[:-3]
                out.append((s + ".TO", str(n)))
            return out
    raise ValueError("TSX 60 table not found")


def load_universe(cache_path):
    cached = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            cached = json.load(f)
    uni = {}
    for market, fn in (("US", sp500), ("CA", tsx60)):
        try:
            rows = fn()
            print(f"universe: {market} {len(rows)} tickers from Wikipedia")
        except Exception as e:  # network or page layout changed
            rows = [(t, v["name"]) for t, v in cached.items() if v["market"] == market] or FALLBACK[market]
            print(f"universe: {market} fetch failed ({e}); using {len(rows)} cached/fallback tickers")
        for t, n in rows:
            uni[t] = {"name": n, "market": market}
    with open(cache_path, "w") as f:
        json.dump(uni, f, indent=0)
    return uni
