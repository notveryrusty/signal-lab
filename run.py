"""Daily run: scan -> flag -> grade old flags -> learn weights -> paper trade -> write site data -> notify.

    python run.py          real data (needs internet; this is what GitHub Actions runs)
    python run.py --fake   synthetic prices, for testing the pipeline offline
"""
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from screener import config as C
from screener import notify, signals, track
from screener.universe import load_universe

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "data")
FLAGS_CSV = os.path.join(DATA, "flags.csv")
LT_CSV = os.path.join(DATA, "longterm_flags.csv")
LT_TOP = 10


def fake_inputs(seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=520)
    uni, closes, panels = {}, {}, {f: {} for f in ["open", "high", "low", "close", "volume"]}
    for market, n, bench in (("US", 90, "SPY"), ("CA", 30, "XIU.TO")):
        mkt = rng.normal(0.0004, 0.01, len(dates))
        names = [f"FK{i:02d}" + (".TO" if market == "CA" else "") for i in range(n)] + [bench]
        for t in names:
            hot = rng.random(len(dates)) < 0.03          # occasional news days: big volume + drift after
            r = mkt + rng.normal(0, 0.018, len(dates)) + hot * rng.normal(0.03, 0.03, len(dates))
            r[1:] += 0.004 * np.convolve(hot, np.ones(5), "full")[:len(dates) - 1]
            if t == bench:
                r = mkt
            c = 50 * np.exp(np.cumsum(r))
            o = c / np.exp(r) * np.exp(rng.normal(0, 0.004, len(dates)) + hot * 0.02)
            panels["close"][t], panels["open"][t] = c, o
            panels["high"][t] = np.maximum(c, o) * (1 + abs(rng.normal(0, 0.006, len(dates))))
            panels["low"][t] = np.minimum(c, o) * (1 - abs(rng.normal(0, 0.006, len(dates))))
            panels["volume"][t] = rng.lognormal(14, 0.3, len(dates)) * (1 + 3 * hot)
            if t != bench:
                uni[t] = {"name": f"Fake Co {t}", "market": market}
    P = {k: pd.DataFrame(v, index=dates) for k, v in panels.items()}
    drop = int(os.environ.get("FAKE_DROP", "0"))   # test helper: pretend it's N trading days ago
    if drop:
        P = {k: v.iloc[:-drop] for k, v in P.items()}
    buzz = {"FK03": {"mentions": 120, "prev": 10}}
    return uni, P, buzz


def real_inputs():
    from screener.data import download_prices, reddit_buzz
    uni = load_universe(os.path.join(DATA, "universe.json"))
    P = download_prices(sorted(uni) + list(C.BENCH.values()))
    return uni, P, reddit_buzz()


def split_markets(uni, P):
    out = {}
    for market, bench in C.BENCH.items():
        cols = [t for t in P["close"].columns if uni.get(t, {}).get("market") == market or t == bench]
        sub = {k: v[cols] for k, v in P.items()}
        rows = sub["close"].drop(columns=[bench], errors="ignore").notna().sum(axis=1) > len(cols) * 0.3
        out[market] = {k: v[rows] for k, v in sub.items()}
    return out


def main(fake=False):
    os.makedirs(DATA, exist_ok=True)
    uni, P, buzz = fake_inputs() if fake else real_inputs()
    markets = split_markets(uni, P)
    closes = {m: mp["close"] for m, mp in markets.items()}

    cols = ["date", "ticker", "market", "source", "score", "signals", "entry", "vol_ratio", "top"]
    log = pd.read_csv(FLAGS_CSV) if os.path.exists(FLAGS_CSV) else pd.DataFrame(columns=cols)
    log = log[cols]

    lt_cols = ["date", "ticker", "market", "source", "score", "entry"]
    lt_log = pd.read_csv(LT_CSV)[lt_cols] if os.path.exists(LT_CSV) else pd.DataFrame(columns=lt_cols)
    lt_new = []
    lt_rank_all = []

    # Weights learned from everything graded so far
    weights = {k: 1.0 for k in C.SIGNALS}
    if len(log):
        st, _ = track.learn(track.grade(log, closes))
        weights = {k: v["weight"] for k, v in st.items()}

    new_rows, live_ctx = [], {}
    for market, mp in markets.items():
        bench = C.BENCH[market]
        idx = mp["close"].index
        latest = idx[-1]
        latest_s = latest.strftime("%Y-%m-%d")
        log = log[~((log["market"] == market) & (log["date"] == latest_s))]   # re-runs replace today's rows
        S, M = signals.compute({k: v.drop(columns=[bench], errors="ignore") for k, v in mp.items()})
        hits = signals.add_buzz(S, M, buzz, market)
        had_log = (log["market"] == market).any()
        last_logged = pd.Timestamp(log.loc[log["market"] == market, "date"].max()) if had_log else None
        window = idx[-(C.BACKFILL_DAYS + 1):]
        todo = [d for d in window if last_logged is None or d > last_logged]
        for d in todo:
            src = "live" if d == latest else ("catchup" if had_log else "backfill")
            w = weights if src != "backfill" else {k: 1.0 for k in C.SIGNALS}
            ft = signals.flags_table(S, M, [d], w)
            if len(ft):
                ft["market"], ft["source"] = market, src
                new_rows.append(ft)
        live_ctx[market] = (latest, M, hits)

        # Long-term candidates: backfill weekly, then every run
        lt_log = lt_log[~((lt_log["market"] == market) & (lt_log["date"] == latest_s))]
        LS, LX = signals.longterm({k: v.drop(columns=[bench], errors="ignore") for k, v in mp.items()})
        lt_had = (lt_log["market"] == market).any()
        lt_last = pd.Timestamp(lt_log.loc[lt_log["market"] == market, "date"].max()) if lt_had else None
        for i, d in enumerate(window):
            if lt_last is not None and d <= lt_last:
                continue
            is_live = d == latest
            if not is_live and not lt_had and (len(window) - 1 - i) % 5:
                continue
            row = LS.loc[d].dropna().sort_values(ascending=False).head(LT_TOP)
            for t, sc in row.items():
                lt_new.append({"date": d.strftime("%Y-%m-%d"), "ticker": t, "market": market,
                               "source": "live" if is_live else ("catchup" if lt_had else "backfill"),
                               "score": round(float(sc), 4), "entry": float(LX["close"].at[d, t])})
        live_ctx[market] = (latest, M, hits, LX)
        lt_rank_all += [{"ticker": t, "market": market, "name": uni.get(t, {}).get("name", ""), "score": float(v)}
                        for t, v in LS.loc[latest].dropna().items()]
        print(f"{market}: latest {latest_s}, {len(todo)} day(s) scanned")

    if new_rows:
        new = pd.concat(new_rows, ignore_index=True)
        new["date"] = pd.to_datetime(new["date"]).dt.strftime("%Y-%m-%d")
        new = new.sort_values(["date", "score", "vol_ratio"], ascending=[True, False, False])
        new["top"] = (new.groupby("date").cumcount() < C.TOP_N).astype(int)
        log = pd.concat([log, new[cols]], ignore_index=True)
    log = log.sort_values(["date", "score"], ascending=[True, False]).reset_index(drop=True)
    log.to_csv(FLAGS_CSV, index=False)

    graded = track.grade(log, closes)
    stats, summary = track.learn(graded)

    # Today's watchlist
    live = graded[graded["source"] == "live"]
    live = live[live.apply(lambda r: r["date"] == live_ctx[r["market"]][0].strftime("%Y-%m-%d"), axis=1)] if len(live) else live
    live = live.sort_values(["score", "vol_ratio"], ascending=False).head(C.TOP_N)
    picks = []
    for _, r in live.iterrows():
        d, M, hits, _ = live_ctx[r["market"]]
        sigs = r["signals"].split("|")
        picks.append({
            "ticker": r["ticker"], "name": uni.get(r["ticker"], {}).get("name", ""), "market": r["market"],
            "close": round(float(r["entry"]), 2), "chg1": round(float(M["ret1"].at[d, r["ticker"]]), 4),
            "score": float(r["score"]), "signals": sigs, "labels": [C.SIGNALS[s] for s in sigs],
            "reasons": signals.reasons(sigs, r["ticker"], d, M, hits),
            "timing": track.timing(graded, sigs, stats),
        })
    # Long-term candidates
    if lt_new:
        lt_log = pd.concat([lt_log, pd.DataFrame(lt_new)[lt_cols]], ignore_index=True)
    lt_log = lt_log.sort_values(["date", "score"], ascending=[True, False]).reset_index(drop=True)
    lt_log.to_csv(LT_CSV, index=False)
    lt_graded = track.grade_lt(lt_log, closes)
    lt_today = lt_graded[lt_graded.apply(lambda r: r["date"] == live_ctx[r["market"]][0].strftime("%Y-%m-%d"), axis=1)]
    lt_today = lt_today.sort_values("score", ascending=False).head(LT_TOP)
    info = {}
    if not fake:
        from screener.data import analyst_info
        info = analyst_info(list(lt_today["ticker"]) + [p["ticker"] for p in picks])
    for p in picks:
        p["info"] = info.get(p["ticker"], {})
    lt_picks = []
    for _, r in lt_today.iterrows():
        d, _, _, LX = live_ctx[r["market"]]
        t = r["ticker"]
        g = lambda k: float(LX[k].at[d, t])
        px, vol = g("close"), g("vol")
        lt_picks.append({
            "ticker": t, "name": uni.get(t, {}).get("name", ""), "market": r["market"], "close": round(px, 2),
            "score": float(r["score"]), "mom12": round(g("mom12"), 4), "vol": round(vol, 4),
            "dd": round(g("dd"), 4), "above200": round(g("above200"), 4),
            "range_low": round(px * float(np.exp(-vol)), 2), "range_high": round(px * float(np.exp(vol)), 2),
            "info": info.get(t, {}),
        })
    lt_hist = lt_graded[lt_graded["source"] != "live"].copy()
    lt_hist = lt_hist[lt_hist["date"].isin(sorted(lt_hist["date"].unique())[-60::5])]
    longterm = {"picks": lt_picks, "track": track.lt_summary(lt_graded),
                "track_note_start": lt_graded["date"].min() if len(lt_graded) else None}

    latest_date = max(v[0] for v in live_ctx.values()).strftime("%Y-%m-%d")
    latest = {"date": latest_date, "generated_at": datetime.now(timezone.utc).isoformat(timespec="minutes"),
              "picks": picks, "baseline": track.baseline(closes), "universe": len(uni), "buzz_available": buzz is not None, "fake": fake}

    # Paper portfolios: live (since you started) and backtest (the backfill year, equal weights)
    def top_per_day(df):
        df = df.sort_values(["date", "score", "vol_ratio"], ascending=[True, False, False])
        df = df[df.groupby("date").cumcount() < C.PAPER_PICKS].copy()
        df["date"] = pd.to_datetime(df["date"])
        return df
    cal_m = "US" if "US" in closes else next(iter(closes))
    calendar = closes[cal_m].index
    paper = {
        "live": track.simulate(top_per_day(graded[graded["source"] != "backfill"]), closes, calendar),
        "backtest": track.simulate(top_per_day(graded[graded["source"] == "backfill"]), closes, calendar[calendar <= pd.Timestamp(graded.loc[graded["source"] == "backfill", "date"].max())]) if (graded["source"] == "backfill").any() else None,
    }

    # Recent top picks and how they've done
    tops = graded[graded["top"] == 1].copy()
    recent_dates = sorted(tops["date"].unique())[-20:]
    hist = tops[tops["date"].isin(recent_dates)].sort_values(["date", "score"], ascending=[False, False])
    history = [{"date": r["date"], "ticker": r["ticker"], "market": r["market"], "source": r["source"],
                "signals": r["signals"].split("|"), "entry": round(float(r["entry"]), 2),
                **{f"ex_{h}": (None if pd.isna(r[f"ex_{h}"]) else round(float(r[f"ex_{h}"]), 4)) for h in C.HORIZONS},
                **{f"ret_{h}": (None if pd.isna(r[f"ret_{h}"]) else round(float(r[f"ret_{h}"]), 4)) for h in C.HORIZONS}}
               for _, r in hist.iterrows()]

    def dump(name, obj):
        with open(os.path.join(DATA, name), "w") as f:
            json.dump(obj, f, separators=(",", ":"), default=lambda x: x.item() if hasattr(x, "item") else None)
    dump("latest.json", latest)
    dump("stats.json", {"signals": stats, "summary": summary, "config": {
        "hold_days": C.HOLD_DAYS, "paper_picks": C.PAPER_PICKS, "start_cash": C.START_CASH, "shrink_n": C.SHRINK_N}})
    dump("paper.json", paper)
    dump("history.json", history)
    dump("longterm.json", longterm)

    # Long-term $1,000 fake portfolio
    from screener import ltport
    lp = os.path.join(DATA, "lt_portfolio.json")
    lt_state = json.load(open(lp)) if os.path.exists(lp) else None
    ranked = sorted(lt_rank_all, key=lambda r: -r["score"])
    lt_state = ltport.update(lt_state, ranked, closes, latest_date, closes["US"].get(C.BENCH["US"]),
                             start_date=os.environ.get("LT_START", "2026-12-21"))
    dump("lt_portfolio.json", lt_state)
    print(f"done: {len(picks)} picks, {summary['graded']} graded flags")

    repo = os.environ.get("GITHUB_REPOSITORY", "")
    site = f"https://{repo.split('/')[0].lower()}.github.io/{repo.split('/')[1]}/" if "/" in repo else ""
    # Day-trading test: most liquid names to watch intraday, and a 60-day backtest of the rules
    liquid = []
    for market, n in (("US", 30), ("CA", 15)):
        mp = markets[market]
        dv = (mp["close"] * mp["volume"]).rolling(20, min_periods=10).mean().iloc[-1]
        dv = dv.drop(labels=[C.BENCH[market]], errors="ignore").dropna()
        liquid += dv.sort_values(ascending=False).head(n).index.tolist()
    dump("daytrade_universe.json", {"liquid": liquid, "date": latest_date})
    if not fake:
        from screener import daytrade
        try:
            bt = daytrade.backtest(liquid, log, closes["US"].get(C.BENCH["US"]))
            if bt:
                dump("daytrade_backtest.json", bt)
        except Exception as e:
            print(f"day-trade backtest failed: {e}")
        try:
            from screener import myport
            mt = [l.strip().upper() for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "my_tickers.txt")) if l.strip() and not l.startswith("#")]
            flagged = {p["ticker"]: p["labels"] for p in picks}
            for p in lt_picks:
                flagged.setdefault(p["ticker"], []).append("Long-term candidate")
            dump("my.json", myport.build(mt, flagged))
        except Exception as e:
            print(f"my portfolio failed: {e}")
        notify.send(latest, site)


if __name__ == "__main__":
    main(fake="--fake" in sys.argv)
