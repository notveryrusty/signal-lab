"""Runs every 15 minutes during market hours: replays today's 5-minute bars through the day-trading rules."""
import json
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from screener import daytrade as D

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "data")
STATE = os.path.join(DATA, "daytrade.json")
START_DATE = "2026-12-21"
START_CASH = 1000.0


def load(name, default):
    p = os.path.join(DATA, name)
    return json.load(open(p)) if os.path.exists(p) else default


def main():
    now = datetime.now(ZoneInfo(D.TZ)).replace(tzinfo=None)
    today = now.strftime("%Y-%m-%d")
    state = load("daytrade.json", {"start_date": START_DATE, "start_cash": START_CASH, "days": []})
    state["modes"] = D.MODES
    state["updated"] = now.strftime("%Y-%m-%d %H:%M")
    if today < state["start_date"] or now.weekday() >= 5 or now.hour < 9 or (now.hour == 9 and now.minute < 40):
        print("market not open for the test yet")
        json.dump(state, open(STATE, "w"), separators=(",", ":"), default=lambda x: x.item())
        return

    uni = load("daytrade_universe.json", {"liquid": []})
    latest = load("latest.json", {"picks": []})
    days = state["days"]
    open_days = [d for d in days if d["status"] != "closed"]
    need = {d["date"] for d in open_days} | {today}
    tickers = set(uni["liquid"]) | {p["ticker"] for p in latest["picks"]}
    for d in open_days:
        tickers |= set(d["candidates"])
    bars = D.fetch_bars(sorted(tickers), "5d")

    for day in sorted(need):
        rec = next((d for d in days if d["date"] == day), None)
        if rec is None:
            if day != today:
                continue
            rec = {"date": day, "status": "live",
                   "candidates": D.candidates(uni["liquid"], [p["ticker"] for p in latest["picks"]][:10])}
            days.append(rec)
        db = D.day_slice({t: bars[t] for t in rec["candidates"] if t in bars}, day)
        if not db:
            if day != today:
                rec["status"] = "closed"
            else:
                days.remove(rec)        # holiday or no data yet
            continue
        idx = days.index(rec)
        prev = days[idx - 1] if idx else None
        closed = day < today or now >= D.session_end(day) + timedelta(minutes=5)
        cap = None if closed else now
        for m in D.MODES:
            start = prev[m]["end"] if prev else state["start_cash"]
            rec[m] = D.sim_day(db, start, day, m, now=cap)
        rec["status"] = "closed" if closed else "live"
        print(f"{day}: " + ", ".join(f"{m} {rec[m]['end']:.2f}" for m in D.MODES) + f" ({rec['status']})")

    days.sort(key=lambda d: d["date"])
    json.dump(state, open(STATE, "w"), separators=(",", ":"), default=lambda x: x.item())


if __name__ == "__main__":
    main()
