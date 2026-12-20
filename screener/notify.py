"""Phone notification through ntfy.sh (free app for iPhone/Android, no account needed)."""
import os

import requests


def send(latest, site_url):
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    if not topic:
        print("notify: NTFY_TOPIC not set, skipping")
        return
    picks = latest["picks"]
    if picks:
        lines = [f"{i}. {p['ticker']} - {', '.join(p['labels'])}" for i, p in enumerate(picks, 1)]
        body = "Flagged to research:\n" + "\n".join(lines)
    else:
        body = "Nothing met the rules today."
    title = f"Signal Lab {latest['date']}: {len(picks)} stocks flagged"
    try:
        r = requests.post(f"https://ntfy.sh/{topic}", data=body.encode("utf-8"), timeout=20,
                          headers={"Title": title, "Tags": "chart_with_upwards_trend", "Click": site_url})
        print(f"notify: {r.status_code}")
    except Exception as e:
        print(f"notify failed: {e}")
