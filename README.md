# Signal Lab

A personal stock screener. Every weekday after the close it scans the S&P 500 and the S&P/TSX 60, flags stocks that match simple rules, sends you a phone notification, and posts everything to a website. It also grades every flag 1, 5 and 20 trading days later against the market (SPY for US stocks, XIU for Canadian ones). Signals with a good track record get more weight and weak ones get less, so the ranking improves as results come in.

The flags are a list of stocks to research. They are not trade instructions.

## How it works

| Step | What happens |
|---|---|
| Scan | Downloads about 2 years of daily prices from Yahoo Finance and Reddit mention counts from ApeWisdom |
| Flag | Applies 7 signals: unusual volume, 50-day breakout, 52-week high, joined momentum leaders, gap up that held, oversold bounce in an uptrend, Reddit buzz spike. Stocks under $3 or with less than about $5M daily trading are skipped |
| Rank | Score = sum of the learned weights of the signals a stock triggered. The top 10 go on the watchlist |
| Grade | Every flag gets checked against the market 1, 5 and 20 trading days later |
| Learn | Each signal's weight moves from 1.0 toward its average 5-day beat-the-market result, more as graded flags accumulate |
| Timing | For each short-term pick: when similar past flags usually hit their best close within 20 trading days, how often they reached +5%, and how a random stock compares |
| Long-term | A separate top 10 of steady uptrends (above a rising 200-day average, strong 12-month return, calmer than average, within 15% of the high), graded after 1, 3 and 6 months, with a normal 1-year range and analyst targets |
| Paper trade | A fake $10,000 portfolio buys the top 5 picks each day at the close and sells 5 trading days later, with 0.1% cost each way |

On the first run it backfills about a year of history, so the scoreboard and a backtest show up immediately. The "Live" numbers only count from the day you start.

## Setup (about 10 minutes)

1. **Create the repo.** On GitHub, create a new **public** repository called `signal-lab`, then upload everything in this folder, including the `.github` folder.
2. **Turn on the website.** Go to Settings → Pages → Build and deployment → Source: *Deploy from a branch*, Branch: `main`, folder `/docs`, then Save. The site will be at `https://notveryrusty.github.io/signal-lab/`.
3. **Let the bot save results.** Go to Settings → Actions → General → Workflow permissions → *Read and write permissions*, then Save.
4. **Phone notifications (optional).** Skip this if you'll just check the site; without the secret the notification step does nothing. Install the free **ntfy** app (iPhone or Android). Subscribe to a topic name nobody would guess, like `signal-lab-russell-7k3q9`. Then in GitHub go to Settings → Secrets and variables → Actions → New repository secret. Name it `NTFY_TOPIC` and set its value to that topic name. Anyone who knows the topic name can read your notifications, so keep it random.
5. **First run.** Go to the Actions tab → *Daily screen* → *Run workflow*. It takes a few minutes the first time because of the backfill. After that it runs on its own every weekday at 5:20 pm Toronto time (6:20 pm in summer). GitHub sometimes starts scheduled runs late.

## Tweaking

Everything adjustable is in `screener/config.py`: how many picks, holding period, liquidity filter, and how fast weights learn. Signal rules are in `screener/signals.py`.

To test changes locally without internet: `python run.py --fake`. This writes demo data into `docs/data`. Delete those files before pushing.

## Known limits

- Yahoo data (via `yfinance`) is unofficial and occasionally breaks for a day. If a run fails, the next one catches up the missed days.
- Reddit buzz only covers US tickers and can't be backfilled, so that signal starts with no track record.
- Paper results ignore taxes and USD/CAD conversion, and the backtest uses rules that were picked knowing how markets tend to behave. Beating SPY in the backtest is a sanity check, not proof.
- GitHub Pages requires a public repo on the free plan, so the website is public. It's free and personal, but don't turn it into a paid signal service; in Canada that's regulated advice.
