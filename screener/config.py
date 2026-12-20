"""All the knobs in one place. Change these, commit, and the next run uses them."""

TOP_N = 10              # stocks on the daily watchlist
PAPER_PICKS = 5         # how many of the top picks the fake-money portfolio buys each day
HOLD_DAYS = 5           # paper positions are sold after this many trading days
SLOT_FRACTION = 1 / 25  # each paper buy uses this share of portfolio value (5 picks x 5 days = 25 slots)
START_CASH = 10_000     # fake money
COST = 0.001            # 0.1% per side for slippage/spread (a cost estimate; Wealthsimple FX fees not included)

BACKFILL_DAYS = 250     # first run grades about a year of past flags so learning doesn't start from zero
HORIZONS = [1, 5, 20]   # trading days after a flag that we check the result

# Learning: a signal's weight moves from 1.0 toward its track record as graded flags pile up.
SHRINK_N = 50           # with 50 graded flags, a signal is halfway between "no opinion" and its record
WEIGHT_SCALE = 0.01     # +1% average 5-day beat-the-market return adds +1.0 weight (when fully trusted)
WEIGHT_MIN, WEIGHT_MAX = 0.1, 3.0

# Liquidity filter: skip tiny, thinly traded stocks (pump-and-dump territory)
MIN_PRICE = 3.0
MIN_DOLLAR_VOLUME = 5_000_000

BENCH = {"US": "SPY", "CA": "XIU.TO"}  # what "beating the market" means for each market

SIGNALS = {
    "vol_spike": "Unusual volume",
    "breakout_50d": "50-day breakout",
    "high_52w": "New 52-week high",
    "momentum_entry": "Joined momentum leaders",
    "gap_up": "Gap up that held",
    "rsi_bounce": "Oversold bounce in uptrend",
    "reddit_buzz": "Reddit buzz spike",
}
