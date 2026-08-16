# Weekly News + Formula Swing — Repeatable Checklist

The weekly ritual for the news-driven swing system. **Paper only** until a couple
of months of live results earn real money. Do this once a week (a weekend is
ideal — the market is closed and you're picking for the week ahead).

Everything below is **free** — no Dhan Data API. Prices come from the NSE
bhavcopy archive; news comes from Claude's web search in-session.

`CSV` below = `/home/vipulchaudhary/Downloads/nifty200_2014-01-01_to_2026-12-31.csv`
(the point-in-time membership file). Prefix long-running commands with `DEBUG=false`
to silence SQL logs.

---

## Each week, in order

### 1. Refresh prices (free, ~1 min)
```
poetry run python scripts/weekly_refresh.py
```
Pulls every trading day since the last refresh, up to today. Skips holidays
automatically. Makes the screen current.

### 2. Run the formula screen (stage 1)
```
poetry run python scripts/weekly_screen.py --membership-csv CSV
```
Prints the market **regime** (bull / range / volatile / bear) and the top-20
uptrend momentum leaders in the NIFTY 200. Regime sets aggression:
- **bull / range** → normal (3–4 picks)
- **volatile** → smaller / fewer
- **bear** → mostly cash; skip or take 1 at most

### 3. News overlay (stage 2 — Claude, in-session)
Paste the screen output to Claude and ask for the weekly picks. Claude reads
current news on the strongest names and returns **2–4 trades where price
strength and a fresh catalyst agree**, each with entry / stop / target / reason.
Rules Claude applies:
- Skip names that are overbought (RSI > 75) with no fresh catalyst.
- Prefer a genuine catalyst (earnings beat, big order, upgrade, guidance).
- Avoid piling all picks into one sector.

### 4. Log the picks as virtual trades
Size each at **~₹8,000**, **≤₹25,000 total**, 3–4 names (shares = 8000 ÷ price):
```
poetry run python scripts/paper_book.py open \
    --pick SYMBOL:QTY:ENTRY --pick SYMBOL:QTY:ENTRY ...
```

### 5. Review last week's open positions
```
poetry run python scripts/paper_book.py status
```
Then act on each open trade:
- **Hit target, or catalyst played out** → close it:
  `poetry run python scripts/paper_book.py close --symbol SYMBOL --exit PRICE`
- **Hit stop (~8% below entry)** → close it (same command, at the stop price).
- **Still working (trend intact)** → leave it open, re-check next week.

### 6. Record a one-line note
Jot what you traded and why (a note in `app/research/FINDINGS.md` or a running
journal). After ~8 weeks, tally the closed trades: is the total P&L positive and
is the win pattern real?

---

## Decision gate (after ~1–2 months of paper)
- **Paper is clearly positive** and behaves like the backtest → graduate to
  **small real money (≤₹25k)** via Dhan's *free* trading API, same picks.
- **Paper is flat / negative** → the edge isn't there live. Stop, and pivot
  (tune the screen, try event/earnings-drift, or accept funds are better).

Real money is deliberately **not** wired yet (`#37`/`#38` deferred). The whole
point of this loop is to find out — for free, risking nothing — whether the
system makes money on genuinely live, unseen weeks before any rupee is at stake.

---

## What each script does
| Script | Role |
|---|---|
| `scripts/weekly_refresh.py` | Free NSE bhavcopy price refresh up to today |
| `scripts/weekly_screen.py` | Stage 1 — uptrend momentum leaders + regime |
| *(Claude, in-session)* | Stage 2 — news/catalyst overlay → 2–4 picks |
| `scripts/paper_book.py open/status/close` | Virtual trade book (run `weekly_news_swing`) |
