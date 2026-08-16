"""Regime-gated momentum: does de-risking by regime fix momentum's drawdown?

Honest (survivorship-free) momentum ties the index risk-adjusted (Sharpe ~0.76)
but with a ~49% drawdown. Its only flaw is risk, not return. This applies the
already-validated regime overlay (bull 100% / range 75% / volatile 50% / bear 0%
cash) to the momentum equity curve — ride winners in trending regimes, step to
cash in bear/high-VIX — and asks whether that lifts the Sharpe above the index.

Reuses simulate_regime_overlay (the validated core) by feeding the momentum
equity curve in as `close`, so the exposure logic and no-look-ahead (prior-day
regime) are identical to the index overlay.

Run:
  poetry run python scripts/momentum_regime_gated.py \
    --membership-csv /home/vipulchaudhary/Downloads/nifty200_2014-01-01_to_2026-12-31.csv
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import datetime

import pandas as pd

logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)

from app.research.lab_data import DAILY_INTERVAL, load_regime_calendar  # noqa: E402
from app.research.momentum_portfolio import (  # noqa: E402
    build_membership_mask,
    explode_membership_snapshots,
    simulate_momentum_portfolio,
)
from app.research.regime_overlay import (  # noqa: E402
    RegimeExposure,
    simulate_regime_overlay,
)
from scripts.momentum_validation import (  # noqa: E402
    _benchmark,
    load_price_matrix,
)


def _fmt(label: str, r: object) -> str:
    return (
        f"{label:<28} {r.cagr_pct:>7.1f}% {r.max_drawdown_pct:>8.1f}% "
        f"{r.sharpe:>7.2f} {r.final_equity:>8.2f}x"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--membership-csv", required=True)
    p.add_argument("--start", default="2014-01-01")
    p.add_argument("--end", default="2026-12-31")
    p.add_argument("--lookback", type=int, default=252)
    p.add_argument("--skip", type=int, default=21)
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--cost-bps", type=float, default=26.0)
    p.add_argument("--range-w", type=float, default=0.75)
    p.add_argument("--vol-w", type=float, default=0.50)
    return p.parse_args()


async def main() -> None:
    args = parse_args()
    start = datetime.fromisoformat(args.start)
    end = datetime.fromisoformat(args.end)

    print("Loading prices + regime calendar ...")
    prices, nifty = await load_price_matrix(start, end)
    regime = await load_regime_calendar(start, end, DAILY_INTERVAL)
    if regime is None:
        raise SystemExit("No regime calendar (NIFTY/VIX daily missing).")

    tidy = explode_membership_snapshots(pd.read_csv(args.membership_csv))
    mask = build_membership_mask(
        tidy, pd.DatetimeIndex(prices.index), symbols=list(prices.columns)
    )
    kw = dict(lookback=args.lookback, skip=args.skip, top_n=args.top,
              cost_bps=args.cost_bps)
    mom = simulate_momentum_portfolio(prices, membership=mask, **kw)

    # Feed the momentum equity curve into the validated regime overlay as `close`.
    dates = pd.DatetimeIndex(mom.equity_dates)
    reg = pd.Series(regime).reindex(dates).ffill()
    daily = pd.DataFrame(
        {"timestamp": dates, "close": mom.equity_curve, "regime": reg.to_numpy()}
    )
    exposure = RegimeExposure(
        {"bull": 1.0, "range": args.range_w, "volatile": args.vol_w, "bear": 0.0}
    )
    gated = simulate_regime_overlay(daily, exposure)

    # Reference: the regime core on the index itself (same overlay, NIFTY close).
    nifty_daily = pd.DataFrame(
        {"timestamp": dates,
         "close": nifty.reindex(dates).ffill().to_numpy(),
         "regime": reg.to_numpy()}
    )
    core = simulate_regime_overlay(nifty_daily, exposure)
    bench = _benchmark(nifty, dates)

    print(f"\nRegime split over window: {reg.value_counts().to_dict()}")
    print(f"Momentum: top-{args.top}, lookback {args.lookback}d skip {args.skip}d\n")
    print(f"{'strategy':<28} {'CAGR':>8} {'maxDD':>9} {'Sharpe':>7} "
          f"{'equity':>9}")
    print("-" * 66)
    print(_fmt("NIFTY buy & hold", bench))
    print(_fmt("regime core (index)", core))
    print(_fmt("momentum HONEST (ungated)", mom))
    print(_fmt("momentum + REGIME GATE", gated))
    print(
        f"\nGate lifts momentum Sharpe {mom.sharpe:.2f} -> {gated.sharpe:.2f}, "
        f"drawdown {mom.max_drawdown_pct:.1f}% -> {gated.max_drawdown_pct:.1f}%."
    )
    print(f"Beats buy-hold Sharpe ({bench.sharpe:.2f})? "
          f"{'YES' if gated.sharpe > bench.sharpe else 'no'}")


if __name__ == "__main__":
    asyncio.run(main())
