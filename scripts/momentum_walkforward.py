"""Walk-forward validation of regime-gated momentum (the make-or-break test).

Regime-gated momentum looked strong in-sample (Sharpe 1.09, DD 23%), but its gate
weights were borrowed from the index core, never tuned out-of-sample ON momentum.
This is the honest test: on each fold, grid-search the gate weights on a TRAIN
block, then measure them on the NEXT UNSEEN block, rolled forward 4 times — the
same procedure that certified the index core (#58).

Validated if regime-gated momentum beats UNGATED momentum (and ideally buy-hold)
on Sharpe in the out-of-sample test blocks. If the lift only shows in-sample, it
was curve-fit.

Run:
  poetry run python scripts/momentum_walkforward.py \
    --membership-csv /home/vipulchaudhary/Downloads/nifty200_2014-01-01_to_2026-12-31.csv
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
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
from scripts.momentum_validation import load_price_matrix  # noqa: E402

RANGE_GRID = [0.5, 0.75, 1.0]
VOL_GRID = [0.25, 0.5, 0.75]
FULL = RegimeExposure({})  # weight 1.0 everywhere -> ungated returns


def _exposure(range_w: float, vol_w: float) -> RegimeExposure:
    return RegimeExposure({"bull": 1.0, "range": range_w, "volatile": vol_w, "bear": 0.0})


def _fmt(label: str, r: object) -> str:
    return (f"{label:<26} CAGR={r.cagr_pct:>6.1f}%  maxDD={r.max_drawdown_pct:>5.1f}%  "
            f"Sharpe={r.sharpe:>5.2f}")


def _best_by_sharpe(train: pd.DataFrame) -> tuple[float, float]:
    best, best_sharpe = (0.75, 0.5), -1e9
    for rw, vw in itertools.product(RANGE_GRID, VOL_GRID):
        s = simulate_regime_overlay(train, _exposure(rw, vw)).sharpe
        if s > best_sharpe:
            best, best_sharpe = (rw, vw), s
    return best


def _plain(block: pd.DataFrame) -> object:
    """Ungated returns of a block (weight 1.0, no cash, no switching cost)."""
    return simulate_regime_overlay(block, FULL, cash_annual_yield_pct=0.0,
                                   rebalance_cost_bps=0.0)


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--membership-csv", required=True)
    p.add_argument("--start", default="2014-01-01")
    p.add_argument("--end", default="2026-12-31")
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--lookback", type=int, default=252)
    p.add_argument("--skip", type=int, default=21)
    p.add_argument("--cost-bps", type=float, default=26.0)
    args = p.parse_args()
    start = datetime.fromisoformat(args.start)
    end = datetime.fromisoformat(args.end)

    print("Loading prices + regime calendar ...")
    prices, nifty = await load_price_matrix(start, end)
    regime = await load_regime_calendar(start, end, DAILY_INTERVAL)
    if regime is None:
        raise SystemExit("No regime calendar.")

    tidy = explode_membership_snapshots(pd.read_csv(args.membership_csv))
    mask = build_membership_mask(tidy, pd.DatetimeIndex(prices.index),
                                 symbols=list(prices.columns))
    mom = simulate_momentum_portfolio(
        prices, membership=mask, lookback=args.lookback, skip=args.skip,
        top_n=args.top, cost_bps=args.cost_bps,
    )

    dates = pd.DatetimeIndex(mom.equity_dates)
    reg = pd.Series(regime).reindex(dates).ffill().to_numpy()
    mom_daily = pd.DataFrame(
        {"timestamp": dates, "close": mom.equity_curve, "regime": reg})
    nifty_daily = pd.DataFrame(
        {"timestamp": dates, "close": nifty.reindex(dates).ffill().to_numpy(),
         "regime": reg})

    n = len(mom_daily)
    n_folds = 4
    fold = n // (n_folds + 1)
    print(f"\n=== WALK-FORWARD: gate tuned on TRAIN, measured on next UNSEEN block "
          f"({n} days, {n_folds} folds) ===")
    wins = 0
    for k in range(1, n_folds + 1):
        train = mom_daily.iloc[: fold * k].reset_index(drop=True)
        test = mom_daily.iloc[fold * k : fold * (k + 1)].reset_index(drop=True)
        test_nifty = nifty_daily.iloc[fold * k : fold * (k + 1)].reset_index(drop=True)
        if len(test) < 30:
            continue
        rw, vw = _best_by_sharpe(train)
        gated = simulate_regime_overlay(test, _exposure(rw, vw))
        ungated = _plain(test)
        bh = _plain(test_nifty)
        span = (f"{pd.Timestamp(test.timestamp.iloc[0]).date()}"
                f"..{pd.Timestamp(test.timestamp.iloc[-1]).date()}")
        beat = gated.sharpe > ungated.sharpe
        wins += beat
        print(f"\n  fold {k}: trained gate range={rw} vol={vw}  | test {span}"
              f"  [{'GATE WINS' if beat else 'gate loses'}]")
        print(_fmt("    buy-and-hold", bh))
        print(_fmt("    momentum ungated", ungated))
        print(_fmt("    momentum + gate", gated))

    print(f"\nOut-of-sample: gate beat ungated momentum on Sharpe in "
          f"{wins}/{n_folds} folds.")


if __name__ == "__main__":
    asyncio.run(main())
