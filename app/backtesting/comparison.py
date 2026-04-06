"""Strategy comparison framework.

Runs multiple strategies through the backtesting engine and produces
a comparison table with key metrics for each strategy.
"""

from dataclasses import dataclass, field

import pandas as pd
import structlog

from app.backtesting.engine import BacktestEngine, BacktestMetrics
from app.indicators.registry import IndicatorRegistry, get_default_registry
from app.strategies.base import BaseStrategy
from app.strategies.catalog import StrategyCatalog

logger = structlog.get_logger(__name__)


@dataclass
class ComparisonRow:
    """One row in the comparison table."""

    strategy_id: str
    display_name: str
    total_trades: int
    win_rate: float
    avg_net_return_pct: float
    total_net_pnl: float
    total_costs: float
    profit_factor: float
    max_drawdown_pct: float
    max_consecutive_losses: int
    sharpe_approx: float
    expectancy: float
    positive_expectancy: bool


@dataclass
class ComparisonResult:
    """Full comparison output."""

    rows: list[ComparisonRow] = field(default_factory=list)
    metrics_by_strategy: dict[str, BacktestMetrics] = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert to pandas DataFrame for display."""
        if not self.rows:
            return pd.DataFrame()
        return pd.DataFrame([
            {
                "Strategy": r.display_name,
                "Trades": r.total_trades,
                "Win Rate %": round(r.win_rate, 1),
                "Avg Net Ret %": round(r.avg_net_return_pct, 4),
                "Total Net PnL": round(r.total_net_pnl, 2),
                "Total Costs": round(r.total_costs, 2),
                "Profit Factor": round(r.profit_factor, 2),
                "Max DD %": round(r.max_drawdown_pct, 2),
                "Max Consec Loss": r.max_consecutive_losses,
                "Sharpe": r.sharpe_approx,
                "Expectancy %": round(r.expectancy, 4),
                "+EV": "Yes" if r.positive_expectancy else "No",
            }
            for r in self.rows
        ])

    def summary(self) -> str:
        """Human-readable summary."""
        df = self.to_dataframe()
        if df.empty:
            return "No comparison data."
        return df.to_string(index=False)

    @property
    def strategies_with_positive_expectancy(self) -> list[str]:
        return [r.strategy_id for r in self.rows if r.positive_expectancy]


class StrategyComparator:
    """Run all strategies in a catalog through backtesting and compare.

    Usage:
        catalog = StrategyCatalog()
        catalog.register(ORBStrategy(registry))
        catalog.register(TrendFollowingStrategy(registry))

        comparator = StrategyComparator(catalog)
        result = comparator.compare(candles, symbol="RELIANCE", quantity=100)
        print(result.summary())
    """

    def __init__(
        self,
        catalog: StrategyCatalog,
        quantity: int = 1,
        max_open_trades: int = 1,
    ) -> None:
        self._catalog = catalog
        self._quantity = quantity
        self._max_open_trades = max_open_trades

    def compare(
        self,
        candles: pd.DataFrame,
        symbol: str = "BACKTEST",
        stock_id: str = "",
    ) -> ComparisonResult:
        """Run all strategies on the same candle data and compare metrics."""
        result = ComparisonResult()

        for strategy_id in self._catalog.list_ids():
            strategy = self._catalog.get(strategy_id)
            engine = BacktestEngine(
                strategy,
                quantity=self._quantity,
                max_open_trades=self._max_open_trades,
            )

            try:
                metrics = engine.run(candles, symbol=symbol, stock_id=stock_id)
            except (ValueError, KeyError, RuntimeError, TypeError):
                logger.exception(
                    "backtest_failed", strategy_id=strategy_id, symbol=symbol,
                )
                continue

            result.metrics_by_strategy[strategy_id] = metrics
            result.rows.append(
                ComparisonRow(
                    strategy_id=strategy_id,
                    display_name=strategy.config.display_name,
                    total_trades=metrics.total_trades,
                    win_rate=metrics.win_rate,
                    avg_net_return_pct=metrics.avg_net_return_pct,
                    total_net_pnl=metrics.total_net_pnl,
                    total_costs=metrics.total_costs,
                    profit_factor=metrics.profit_factor,
                    max_drawdown_pct=metrics.max_drawdown_pct,
                    max_consecutive_losses=metrics.max_consecutive_losses,
                    sharpe_approx=metrics.sharpe_approx,
                    expectancy=metrics.expectancy,
                    positive_expectancy=metrics.expectancy > 0,
                )
            )

        # Sort by expectancy descending
        result.rows.sort(key=lambda r: r.expectancy, reverse=True)

        logger.info(
            "comparison_complete",
            strategies=len(result.rows),
            positive_ev=len(result.strategies_with_positive_expectancy),
        )

        return result


def build_default_catalog(
    registry: IndicatorRegistry | None = None,
) -> StrategyCatalog:
    """Build catalog with all implemented strategies using default params."""
    from app.strategies.indicator_blend import IndicatorBlendStrategy
    from app.strategies.mean_reversion import MeanReversionStrategy
    from app.strategies.orb import ORBStrategy
    from app.strategies.trend_following import TrendFollowingStrategy

    reg = registry or get_default_registry()
    catalog = StrategyCatalog()
    catalog.register(ORBStrategy(indicator_registry=reg))
    catalog.register(TrendFollowingStrategy(indicator_registry=reg))
    catalog.register(MeanReversionStrategy(indicator_registry=reg))
    catalog.register(IndicatorBlendStrategy(indicator_registry=reg))
    return catalog
