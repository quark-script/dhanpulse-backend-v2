"""Pure metric functions for trading performance evaluation.

All functions take a pandas Series of per-trade net returns (in %).
"""

import numpy as np
import pandas as pd


def expectancy(returns: pd.Series) -> float:
    """Average net return per trade. Target: > 0."""
    if returns.empty:
        return 0.0
    return float(returns.mean())


def profit_factor(returns: pd.Series) -> float:
    """Sum of wins / abs(sum of losses). Target: > 1.3."""
    wins = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())
    if losses == 0:
        return float("inf") if wins > 0 else 0.0
    return float(wins / losses)


def win_rate(returns: pd.Series) -> float:
    """Fraction of profitable trades. Target: > 0.45."""
    if returns.empty:
        return 0.0
    return float((returns > 0).sum() / len(returns))


def avg_win_loss_ratio(returns: pd.Series) -> float:
    """Mean win / abs(mean loss). Target: > 1.2."""
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    if wins.empty or losses.empty:
        return float("inf") if not wins.empty else 0.0
    avg_win = wins.mean()
    avg_loss = abs(losses.mean())
    if avg_loss == 0:
        return float("inf")
    return float(avg_win / avg_loss)


def max_drawdown(returns: pd.Series) -> float:
    """Largest peak-to-trough decline as % from equity curve. Target: < 10%."""
    if returns.empty:
        return 0.0
    equity = (1 + returns / 100).cumprod()
    running_max = equity.cummax()
    drawdowns = (equity - running_max) / running_max * 100
    return float(abs(drawdowns.min()))


def sharpe_ratio(
    returns: pd.Series, periods_per_year: int = 252 * 75
) -> float:
    """Annualized Sharpe ratio. Target: > 1.0.

    periods_per_year: 252 trading days * 75 five-minute candles per day.
    """
    if returns.empty or returns.std() < 1e-10:
        return 0.0
    return float(
        returns.mean() / returns.std() * np.sqrt(periods_per_year)
    )


def sortino_ratio(
    returns: pd.Series, periods_per_year: int = 252 * 75
) -> float:
    """Sortino ratio — Sharpe using only downside deviation."""
    if returns.empty:
        return 0.0
    downside = returns[returns < 0]
    if downside.empty or downside.std() == 0:
        return float("inf") if returns.mean() > 0 else 0.0
    return float(
        returns.mean() / downside.std() * np.sqrt(periods_per_year)
    )


def max_consecutive_losses(returns: pd.Series) -> int:
    """Longest streak of negative returns. Target: < 8."""
    if returns.empty:
        return 0
    is_loss = (returns < 0).astype(int)
    # Group consecutive losses
    groups = is_loss.ne(is_loss.shift()).cumsum()
    loss_streaks = is_loss.groupby(groups).sum()
    return int(loss_streaks.max()) if not loss_streaks.empty else 0


def calmar_ratio(
    returns: pd.Series, periods_per_year: int = 252 * 75
) -> float:
    """Annualized return / max drawdown."""
    if returns.empty:
        return 0.0
    mdd = max_drawdown(returns)
    if mdd == 0:
        return float("inf") if returns.mean() > 0 else 0.0
    annualized_return = returns.mean() * periods_per_year
    return float(annualized_return / mdd)
