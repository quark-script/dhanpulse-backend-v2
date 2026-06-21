"""Risk engine — pre-trade checks, circuit breakers, and kill switches.

A single stateful component that the execution engine consults before every
entry and updates after every fill/exit. It enforces three layers of defence:

  1. Pre-trade checks (per-signal): position count, sector cap, daily loss,
     single-trade risk sizing, intraday time windows.
  2. Circuit breakers (auto, latch until reset): consecutive losses, equity
     drawdown from peak, daily loss limit breach.
  3. Kill switches (market-state, clear when condition lifts): high India VIX,
     market-data outage, SEBI market-wide circuit; plus a manual override.

State is mutable and driven by the caller: register_open/register_close as
positions turn over, update_equity for the drawdown breaker, and
update_market_state for the kill switches. start_new_day() clears the daily
ledger and any latched circuit breaker at the next session open.
"""

from datetime import datetime, time

import structlog

from app.domain.prediction import Signal
from app.domain.risk import CircuitBreaker, RiskCheck, RiskLimits

logger = structlog.get_logger(__name__)

# Intraday time restrictions (IST). No new entries inside the opening noise
# window, and none at/after the afternoon cutoff so positions have room to be
# squared off before the 3:15 PM forced exit.
OPENING_NO_TRADE_END = time(9, 20)
LATEST_NEW_TRADE = time(15, 0)


class RiskManager:
    """Stateful pre-trade risk gate with circuit breakers and kill switches.

    Implements the IRiskManager protocol (check / is_trading_allowed) and adds
    the state-mutation methods the live engine drives it with.
    """

    def __init__(self, limits: RiskLimits, capital: float = 1_000_000.0) -> None:
        self._limits = limits
        self._capital = capital

        # Position accounting
        self._open_positions = 0
        self._sector_positions: dict[str, int] = {}

        # Daily ledger (reset by start_new_day)
        self._daily_pnl = 0.0
        self._consecutive_losses = 0

        # Equity tracking for the drawdown breaker
        self._peak_equity = capital

        # Latched circuit breaker
        self._breaker = CircuitBreaker()

        # Market-state kill switches
        self._high_vix = False
        self._data_stale = False
        self._sebi_circuit = False

        # Manual override
        self._manual_halt: str | None = None

        self._log = logger.bind(component="risk_manager")

    # ── Read API (IRiskManager protocol) ─────────────────────────────────

    def check(
        self,
        signal: Signal,
        *,
        sector: str | None = None,
        now: datetime | time | None = None,
    ) -> RiskCheck:
        """Run pre-trade risk checks on a signal.

        Returns the first failing check, or a pass carrying the max position
        size implied by the single-trade risk budget (when a stop is known).
        """
        # Layer 1: global halts (breakers + kill switches)
        if not self.is_trading_allowed():
            return RiskCheck(passed=False, reason=self._halt_reason())

        # Layer 2: time-of-day restrictions
        now_t = self._resolve_time(signal, now)
        if now_t is not None:
            if now_t < OPENING_NO_TRADE_END:
                return RiskCheck(
                    passed=False,
                    reason=f"no new trades during opening window (before {OPENING_NO_TRADE_END:%H:%M})",
                )
            if now_t >= LATEST_NEW_TRADE:
                return RiskCheck(
                    passed=False,
                    reason=f"past new-entry cutoff ({LATEST_NEW_TRADE:%H:%M})",
                )

        # Layer 3: portfolio-level pre-trade checks
        if self._open_positions >= self._limits.max_positions:
            return RiskCheck(
                passed=False,
                reason=f"max open positions reached ({self._limits.max_positions})",
            )

        if sector is not None:
            cap = self._max_sector_positions()
            if self._sector_positions.get(sector, 0) >= cap:
                return RiskCheck(
                    passed=False,
                    reason=f"sector exposure cap reached for {sector} ({cap} positions)",
                )

        if self._daily_loss_breached():
            return RiskCheck(
                passed=False,
                reason=f"daily loss limit hit ({self._limits.max_daily_loss_pct}%)",
            )

        return RiskCheck(passed=True, max_position_size=self._max_position_size(signal))

    def is_trading_allowed(self) -> bool:
        """True when no circuit breaker is tripped and no kill switch is active."""
        return (
            not self._breaker.triggered
            and not self._high_vix
            and not self._data_stale
            and not self._sebi_circuit
            and self._manual_halt is None
        )

    # ── State mutation: position accounting ──────────────────────────────

    def register_open(self, sector: str = "UNKNOWN") -> None:
        """Record a newly opened position."""
        self._open_positions += 1
        self._sector_positions[sector] = self._sector_positions.get(sector, 0) + 1

    def register_close(self, pnl: float, sector: str = "UNKNOWN") -> None:
        """Record a closed position and update breakers from its outcome."""
        if self._open_positions > 0:
            self._open_positions -= 1
        if self._sector_positions.get(sector, 0) > 0:
            self._sector_positions[sector] -= 1

        self._daily_pnl += pnl

        if pnl < 0:
            self._consecutive_losses += 1
        else:
            self._consecutive_losses = 0

        if self._consecutive_losses >= self._limits.max_consecutive_losses:
            self._trip(
                f"{self._consecutive_losses} consecutive losses",
            )
        elif self._daily_loss_breached():
            self._trip(f"daily loss limit breached ({self._limits.max_daily_loss_pct}%)")

    def update_equity(self, equity: float) -> None:
        """Update the equity curve and trip the drawdown breaker if breached."""
        self._peak_equity = max(self._peak_equity, equity)
        if self._peak_equity <= 0:
            return
        drawdown_pct = (self._peak_equity - equity) / self._peak_equity * 100
        if drawdown_pct >= self._limits.max_drawdown_pct:
            self._trip(f"drawdown {drawdown_pct:.1f}% exceeds {self._limits.max_drawdown_pct}%")

    # ── State mutation: kill switches ────────────────────────────────────

    def update_market_state(
        self,
        *,
        vix: float | None = None,
        data_stale: bool | None = None,
        sebi_circuit: bool | None = None,
    ) -> None:
        """Update market-state kill switches. Only provided fields change."""
        if vix is not None:
            self._high_vix = vix >= self._limits.high_vix_threshold
        if data_stale is not None:
            self._data_stale = data_stale
        if sebi_circuit is not None:
            self._sebi_circuit = sebi_circuit

    def engage_kill_switch(self, reason: str) -> None:
        """Manually halt all trading until reset_kill_switch() is called."""
        self._manual_halt = reason
        self._log.warning("kill_switch_engaged", reason=reason)

    def reset_kill_switch(self) -> None:
        """Clear the manual halt."""
        self._manual_halt = None

    def start_new_day(self) -> None:
        """Reset the daily ledger and clear any latched circuit breaker."""
        self._daily_pnl = 0.0
        self._consecutive_losses = 0
        self._peak_equity = self._capital
        self._breaker = CircuitBreaker()
        self._log.info("risk_day_reset")

    # ── Introspection (risk dashboard logging) ───────────────────────────

    @property
    def open_positions(self) -> int:
        return self._open_positions

    @property
    def daily_pnl(self) -> float:
        return self._daily_pnl

    @property
    def consecutive_losses(self) -> int:
        return self._consecutive_losses

    @property
    def circuit_breaker(self) -> CircuitBreaker:
        return self._breaker

    def snapshot(self) -> dict[str, object]:
        """Current risk state for dashboard logging."""
        return {
            "trading_allowed": self.is_trading_allowed(),
            "open_positions": self._open_positions,
            "sector_positions": dict(self._sector_positions),
            "daily_pnl": round(self._daily_pnl, 2),
            "consecutive_losses": self._consecutive_losses,
            "peak_equity": round(self._peak_equity, 2),
            "breaker_triggered": self._breaker.triggered,
            "breaker_reason": self._breaker.reason,
            "high_vix": self._high_vix,
            "data_stale": self._data_stale,
            "sebi_circuit": self._sebi_circuit,
            "manual_halt": self._manual_halt,
        }

    # ── Internals ────────────────────────────────────────────────────────

    def _trip(self, reason: str) -> None:
        if not self._breaker.triggered:
            self._breaker = CircuitBreaker(triggered=True, reason=reason)
            self._log.warning("circuit_breaker_tripped", reason=reason)

    def _daily_loss_breached(self) -> bool:
        limit = self._limits.max_daily_loss_pct / 100 * self._capital
        return self._daily_pnl <= -limit

    def _max_sector_positions(self) -> int:
        """Sector cap expressed as a share of total position slots."""
        return max(
            1,
            int(self._limits.max_positions * self._limits.max_sector_exposure_pct / 100),
        )

    def _max_position_size(self, signal: Signal) -> int | None:
        """Largest position whose stop-loss risk stays within the per-trade budget."""
        if signal.stop_loss is None:
            return None
        risk_per_share = abs(signal.entry_price - signal.stop_loss)
        if risk_per_share <= 0:
            return None
        budget = self._limits.max_single_trade_risk_pct / 100 * self._capital
        return int(budget / risk_per_share)

    def _halt_reason(self) -> str:
        if self._breaker.triggered:
            return f"circuit breaker: {self._breaker.reason}"
        if self._high_vix:
            return "kill switch: high VIX"
        if self._data_stale:
            return "kill switch: market-data outage"
        if self._sebi_circuit:
            return "kill switch: SEBI market circuit"
        if self._manual_halt is not None:
            return f"kill switch: {self._manual_halt}"
        return "trading halted"

    @staticmethod
    def _resolve_time(signal: Signal, now: datetime | time | None) -> time | None:
        if isinstance(now, datetime):
            return now.time()
        if isinstance(now, time):
            return now
        if signal.timestamp is not None:
            return signal.timestamp.time()
        return None
