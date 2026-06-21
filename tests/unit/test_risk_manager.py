"""Tests for the RiskManager: pre-trade checks, circuit breakers, kill switches."""

from datetime import datetime, time

from app.domain.enums import DirectionType, StrategyId
from app.domain.prediction import Signal
from app.domain.risk import RiskLimits
from app.services.risk import (
    LATEST_NEW_TRADE,
    OPENING_NO_TRADE_END,
    RiskManager,
)


def _signal(
    entry: float = 100.0,
    stop: float | None = 99.0,
    ts: datetime | None = None,
) -> Signal:
    return Signal(
        stock_id="",
        symbol="RELIANCE",
        direction=DirectionType.LONG,
        strategy_id=StrategyId.ORB,
        entry_price=entry,
        stop_loss=stop,
        target_price=entry * 1.02,
        conviction=5.0,
        timestamp=ts,
    )


# A timestamp comfortably inside the tradable window (mid-session).
MIDDAY = datetime(2026, 4, 1, 12, 0)


# ── Pre-trade checks ────────────────────────────────────────────────────


class TestPreTradeChecks:
    def test_clean_signal_passes(self):
        rm = RiskManager(RiskLimits())
        result = rm.check(_signal(ts=MIDDAY))
        assert result.passed is True
        assert result.reason is None

    def test_max_positions_blocks_new_entry(self):
        rm = RiskManager(RiskLimits(max_positions=2))
        rm.register_open(sector="IT")
        rm.register_open(sector="BANK")
        result = rm.check(_signal(ts=MIDDAY))
        assert result.passed is False
        assert "position" in result.reason.lower()

    def test_sector_cap_blocks_overexposed_sector(self):
        # max_positions=10, 40% sector cap -> at most 4 positions per sector
        rm = RiskManager(RiskLimits(max_positions=10, max_sector_exposure_pct=40.0))
        for _ in range(4):
            rm.register_open(sector="IT")
        result = rm.check(_signal(ts=MIDDAY), sector="IT")
        assert result.passed is False
        assert "sector" in result.reason.lower()

    def test_sector_cap_allows_other_sectors(self):
        rm = RiskManager(RiskLimits(max_positions=10, max_sector_exposure_pct=40.0))
        for _ in range(4):
            rm.register_open(sector="IT")
        result = rm.check(_signal(ts=MIDDAY), sector="BANK")
        assert result.passed is True

    def test_daily_loss_limit_blocks_trading(self):
        rm = RiskManager(RiskLimits(max_daily_loss_pct=2.0), capital=100_000.0)
        rm.register_close(pnl=-2_500.0, sector="IT")  # -2.5% > 2% cap
        result = rm.check(_signal(ts=MIDDAY))
        assert result.passed is False
        assert "loss" in result.reason.lower()

    def test_single_trade_risk_caps_position_size(self):
        # risk budget = 1% of 100k = 1000; risk/share = |100 - 99| = 1 -> max 1000 shares
        rm = RiskManager(
            RiskLimits(max_single_trade_risk_pct=1.0), capital=100_000.0
        )
        result = rm.check(_signal(entry=100.0, stop=99.0, ts=MIDDAY))
        assert result.passed is True
        assert result.max_position_size == 1000

    def test_no_stop_means_no_position_size_hint(self):
        rm = RiskManager(RiskLimits(), capital=100_000.0)
        result = rm.check(_signal(stop=None, ts=MIDDAY))
        assert result.passed is True
        assert result.max_position_size is None


# ── Time restrictions ───────────────────────────────────────────────────


class TestTimeRestrictions:
    def test_blocks_during_opening_noise_window(self):
        rm = RiskManager(RiskLimits())
        ts = datetime.combine(MIDDAY.date(), time(9, 17))
        result = rm.check(_signal(ts=ts))
        assert result.passed is False
        assert "opening" in result.reason.lower()

    def test_allows_right_after_opening_window(self):
        rm = RiskManager(RiskLimits())
        ts = datetime.combine(MIDDAY.date(), OPENING_NO_TRADE_END)
        result = rm.check(_signal(ts=ts))
        assert result.passed is True

    def test_blocks_new_entries_after_cutoff(self):
        rm = RiskManager(RiskLimits())
        ts = datetime.combine(MIDDAY.date(), time(15, 5))
        result = rm.check(_signal(ts=ts))
        assert result.passed is False
        assert "cutoff" in result.reason.lower() or "late" in result.reason.lower()

    def test_blocks_exactly_at_cutoff(self):
        rm = RiskManager(RiskLimits())
        ts = datetime.combine(MIDDAY.date(), LATEST_NEW_TRADE)
        result = rm.check(_signal(ts=ts))
        assert result.passed is False

    def test_now_kwarg_overrides_signal_timestamp(self):
        rm = RiskManager(RiskLimits())
        opening = datetime.combine(MIDDAY.date(), time(9, 17))
        # signal stamped midday, but explicit now in opening window -> blocked
        result = rm.check(_signal(ts=MIDDAY), now=opening)
        assert result.passed is False


# ── Circuit breakers ────────────────────────────────────────────────────


class TestCircuitBreakers:
    def test_consecutive_losses_trip_breaker(self):
        rm = RiskManager(RiskLimits(max_consecutive_losses=3))
        assert rm.is_trading_allowed() is True
        for _ in range(3):
            rm.register_close(pnl=-100.0, sector="IT")
        assert rm.is_trading_allowed() is False
        assert rm.circuit_breaker.triggered is True
        assert "consecutive" in rm.circuit_breaker.reason.lower()

    def test_a_win_resets_consecutive_loss_streak(self):
        rm = RiskManager(RiskLimits(max_consecutive_losses=3))
        rm.register_close(pnl=-100.0, sector="IT")
        rm.register_close(pnl=-100.0, sector="IT")
        rm.register_close(pnl=+50.0, sector="IT")  # win resets streak
        rm.register_close(pnl=-100.0, sector="IT")
        rm.register_close(pnl=-100.0, sector="IT")
        assert rm.is_trading_allowed() is True

    def test_drawdown_trips_breaker(self):
        rm = RiskManager(
            RiskLimits(max_drawdown_pct=5.0), capital=100_000.0
        )
        rm.update_equity(100_000.0)
        rm.update_equity(110_000.0)  # new peak
        rm.update_equity(103_000.0)  # -6.4% from peak -> trip
        assert rm.is_trading_allowed() is False
        assert "drawdown" in rm.circuit_breaker.reason.lower()

    def test_check_fails_when_breaker_tripped(self):
        rm = RiskManager(RiskLimits(max_consecutive_losses=1))
        rm.register_close(pnl=-100.0, sector="IT")
        result = rm.check(_signal(ts=MIDDAY))
        assert result.passed is False

    def test_start_new_day_resets_breaker_and_daily_state(self):
        rm = RiskManager(RiskLimits(max_consecutive_losses=1), capital=100_000.0)
        rm.register_close(pnl=-3_000.0, sector="IT")
        assert rm.is_trading_allowed() is False
        rm.start_new_day()
        assert rm.is_trading_allowed() is True
        assert rm.daily_pnl == 0.0
        assert rm.consecutive_losses == 0


# ── Kill switches ───────────────────────────────────────────────────────


class TestKillSwitches:
    def test_high_vix_halts_trading(self):
        rm = RiskManager(RiskLimits(high_vix_threshold=30.0))
        rm.update_market_state(vix=35.0)
        assert rm.is_trading_allowed() is False
        result = rm.check(_signal(ts=MIDDAY))
        assert result.passed is False
        assert "vix" in result.reason.lower()

    def test_normal_vix_allows_trading(self):
        rm = RiskManager(RiskLimits(high_vix_threshold=30.0))
        rm.update_market_state(vix=18.0)
        assert rm.is_trading_allowed() is True

    def test_data_outage_halts_trading(self):
        rm = RiskManager(RiskLimits())
        rm.update_market_state(data_stale=True)
        assert rm.is_trading_allowed() is False

    def test_sebi_circuit_halts_trading(self):
        rm = RiskManager(RiskLimits())
        rm.update_market_state(sebi_circuit=True)
        assert rm.is_trading_allowed() is False

    def test_clearing_market_state_resumes_trading(self):
        rm = RiskManager(RiskLimits())
        rm.update_market_state(data_stale=True)
        assert rm.is_trading_allowed() is False
        rm.update_market_state(data_stale=False)
        assert rm.is_trading_allowed() is True

    def test_manual_kill_switch(self):
        rm = RiskManager(RiskLimits())
        rm.engage_kill_switch("manual halt")
        assert rm.is_trading_allowed() is False
        result = rm.check(_signal(ts=MIDDAY))
        assert result.passed is False
        rm.reset_kill_switch()
        assert rm.is_trading_allowed() is True


# ── Position accounting ─────────────────────────────────────────────────


class TestPositionAccounting:
    def test_open_and_close_track_position_count(self):
        rm = RiskManager(RiskLimits())
        rm.register_open(sector="IT")
        rm.register_open(sector="BANK")
        assert rm.open_positions == 2
        rm.register_close(pnl=10.0, sector="IT")
        assert rm.open_positions == 1

    def test_close_without_open_does_not_go_negative(self):
        rm = RiskManager(RiskLimits())
        rm.register_close(pnl=10.0, sector="IT")
        assert rm.open_positions == 0
