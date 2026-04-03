"""Trade cost domain models."""

from pydantic import BaseModel


class CostBreakdown(BaseModel):
    """Itemized cost breakdown for a single trade (round-trip)."""

    brokerage: float
    stt: float
    nse_charges: float
    sebi_fee: float
    stamp_duty: float
    gst: float
    total: float
    total_pct: float  # as percentage of trade value


class CostModelConfig(BaseModel):
    """Configurable cost model parameters."""

    brokerage_per_order: float = 20.0
    brokerage_pct_cap: float = 0.03
    stt_sell_pct: float = 0.025
    nse_transaction_pct: float = 0.00325
    sebi_fee_pct: float = 0.0001
    stamp_duty_pct: float = 0.003
    gst_pct: float = 18.0
