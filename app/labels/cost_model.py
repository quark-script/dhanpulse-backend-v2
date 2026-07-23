"""Indian market cost model — single source of truth for trade costs.

Covers Dhan intraday equity on NSE:
- Brokerage: Rs 20/order flat or 0.03%, whichever is lower
- STT: 0.025% on sell turnover
- NSE Transaction Charges: 0.00325% on total turnover
- SEBI Turnover Fee: 0.0001% on total turnover
- Stamp Duty: ~0.003% on buy turnover (varies by state)
- GST: 18% on (brokerage + transaction charges)

Typical round-trip cost: ~0.06-0.08% of trade value.

Also covers Dhan CNC equity delivery (swing trades):
- Brokerage: Rs 0
- STT: 0.1% on BOTH buy and sell turnover
- NSE Transaction Charges: 0.00297% each side
- SEBI Turnover Fee: 0.0001% each side
- Stamp Duty: 0.015% on buy turnover
- DP charge: ~Rs 15.34 + GST per ISIN per sell day
- GST: 18% on (transaction charges + DP charge)

Typical delivery round-trip cost: ~0.25-0.30% of trade value.
"""

from app.domain.cost import CostBreakdown, CostModelConfig, DeliveryCostConfig

DEFAULT_CONFIG = CostModelConfig()
DELIVERY_CONFIG = DeliveryCostConfig()


def calculate_trade_cost(
    price: float,
    quantity: int,
    config: CostModelConfig | None = None,
) -> CostBreakdown:
    """Calculate round-trip (buy + sell) cost for an intraday equity trade.

    Args:
        price: Per-share price in INR.
        quantity: Number of shares.
        config: Cost parameters. Uses defaults if None.

    Returns:
        CostBreakdown with itemized costs and total as percentage.
    """
    cfg = config or DEFAULT_CONFIG
    turnover = price * quantity  # single leg

    # Brokerage — flat fee or percentage cap, whichever is lower (per leg)
    brokerage_per_leg = min(
        cfg.brokerage_per_order,
        turnover * cfg.brokerage_pct_cap / 100,
    )
    brokerage = brokerage_per_leg * 2  # buy + sell

    # STT — only on sell side
    stt = turnover * cfg.stt_sell_pct / 100

    # NSE transaction charges — on total turnover (both legs)
    nse_charges = turnover * 2 * cfg.nse_transaction_pct / 100

    # SEBI fee — on total turnover (both legs)
    sebi_fee = turnover * 2 * cfg.sebi_fee_pct / 100

    # Stamp duty — on buy turnover only
    stamp_duty = turnover * cfg.stamp_duty_pct / 100

    # GST — 18% on (brokerage + NSE transaction charges)
    gst = (brokerage + nse_charges) * cfg.gst_pct / 100

    total = brokerage + stt + nse_charges + sebi_fee + stamp_duty + gst
    total_pct = (total / turnover) * 100 if turnover > 0 else 0.0

    return CostBreakdown(
        brokerage=round(brokerage, 2),
        stt=round(stt, 2),
        nse_charges=round(nse_charges, 2),
        sebi_fee=round(sebi_fee, 2),
        stamp_duty=round(stamp_duty, 2),
        gst=round(gst, 2),
        total=round(total, 2),
        total_pct=round(total_pct, 4),
    )


def net_return_pct(
    gross_return_pct: float,
    price: float,
    quantity: int,
    config: CostModelConfig | None = None,
) -> float:
    """Calculate net return after subtracting round-trip costs.

    Args:
        gross_return_pct: Raw percentage return (e.g. 0.15 for 0.15%).
        price: Entry price per share.
        quantity: Number of shares.

    Returns:
        Net return as percentage after costs.
    """
    cost = calculate_trade_cost(price, quantity, config)
    return round(gross_return_pct - cost.total_pct, 4)


def calculate_delivery_cost(
    price: float,
    quantity: int,
    config: DeliveryCostConfig | None = None,
) -> CostBreakdown:
    """Round-trip (buy + sell) cost for a CNC delivery equity trade.

    Dhan charges zero brokerage on delivery, but STT applies to BOTH sides
    (vs sell-only intraday) and each sell incurs a flat DP charge.
    """
    cfg = config or DELIVERY_CONFIG
    turnover = price * quantity  # single leg

    stt = turnover * 2 * cfg.stt_pct_per_side / 100
    nse_charges = turnover * 2 * cfg.nse_transaction_pct / 100
    sebi_fee = turnover * 2 * cfg.sebi_fee_pct / 100
    stamp_duty = turnover * cfg.stamp_duty_buy_pct / 100
    dp_charge = cfg.dp_charge if turnover > 0 else 0.0
    gst = (nse_charges + dp_charge) * cfg.gst_pct / 100

    total = stt + nse_charges + sebi_fee + stamp_duty + dp_charge + gst
    total_pct = (total / turnover) * 100 if turnover > 0 else 0.0

    return CostBreakdown(
        brokerage=0.0,
        stt=round(stt, 2),
        nse_charges=round(nse_charges, 2),
        sebi_fee=round(sebi_fee, 2),
        stamp_duty=round(stamp_duty, 2),
        gst=round(gst, 2),
        dp_charge=round(dp_charge, 2),
        total=round(total, 2),
        total_pct=round(total_pct, 4),
    )


def delivery_net_return_pct(
    gross_return_pct: float,
    price: float,
    quantity: int,
    config: DeliveryCostConfig | None = None,
) -> float:
    """Net return after round-trip delivery costs."""
    cost = calculate_delivery_cost(price, quantity, config)
    return round(gross_return_pct - cost.total_pct, 4)
