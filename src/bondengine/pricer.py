"""Bond pricing (dirty/clean price) and accrued interest calculations."""

from __future__ import annotations

import datetime
import math

from bondengine.bond import Bond
from bondengine.daycount import day_count
from bondengine.schedule import coupon_period_bounds, generate_coupon_dates, generate_schedule


def _validate_settlement(bond: Bond, settlement: datetime.date) -> None:
    """Validate bond instance and settlement within [bond.issue, bond.maturity]; e.g. _validate_settlement(bond, datetime.date(2025, 4, 15))."""
    if not isinstance(bond, Bond):
        raise TypeError(f"bond must be Bond, got {type(bond).__name__}")
    if isinstance(settlement, datetime.datetime) or not isinstance(settlement, datetime.date):
        raise TypeError(f"settlement must be datetime.date (not datetime), got {type(settlement).__name__}")
    if settlement < bond.issue:
        raise ValueError(f"settlement ({settlement.isoformat()}) cannot be before issue ({bond.issue.isoformat()})")
    if settlement > bond.maturity:
        raise ValueError(f"settlement ({settlement.isoformat()}) cannot be after maturity ({bond.maturity.isoformat()})")


def _validate_yield(yield_: float, frequency: int) -> float:
    """Validate finite yield strictly greater than -frequency so (1 + yield/frequency) > 0; e.g. _validate_yield(0.05, 1) -> 0.05."""
    if isinstance(yield_, bool) or not isinstance(yield_, (int, float)):
        raise TypeError(f"yield_ must be numeric, got {type(yield_).__name__}")
    y = float(yield_)
    if not math.isfinite(y):
        raise ValueError(f"yield_ must be finite, got {yield_}")
    if y <= -frequency:
        raise ValueError(f"yield_ ({y}) must be strictly greater than -frequency (-{frequency}) for valid discounting")
    return y


def accrued_interest(bond: Bond, settlement: datetime.date) -> float:
    """Compute accrued interest via the ratio method: (face * coupon_rate / frequency) * day_count(accrual_start, settlement) / day_count(period_start, next_coupon) using unadjusted coupon period bounds (accrual_start is period_start in regular periods and bond.issue inside a short first stub; 0.0 on coupon/issue/maturity dates); e.g. accrued_interest(bond, datetime.date(2025, 4, 15)) -> 1.5."""
    _validate_settlement(bond, settlement)
    if bond.coupon_rate == 0.0:
        return 0.0

    accrual_start, period_start, next_coupon = coupon_period_bounds(
        issue=bond.issue,
        maturity=bond.maturity,
        frequency=bond.frequency,
        settlement=settlement,
        end_of_month=bond.end_of_month,
        business_day_convention=bond.business_day_convention,
        holidays=bond.holidays,
    )
    if next_coupon is None or settlement == accrual_start:
        return 0.0

    full_period_days = day_count(period_start, next_coupon, bond.day_count_convention)
    if full_period_days <= 0:
        raise ValueError("Invalid coupon period: non-positive day count between period bounds")
    elapsed_days = day_count(accrual_start, settlement, bond.day_count_convention)
    period_coupon = bond.face_value * bond.coupon_rate / bond.frequency
    return period_coupon * (elapsed_days / full_period_days)


def dirty_price(bond: Bond, settlement: datetime.date, yield_: float) -> float:
    """Compute dirty price as sum of remaining cash flows strictly after settlement discounted with periodic compounding at f = bond.frequency: cf / (1 + y/f) ** (w + k - 1), where w = days(settlement, next_coupon) / days(period_start, next_coupon) under bond.day_count_convention over unadjusted period bounds and k = 1, 2, ... counts unadjusted notional periods after settlement (payments on settlement are excluded); e.g. dirty_price(bond_3yr_6pct, datetime.date(2025, 1, 15), 0.05) -> 102.72324843794765."""
    _validate_settlement(bond, settlement)
    y = _validate_yield(yield_, bond.frequency)

    _, period_start, next_coupon = coupon_period_bounds(
        issue=bond.issue,
        maturity=bond.maturity,
        frequency=bond.frequency,
        settlement=settlement,
        end_of_month=bond.end_of_month,
        business_day_convention=bond.business_day_convention,
        holidays=bond.holidays,
    )
    if next_coupon is None:
        return 0.0

    full_period_days = day_count(period_start, next_coupon, bond.day_count_convention)
    days_to_next = day_count(settlement, next_coupon, bond.day_count_convention)
    if full_period_days <= 0:
        raise ValueError("Invalid coupon period: non-positive day count between period bounds")
    w = days_to_next / full_period_days

    schedule = generate_schedule(
        issue=bond.issue,
        maturity=bond.maturity,
        frequency=bond.frequency,
        face_value=bond.face_value,
        coupon_rate=bond.coupon_rate,
        end_of_month=bond.end_of_month,
        business_day_convention=bond.business_day_convention,
        holidays=bond.holidays,
        day_count_convention=bond.day_count_convention,
    )

    # Discounting uses unadjusted period dates; business-day adjustment affects payment dates only.
    unadj_coupon_dates = generate_coupon_dates(
        issue=bond.issue,
        maturity=bond.maturity,
        frequency=bond.frequency,
        end_of_month=bond.end_of_month,
        business_day_convention="Unadjusted",
    )
    if bond.coupon_rate == 0.0:
        cash_flows = [(bond.maturity, schedule[0][1] + schedule[0][2])]
    else:
        cash_flows = [(unadj_dt, c + p) for unadj_dt, (_, c, p) in zip(unadj_coupon_dates, schedule)]

    remaining_unadj = [dt for dt in unadj_coupon_dates if dt > settlement]
    period_index_by_date = {dt: idx + 1 for idx, dt in enumerate(remaining_unadj)}

    base = 1.0 + y / bond.frequency
    total = 0.0
    for unadj_date, amount in cash_flows:
        if unadj_date > settlement:
            k = period_index_by_date[unadj_date]
            total += amount / (base ** (w + k - 1))
    return total


def clean_price(bond: Bond, settlement: datetime.date, yield_: float) -> float:
    """Compute clean price as dirty_price(bond, settlement, yield_) - accrued_interest(bond, settlement); e.g. clean_price(par_bond, coupon_date, par_bond.coupon_rate) -> 100.0."""
    return dirty_price(bond, settlement, yield_) - accrued_interest(bond, settlement)
