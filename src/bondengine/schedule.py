"""Coupon date and cash-flow schedule generation."""

from __future__ import annotations

import calendar as stdlib_calendar
from collections.abc import Iterable
import datetime
import math

from bondengine.business_days import adjust, normalize_business_day_convention
from bondengine.daycount import day_count, normalize_convention

SUPPORTED_FREQUENCIES: tuple[int, ...] = (1, 2, 4, 12)

CashFlow = tuple[datetime.date, float, float]


def _validate_schedule_inputs(
    issue: datetime.date,
    maturity: datetime.date,
    frequency: int,
    face_value: float,
    coupon_rate: float,
    end_of_month: bool,
    business_day_convention: str,
    day_count_convention: str,
) -> None:
    """Validate bond schedule parameters and raise clear errors on invalid inputs; e.g. _validate_schedule_inputs(datetime.date(2025, 1, 15), datetime.date(2028, 1, 15), 1, 100.0, 0.06, True, 'Unadjusted', '30/360 US')."""
    if isinstance(issue, datetime.datetime) or not isinstance(issue, datetime.date):
        raise TypeError(f"issue must be datetime.date (not datetime), got {type(issue).__name__}")
    if isinstance(maturity, datetime.datetime) or not isinstance(maturity, datetime.date):
        raise TypeError(f"maturity must be datetime.date (not datetime), got {type(maturity).__name__}")
    if issue >= maturity:
        raise ValueError(
            f"issue date ({issue.isoformat()}) must be strictly before maturity date ({maturity.isoformat()})"
        )

    if isinstance(frequency, bool) or not isinstance(frequency, int):
        raise TypeError(f"frequency must be int in {SUPPORTED_FREQUENCIES}, got {type(frequency).__name__}")
    if frequency not in SUPPORTED_FREQUENCIES:
        raise ValueError(f"frequency must be one of {SUPPORTED_FREQUENCIES}, got {frequency}")

    if isinstance(face_value, bool) or not isinstance(face_value, (int, float)):
        raise TypeError(f"face_value must be numeric, got {type(face_value).__name__}")
    if not math.isfinite(face_value) or face_value <= 0:
        raise ValueError(f"face_value must be finite and > 0, got {face_value}")

    if isinstance(coupon_rate, bool) or not isinstance(coupon_rate, (int, float)):
        raise TypeError(f"coupon_rate must be numeric, got {type(coupon_rate).__name__}")
    if not math.isfinite(coupon_rate) or coupon_rate < 0:
        raise ValueError(f"coupon_rate must be finite and >= 0, got {coupon_rate}")

    if not isinstance(end_of_month, bool):
        raise TypeError(f"end_of_month must be bool, got {type(end_of_month).__name__}")

    normalize_business_day_convention(business_day_convention)
    normalize_convention(day_count_convention)


def _is_month_end(value: datetime.date) -> bool:
    """Return True if value is the last calendar day of its month; e.g. _is_month_end(datetime.date(2024, 2, 29)) -> True."""
    _, last_day = stdlib_calendar.monthrange(value.year, value.month)
    return value.day == last_day


def _subtract_months(anchor: datetime.date, months: int, force_eom: bool) -> datetime.date:
    """Subtract months directly from anchor without chaining drift, snapping to month-end if force_eom is True; e.g. _subtract_months(datetime.date(2025, 2, 28), 6, True) -> datetime.date(2024, 8, 31)."""
    total_months = anchor.year * 12 + (anchor.month - 1) - months
    target_year, zero_month = divmod(total_months, 12)
    target_month = zero_month + 1
    if target_year < datetime.MINYEAR:
        raise ValueError(f"Computed schedule date falls before minimum year {datetime.MINYEAR}")
    _, last_day = stdlib_calendar.monthrange(target_year, target_month)
    target_day = last_day if force_eom else min(anchor.day, last_day)
    return datetime.date(target_year, target_month, target_day)


def _backward_coupon_grid(
    issue: datetime.date,
    maturity: datetime.date,
    frequency: int,
    end_of_month: bool,
) -> tuple[list[datetime.date], datetime.date | None]:
    """Generate unadjusted coupon dates backward from maturity and return (dates, prev_notional_date_if_stub); e.g. _backward_coupon_grid(datetime.date(2025, 1, 15), datetime.date(2027, 1, 15), 2, True)."""
    months_step = 12 // frequency
    force_eom = end_of_month and _is_month_end(maturity)

    descending: list[datetime.date] = []
    prev_notional: datetime.date | None = None
    period_index = 0
    while True:
        candidate = _subtract_months(maturity, period_index * months_step, force_eom)
        if candidate > issue:
            descending.append(candidate)
            period_index += 1
        elif candidate == issue:
            break
        else:
            prev_notional = candidate
            break

    descending.reverse()
    return descending, prev_notional


def generate_coupon_dates(
    issue: datetime.date,
    maturity: datetime.date,
    frequency: int,
    end_of_month: bool = False,
    business_day_convention: str = "Unadjusted",
    holidays: Iterable[datetime.date] | None = None,
) -> list[datetime.date]:
    """Generate coupon payment dates backward from maturity (unadjusted and end_of_month=False by default; pass end_of_month=True to snap month-end maturities to month-ends); e.g. generate_coupon_dates(datetime.date(2025, 1, 15), datetime.date(2027, 1, 15), 2)."""
    _validate_schedule_inputs(
        issue=issue,
        maturity=maturity,
        frequency=frequency,
        face_value=1.0,
        coupon_rate=0.0,
        end_of_month=end_of_month,
        business_day_convention=business_day_convention,
        day_count_convention="30/360 US",
    )
    unadjusted_dates, _ = _backward_coupon_grid(issue, maturity, frequency, end_of_month)
    return [adjust(dt, business_day_convention, holidays) for dt in unadjusted_dates]


def generate_schedule(
    issue: datetime.date,
    maturity: datetime.date,
    frequency: int,
    face_value: float,
    coupon_rate: float,
    end_of_month: bool = False,
    business_day_convention: str = "Unadjusted",
    holidays: Iterable[datetime.date] | None = None,
    day_count_convention: str = "30/360 US",
) -> list[CashFlow]:
    """Generate (date, coupon_amount, principal_amount) cash flows backward from maturity; end_of_month=False by default (True is opt-in), supports short first stub pro-rated by day_count, and zero-coupon (coupon_rate=0.0 as decimal); e.g. generate_schedule(datetime.date(2025, 1, 15), datetime.date(2028, 1, 15), 1, 100.0, 0.06)."""
    _validate_schedule_inputs(
        issue=issue,
        maturity=maturity,
        frequency=frequency,
        face_value=face_value,
        coupon_rate=coupon_rate,
        end_of_month=end_of_month,
        business_day_convention=business_day_convention,
        day_count_convention=day_count_convention,
    )
    face = float(face_value)
    rate = float(coupon_rate)

    if rate == 0.0:
        pay_date = adjust(maturity, business_day_convention, holidays)
        return [(pay_date, 0.0, face)]

    unadjusted_dates, prev_notional = _backward_coupon_grid(issue, maturity, frequency, end_of_month)
    period_coupon = face * rate / frequency

    # Pro-rate a short first stub using unadjusted period boundaries under day_count_convention.
    first_coupon = period_coupon
    if prev_notional is not None:
        first_date = unadjusted_dates[0]
        full_days = day_count(prev_notional, first_date, day_count_convention)
        stub_days = day_count(issue, first_date, day_count_convention)
        first_coupon = period_coupon * (stub_days / full_days)

    schedule: list[CashFlow] = []
    last_index = len(unadjusted_dates) - 1
    for idx, unadj_date in enumerate(unadjusted_dates):
        pay_date = adjust(unadj_date, business_day_convention, holidays)
        coupon_amount = first_coupon if idx == 0 else period_coupon
        principal_amount = face if idx == last_index else 0.0
        schedule.append((pay_date, coupon_amount, principal_amount))
    return schedule


def coupon_period_bounds(
    issue: datetime.date,
    maturity: datetime.date,
    frequency: int,
    settlement: datetime.date,
    end_of_month: bool = False,
    business_day_convention: str = "Unadjusted",
    holidays: Iterable[datetime.date] | None = None,
) -> tuple[datetime.date, datetime.date, datetime.date | None]:
    """Return unadjusted (accrual_start, period_start, next_coupon) around settlement (end_of_month=False by default); business-day adjustment affects payment dates only, not accrual or discount periods, and inside a short stub accrual_start is issue while period_start is the notional previous date; e.g. coupon_period_bounds(datetime.date(2025, 1, 15), datetime.date(2028, 1, 15), 2, datetime.date(2025, 4, 15))."""
    _validate_schedule_inputs(
        issue=issue,
        maturity=maturity,
        frequency=frequency,
        face_value=1.0,
        coupon_rate=0.0,
        end_of_month=end_of_month,
        business_day_convention=business_day_convention,
        day_count_convention="30/360 US",
    )
    if isinstance(settlement, datetime.datetime) or not isinstance(settlement, datetime.date):
        raise TypeError(f"settlement must be datetime.date (not datetime), got {type(settlement).__name__}")
    if holidays is not None:
        adjust(maturity, business_day_convention, holidays)

    if settlement < issue or settlement > maturity:
        raise ValueError(
            f"settlement ({settlement.isoformat()}) must lie within [{issue.isoformat()}, {maturity.isoformat()}]"
        )

    unadjusted_dates, prev_notional = _backward_coupon_grid(issue, maturity, frequency, end_of_month)
    first_unadj = unadjusted_dates[0]
    if settlement < first_unadj:
        period_start = prev_notional if prev_notional is not None else issue
        return issue, period_start, first_unadj

    for idx in range(len(unadjusted_dates) - 1):
        curr_unadj = unadjusted_dates[idx]
        next_unadj = unadjusted_dates[idx + 1]
        if curr_unadj <= settlement < next_unadj:
            return curr_unadj, curr_unadj, next_unadj

    prev_unadj = (
        unadjusted_dates[-2]
        if len(unadjusted_dates) >= 2
        else (prev_notional if prev_notional is not None else issue)
    )
    return maturity, prev_unadj, None

