"""Day-count conventions for fixed-income accrual and discounting."""

from __future__ import annotations

import calendar
from collections.abc import Callable
from datetime import date, datetime

DayCountFn = Callable[[date, date], int]
YearFractionFn = Callable[[date, date], float]

SUPPORTED_CONVENTIONS: tuple[str, ...] = (
    "30/360 US",
    "30E/360",
    "Actual/360",
    "Actual/365 Fixed",
    "Actual/Actual ISDA",
)

_CONVENTION_ALIASES: dict[str, str] = {
    "30/360 us": "30/360 US",
    "30u/360": "30/360 US",
    "30/360us": "30/360 US",
    "30e/360": "30E/360",
    "30e/360 (eurobond basis)": "30E/360",
    "30/360 eurobond": "30E/360",
    "eurobond basis": "30E/360",
    "actual/360": "Actual/360",
    "act/360": "Actual/360",
    "a/360": "Actual/360",
    "actual/365 fixed": "Actual/365 Fixed",
    "actual/365": "Actual/365 Fixed",
    "act/365 fixed": "Actual/365 Fixed",
    "act/365": "Actual/365 Fixed",
    "actual/365f": "Actual/365 Fixed",
    "act/365f": "Actual/365 Fixed",
    "a/365f": "Actual/365 Fixed",
    "actual/actual isda": "Actual/Actual ISDA",
    "act/act isda": "Actual/Actual ISDA",
    "actual/actual (isda)": "Actual/Actual ISDA",
    "act/act (isda)": "Actual/Actual ISDA",
}


def _validate_dates(start: date, end: date) -> None:
    """Validate that start and end are pure date instances with start <= end; e.g. _validate_dates(date(2025, 1, 1), date(2025, 7, 1))."""
    if isinstance(start, datetime) or not isinstance(start, date):
        raise TypeError(f"start must be datetime.date (not datetime), got {type(start).__name__}")
    if isinstance(end, datetime) or not isinstance(end, date):
        raise TypeError(f"end must be datetime.date (not datetime), got {type(end).__name__}")
    if start > end:
        raise ValueError(f"start date ({start.isoformat()}) must be on or before end date ({end.isoformat()})")


def _is_last_day_of_february(value: date) -> bool:
    """Return True if value is Feb 28 (non-leap) or Feb 29 (leap); e.g. _is_last_day_of_february(date(2024, 2, 29)) -> True."""
    if value.month != 2:
        return False
    last_day = 29 if calendar.isleap(value.year) else 28
    return value.day == last_day


def _days_360_formula(start: date, end: date, d1: int, d2: int) -> int:
    """Compute 30/360 day count from adjusted day-of-month integers d1 and d2; e.g. _days_360_formula(date(2025, 1, 15), date(2025, 7, 15), 15, 15) -> 180."""
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def _day_count_30_360_us(start: date, end: date) -> int:
    """Count days under 30/360 US (SIA/EOM): Feb EOM rules then 31->30 (d2 only if d1 in {30,31}); e.g. 15 Jan to 15 Jul -> 180."""
    d1 = start.day
    d2 = end.day
    start_feb_eom = _is_last_day_of_february(start)
    end_feb_eom = _is_last_day_of_february(end)
    if start_feb_eom and end_feb_eom:
        d2 = 30
    if start_feb_eom:
        d1 = 30
    if d2 == 31 and d1 in (30, 31):
        d2 = 30
    if d1 == 31:
        d1 = 30
    return _days_360_formula(start, end, d1, d2)


def _day_count_30e_360(start: date, end: date) -> int:
    """Count days under 30E/360 (ISDA 4.16(g) Eurobond Basis): clamp d1=31 and d2=31 to 30 independently; e.g. 15 Jan to 31 Mar -> 75."""
    d1 = 30 if start.day == 31 else start.day
    d2 = 30 if end.day == 31 else end.day
    return _days_360_formula(start, end, d1, d2)


def _day_count_actual(start: date, end: date) -> int:
    """Count exact calendar days between start and end; e.g. 1 Jan 2024 to 1 Jan 2025 -> 366."""
    return (end - start).days


def _year_fraction_30_360_us(start: date, end: date) -> float:
    """Return year fraction under 30/360 US (SIA/EOM) as day_count / 360; e.g. 15 Jan to 15 Jul -> 0.5."""
    return _day_count_30_360_us(start, end) / 360.0


def _year_fraction_30e_360(start: date, end: date) -> float:
    """Return year fraction under 30E/360 (Eurobond Basis) as day_count / 360; e.g. 15 Jan to 31 Mar -> 75/360."""
    return _day_count_30e_360(start, end) / 360.0


def _year_fraction_actual_360(start: date, end: date) -> float:
    """Return year fraction under Actual/360 as actual_days / 360; e.g. 1 Jan 2024 to 1 Jan 2025 -> 366/360."""
    return _day_count_actual(start, end) / 360.0


def _year_fraction_actual_365_fixed(start: date, end: date) -> float:
    """Return year fraction under Actual/365 Fixed as actual_days / 365; e.g. 1 Jan 2024 to 1 Jan 2025 -> 366/365."""
    return _day_count_actual(start, end) / 365.0


def _year_fraction_actual_actual_isda(start: date, end: date) -> float:
    """Return year fraction under Actual/Actual ISDA by splitting across years (366 leap, 365 non-leap); e.g. 2024-01-01 to 2025-01-01 -> 1.0."""
    if start.year == end.year:
        basis = 366.0 if calendar.isleap(start.year) else 365.0
        return (end - start).days / basis

    first_days = (date(start.year + 1, 1, 1) - start).days
    first_basis = 366.0 if calendar.isleap(start.year) else 365.0
    full_years = end.year - start.year - 1
    last_days = (end - date(end.year, 1, 1)).days
    last_basis = 366.0 if calendar.isleap(end.year) else 365.0
    return first_days / first_basis + full_years + last_days / last_basis


_CONVENTIONS: dict[str, tuple[DayCountFn, YearFractionFn]] = {
    "30/360 US": (_day_count_30_360_us, _year_fraction_30_360_us),
    "30E/360": (_day_count_30e_360, _year_fraction_30e_360),
    "Actual/360": (_day_count_actual, _year_fraction_actual_360),
    "Actual/365 Fixed": (_day_count_actual, _year_fraction_actual_365_fixed),
    "Actual/Actual ISDA": (_day_count_actual, _year_fraction_actual_actual_isda),
}


def normalize_convention(convention: str) -> str:
    """Normalize a day-count convention name or raise ValueError if unknown/ambiguous; e.g. normalize_convention('act/360') -> 'Actual/360'."""
    if not isinstance(convention, str):
        raise TypeError(f"convention must be str, got {type(convention).__name__}")
    key = " ".join(convention.strip().split()).lower()
    canonical = _CONVENTION_ALIASES.get(key)
    if canonical is None:
        supported = ", ".join(SUPPORTED_CONVENTIONS)
        raise ValueError(f"Unknown or ambiguous day-count convention {convention!r}. Supported: {supported}")
    return canonical


def day_count(start: date, end: date, convention: str) -> int:
    """Return day count between start and end under the given convention; e.g. day_count(date(2025, 1, 15), date(2025, 7, 15), '30/360 US') -> 180."""
    _validate_dates(start, end)
    canonical = normalize_convention(convention)
    day_counter, _ = _CONVENTIONS[canonical]
    return day_counter(start, end)


def year_fraction(start: date, end: date, convention: str) -> float:
    """Return year fraction between start and end under the given convention; e.g. year_fraction(date(2025, 1, 15), date(2025, 7, 15), '30/360 US') -> 0.5."""
    _validate_dates(start, end)
    canonical = normalize_convention(convention)
    _, fraction_fn = _CONVENTIONS[canonical]
    return fraction_fn(start, end)
