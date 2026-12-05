"""Business-day calendars and date-adjustment conventions."""

from __future__ import annotations

from collections.abc import Iterable
import datetime

SUPPORTED_BUSINESS_DAY_CONVENTIONS: tuple[str, ...] = (
    "Following",
    "Modified Following",
    "Unadjusted",
)

_CONVENTION_ALIASES: dict[str, str] = {
    "following": "Following",
    "modified following": "Modified Following",
    "modified_following": "Modified Following",
    "mod following": "Modified Following",
    "modfollowing": "Modified Following",
    "unadjusted": "Unadjusted",
}


def _validate_date(value: datetime.date, param_name: str = "date") -> None:
    """Validate that value is a pure datetime.date (not datetime); e.g. _validate_date(datetime.date(2025, 1, 1))."""
    if isinstance(value, datetime.datetime) or not isinstance(value, datetime.date):
        raise TypeError(f"{param_name} must be datetime.date (not datetime), got {type(value).__name__}")


def _validate_holidays(holidays: Iterable[datetime.date] | None) -> frozenset[datetime.date]:
    """Validate and convert an optional iterable of holiday dates into a frozenset; e.g. _validate_holidays({datetime.date(2025, 1, 1)})."""
    if holidays is None:
        return frozenset()
    if isinstance(holidays, (str, bytes)):
        raise TypeError("holidays must be an iterable of datetime.date, not str or bytes")
    validated: set[datetime.date] = set()
    for item in holidays:
        _validate_date(item, "holiday")
        validated.add(item)
    return frozenset(validated)


def normalize_business_day_convention(convention: str) -> str:
    """Normalize a business-day convention name or raise ValueError if unknown; e.g. normalize_business_day_convention('modified following') -> 'Modified Following'."""
    if not isinstance(convention, str):
        raise TypeError(f"convention must be str, got {type(convention).__name__}")
    key = " ".join(convention.strip().split()).lower()
    canonical = _CONVENTION_ALIASES.get(key)
    if canonical is None:
        supported = ", ".join(SUPPORTED_BUSINESS_DAY_CONVENTIONS)
        raise ValueError(f"Unknown business-day convention {convention!r}. Supported: {supported}")
    return canonical


def is_weekend(date: datetime.date) -> bool:
    """Return True if date is Saturday (5) or Sunday (6) under a Mon-Fri business week; e.g. is_weekend(datetime.date(2025, 5, 31)) -> True."""
    _validate_date(date)
    return date.weekday() >= 5


def is_business_day(date: datetime.date, holidays: Iterable[datetime.date] | None = None) -> bool:
    """Return True if date is neither a weekend nor in holidays; e.g. is_business_day(datetime.date(2025, 5, 30), set()) -> True."""
    _validate_date(date)
    holiday_set = _validate_holidays(holidays)
    return not is_weekend(date) and date not in holiday_set


def _step_to_business_day(
    start: datetime.date,
    step_days: int,
    holiday_set: frozenset[datetime.date],
) -> datetime.date:
    """Step forward (+1) or backward (-1) until hitting a business day not in holiday_set; e.g. _step_to_business_day(datetime.date(2025, 5, 31), 1, frozenset()) -> datetime.date(2025, 6, 2)."""
    delta = datetime.timedelta(days=step_days)
    current = start
    while current.weekday() >= 5 or current in holiday_set:
        try:
            current = current + delta
        except OverflowError as exc:
            raise ValueError(f"No business day found within valid date bounds starting from {start.isoformat()}") from exc
    return current


def adjust(
    date: datetime.date,
    convention: str,
    holidays: Iterable[datetime.date] | None = None,
) -> datetime.date:
    """Adjust date using Following (next biz day), Modified Following (next unless crossing month, else prev), or Unadjusted; e.g. adjust(datetime.date(2025, 5, 31), 'Modified Following', set()) -> datetime.date(2025, 5, 30)."""
    _validate_date(date)
    canonical = normalize_business_day_convention(convention)
    holiday_set = _validate_holidays(holidays)

    if canonical == "Unadjusted":
        return date
    if date.weekday() < 5 and date not in holiday_set:
        return date
    if canonical == "Following":
        return _step_to_business_day(date, 1, holiday_set)

    # Modified Following: roll forward unless it crosses into a new month, then roll backward from original date.
    forward = _step_to_business_day(date, 1, holiday_set)
    if forward.year == date.year and forward.month == date.month:
        return forward
    return _step_to_business_day(date, -1, holiday_set)
