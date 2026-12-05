"""Hand-calculated unit tests for daycount.py."""

from __future__ import annotations

from datetime import date, datetime
import pytest

from bondengine.daycount import (
    SUPPORTED_CONVENTIONS,
    day_count,
    normalize_convention,
    year_fraction,
)


def test_prompt_given_expected_values() -> None:
    """Verify the two reference examples specified in M1; e.g. 30/360 US 15 Jan to 15 Jul == 180 and 0.5."""
    # Given: 30/360 US 15 Jan to 15 Jul -> 30*(7-1) + (15-15) = 180 days, 180/360 = 0.5
    assert day_count(date(2025, 1, 15), date(2025, 7, 15), "30/360 US") == 180
    assert year_fraction(date(2025, 1, 15), date(2025, 7, 15), "30/360 US") == pytest.approx(0.5, abs=1e-15)

    # Given: Actual/365 Fixed 1 Jan 2024 to 1 Jan 2025 -> 2024 is leap (366 days), fraction = 366/365
    assert day_count(date(2024, 1, 1), date(2025, 1, 1), "Actual/365 Fixed") == 366
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), "Actual/365 Fixed") == pytest.approx(
        366.0 / 365.0, abs=1e-15
    )


def test_30_360_us_month_end_and_february() -> None:
    """Verify 30/360 US rules on 31st and 28th/29th Feb cases; e.g. 2025-01-15 to 2025-03-31 == 76."""
    # 31st to 31st: d1=31->30, d2=31 (and d1==30)->30 -> 30*(3-1) + (30-30) = 60
    assert day_count(date(2025, 1, 31), date(2025, 3, 31), "30/360 US") == 60
    assert year_fraction(date(2025, 1, 31), date(2025, 3, 31), "30/360 US") == pytest.approx(60.0 / 360.0, abs=1e-15)

    # 15th to 31st: d1=15 (<30), so d2=31 stays 31 -> 30*(3-1) + (31-15) = 76
    assert day_count(date(2025, 1, 15), date(2025, 3, 31), "30/360 US") == 76
    assert year_fraction(date(2025, 1, 15), date(2025, 3, 31), "30/360 US") == pytest.approx(76.0 / 360.0, abs=1e-15)

    # 30th to 31st: d1=30, so d2=31->30 -> 30*(5-4) + (30-30) = 30
    assert day_count(date(2025, 4, 30), date(2025, 5, 31), "30/360 US") == 30

    # Jan 31 to non-leap Feb 28: start is not Feb; d1=31->30, d2=28 -> 30*(2-1) + (28-30) = 28
    assert day_count(date(2025, 1, 31), date(2025, 2, 28), "30/360 US") == 28

    # Jan 31 to leap Feb 29: start is not Feb; d1=31->30, d2=29 -> 30*(2-1) + (29-30) = 29
    assert day_count(date(2024, 1, 31), date(2024, 2, 29), "30/360 US") == 29

    # Non-leap Feb 28 to Mar 31: start is Feb EOM -> d1=30; then d2=31 and d1==30 -> d2=30 -> 30*(3-2) + 0 = 30
    assert day_count(date(2025, 2, 28), date(2025, 3, 31), "30/360 US") == 30

    # Leap Feb 29 to Mar 31: start is Feb EOM -> d1=30; then d2=31 and d1==30 -> d2=30 -> 30*(3-2) + 0 = 30
    assert day_count(date(2024, 2, 29), date(2024, 3, 31), "30/360 US") == 30

    # Leap Feb 28 (NOT Feb EOM) to Mar 31: d1=28, d2=31 stays 31 -> 30*(3-2) + (31-28) = 33
    assert day_count(date(2024, 2, 28), date(2024, 3, 31), "30/360 US") == 33

    # Non-leap Feb 28 to leap Feb 29: both are Feb EOM -> d1=30, d2=30 -> 360*(1) + 0 + 0 = 360 (1.0)
    assert day_count(date(2023, 2, 28), date(2024, 2, 29), "30/360 US") == 360
    assert year_fraction(date(2023, 2, 28), date(2024, 2, 29), "30/360 US") == pytest.approx(1.0, abs=1e-15)

    # Leap Feb 29 to non-leap Feb 28: both are Feb EOM -> d1=30, d2=30 -> 360*(1) + 0 + 0 = 360 (1.0)
    assert day_count(date(2024, 2, 29), date(2025, 2, 28), "30/360 US") == 360
    assert year_fraction(date(2024, 2, 29), date(2025, 2, 28), "30/360 US") == pytest.approx(1.0, abs=1e-15)


def test_30e_360_month_end_and_february() -> None:
    """Verify 30E/360 clamps 31 to 30 independently with no Feb EOM adjustment; e.g. 2025-01-15 to 2025-03-31 == 75."""
    # 15th to 31st: d1=15, d2=31->30 -> 30*(3-1) + (30-15) = 75
    assert day_count(date(2025, 1, 15), date(2025, 3, 31), "30E/360") == 75
    assert year_fraction(date(2025, 1, 15), date(2025, 3, 31), "30E/360") == pytest.approx(75.0 / 360.0, abs=1e-15)

    # Non-leap Feb 28 to Mar 31: d1=28 (unchanged), d2=31->30 -> 30*(3-2) + (30-28) = 32
    assert day_count(date(2025, 2, 28), date(2025, 3, 31), "30E/360") == 32

    # Leap Feb 29 to Mar 31: d1=29 (unchanged), d2=31->30 -> 30*(3-2) + (30-29) = 31
    assert day_count(date(2024, 2, 29), date(2024, 3, 31), "30E/360") == 31

    # Jan 31 to non-leap Feb 28: d1=31->30, d2=28 -> 30*(2-1) + (28-30) = 28
    assert day_count(date(2025, 1, 31), date(2025, 2, 28), "30E/360") == 28


def test_actual_360_and_actual_365_fixed() -> None:
    """Verify Actual/360 and Actual/365 Fixed across leap and non-leap spans; e.g. 2024-02-28 to 2024-03-01 == 2 days."""
    # Actual/360: 2024-01-31 to 2024-02-29 (leap Feb has 29 days) -> 29 days, 29/360
    assert day_count(date(2024, 1, 31), date(2024, 2, 29), "Actual/360") == 29
    assert year_fraction(date(2024, 1, 31), date(2024, 2, 29), "Actual/360") == pytest.approx(29.0 / 360.0, abs=1e-15)

    # Actual/360 across leap year: 2024-01-01 to 2025-01-01 -> 366 days, 366/360
    assert day_count(date(2024, 1, 1), date(2025, 1, 1), "Actual/360") == 366
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), "Actual/360") == pytest.approx(366.0 / 360.0, abs=1e-15)

    # Actual/365 Fixed non-leap full year: 2025-01-01 to 2026-01-01 -> 365 days, 1.0
    assert day_count(date(2025, 1, 1), date(2026, 1, 1), "Actual/365 Fixed") == 365
    assert year_fraction(date(2025, 1, 1), date(2026, 1, 1), "Actual/365 Fixed") == pytest.approx(1.0, abs=1e-15)

    # Leap vs non-leap across Feb 28 -> Mar 1: 2 days in 2024 vs 1 day in 2025
    assert day_count(date(2024, 2, 28), date(2024, 3, 1), "Actual/365 Fixed") == 2
    assert year_fraction(date(2024, 2, 28), date(2024, 3, 1), "Actual/365 Fixed") == pytest.approx(
        2.0 / 365.0, abs=1e-15
    )
    assert day_count(date(2025, 2, 28), date(2025, 3, 1), "Actual/365 Fixed") == 1
    assert year_fraction(date(2025, 2, 28), date(2025, 3, 1), "Actual/365 Fixed") == pytest.approx(
        1.0 / 365.0, abs=1e-15
    )


def test_actual_actual_isda_leap_and_year_splits() -> None:
    """Verify Actual/Actual ISDA across single, split-boundary, multi-year, and century years; e.g. 2024-01-01 to 2025-01-01 == 1.0."""
    # Full leap year: 366 days in 2024 -> 366/366 = 1.0
    assert day_count(date(2024, 1, 1), date(2025, 1, 1), "Actual/Actual ISDA") == 366
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), "Actual/Actual ISDA") == pytest.approx(1.0, abs=1e-15)

    # Full non-leap year: 365 days in 2025 -> 365/365 = 1.0
    assert day_count(date(2025, 1, 1), date(2026, 1, 1), "Actual/Actual ISDA") == 365
    assert year_fraction(date(2025, 1, 1), date(2026, 1, 1), "Actual/Actual ISDA") == pytest.approx(1.0, abs=1e-15)

    # Boundary split non-leap -> leap: 2023-12-31 to 2024-01-02 -> 1/365 + 1/366
    assert day_count(date(2023, 12, 31), date(2024, 1, 2), "Actual/Actual ISDA") == 2
    assert year_fraction(date(2023, 12, 31), date(2024, 1, 2), "Actual/Actual ISDA") == pytest.approx(
        (1.0 / 365.0) + (1.0 / 366.0), abs=1e-15
    )

    # Boundary split leap -> non-leap: 2024-07-01 to 2025-07-01
    # 2024: Jul(31)+Aug(31)+Sep(30)+Oct(31)+Nov(30)+Dec(31) = 184 days -> 184/366
    # 2025: Jan(31)+Feb(28)+Mar(31)+Apr(30)+May(31)+Jun(30) = 181 days -> 181/365
    # Total days = 184 + 181 = 365
    assert day_count(date(2024, 7, 1), date(2025, 7, 1), "Actual/Actual ISDA") == 365
    assert year_fraction(date(2024, 7, 1), date(2025, 7, 1), "Actual/Actual ISDA") == pytest.approx(
        (184.0 / 366.0) + (181.0 / 365.0), abs=1e-15
    )

    # Multi-year span 2023-07-01 to 2026-07-01:
    # 2023: 184/365; 2024: 366/366 = 1.0; 2025: 365/365 = 1.0; 2026: 181/365
    # Total days = 184 + 366 + 365 + 181 = 1096; Total fraction = 2 + (184+181)/365 = 3.0
    assert day_count(date(2023, 7, 1), date(2026, 7, 1), "Actual/Actual ISDA") == 1096
    assert year_fraction(date(2023, 7, 1), date(2026, 7, 1), "Actual/Actual ISDA") == pytest.approx(3.0, abs=1e-15)

    # Century rule: 1900 is non-leap (H1 = 31+28+31+30+31+30 = 181 days), 2000 is leap (H1 = 182 days)
    assert year_fraction(date(1900, 1, 1), date(1900, 7, 1), "Actual/Actual ISDA") == pytest.approx(
        181.0 / 365.0, abs=1e-15
    )
    assert year_fraction(date(2000, 1, 1), date(2000, 7, 1), "Actual/Actual ISDA") == pytest.approx(
        182.0 / 366.0, abs=1e-15
    )


@pytest.mark.parametrize("convention", SUPPORTED_CONVENTIONS)
@pytest.mark.parametrize(
    "same_day",
    [
        date(2024, 2, 29),
        date(2025, 2, 28),
        date(2025, 1, 31),
        date(2025, 6, 15),
    ],
)
def test_same_date_is_zero_for_all_conventions(convention: str, same_day: date) -> None:
    """Verify start == end produces 0 days and 0.0 fraction across all conventions; e.g. (2024-02-29, 2024-02-29) -> 0."""
    assert day_count(same_day, same_day, convention) == 0
    assert year_fraction(same_day, same_day, convention) == 0.0


def test_convention_aliases_and_error_cases() -> None:
    """Verify supported aliases normalize cleanly and invalid inputs raise clear errors; e.g. 'Unknown' -> ValueError."""
    assert normalize_convention("  30/360 US ") == "30/360 US"
    assert normalize_convention("30u/360") == "30/360 US"
    assert normalize_convention("eurobond basis") == "30E/360"
    assert normalize_convention("act/360") == "Actual/360"
    assert normalize_convention("Actual/365") == "Actual/365 Fixed"
    assert normalize_convention("ACT/ACT ISDA") == "Actual/Actual ISDA"

    # Unknown, removed, and ambiguous convention names must raise ValueError
    for bad_name in (
        "",
        "   ",
        "FOO/BAR",
        "30/360",
        "30/360 US (Bond Basis)",
        "Actual/Actual",
        "Actual/Actual ICMA",
    ):
        with pytest.raises(ValueError, match="Unknown or ambiguous"):
            day_count(date(2025, 1, 1), date(2025, 7, 1), bad_name)
        with pytest.raises(ValueError, match="Unknown or ambiguous"):
            year_fraction(date(2025, 1, 1), date(2025, 7, 1), bad_name)

    # Non-string convention raises TypeError
    with pytest.raises(TypeError):
        normalize_convention(123)  # type: ignore[arg-type]

    # Inverted date range raises ValueError
    with pytest.raises(ValueError, match="on or before"):
        day_count(date(2025, 7, 15), date(2025, 1, 15), "30/360 US")
    with pytest.raises(ValueError, match="on or before"):
        year_fraction(date(2025, 7, 15), date(2025, 1, 15), "Actual/365 Fixed")

    # Non-date and datetime inputs raise TypeError
    with pytest.raises(TypeError):
        day_count("2025-01-01", date(2025, 7, 1), "Actual/360")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        day_count(datetime(2025, 1, 1, 9, 0), date(2025, 7, 1), "Actual/360")