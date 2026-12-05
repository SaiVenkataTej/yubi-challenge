"""Hand-calculated unit tests for calendar.py and schedule.py."""

from __future__ import annotations

import datetime
import pytest

from bondengine.business_days import (
    adjust,
    is_business_day,
    is_weekend,
    normalize_business_day_convention,
)
from bondengine.schedule import generate_coupon_dates, generate_schedule


def test_3yr_annual_6pct_bond_cash_flows() -> None:
    """Verify 3-year annual 6% bond with face 100 produces cash flows 6, 6, 106; e.g. total == [6.0, 6.0, 106.0]."""
    # 3-year annual from 2025-01-15 to 2028-01-15:
    # Coupon dates backward: 2028-01-15, 2027-01-15, 2026-01-15 (stops at 2025-01-15 == issue).
    # Periodic coupon = 100 * 0.06 / 1 = 6.0; principal = 100.0 at maturity.
    schedule = generate_schedule(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2028, 1, 15),
        frequency=1,
        face_value=100.0,
        coupon_rate=0.06,
    )
    assert schedule == [
        (datetime.date(2026, 1, 15), 6.0, 0.0),
        (datetime.date(2027, 1, 15), 6.0, 0.0),
        (datetime.date(2028, 1, 15), 6.0, 100.0),
    ]
    assert [coupon + principal for _, coupon, principal in schedule] == [6.0, 6.0, 106.0]


def test_2yr_semiannual_quarterly_and_monthly_schedules() -> None:
    """Verify 2-year semi-annual gives 4 cash flows, plus frequency 4 and 12 counts; e.g. 2yr semi-annual -> len 4."""
    # 2-year semi-annual (2025-01-15 to 2027-01-15, freq=2, coupon=5%, face=100):
    # Backward 6m steps: 2025-07-15, 2026-01-15, 2026-07-15, 2027-01-15 -> 4 flows, coupon = 100*0.05/2 = 2.5.
    semi = generate_schedule(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2027, 1, 15),
        frequency=2,
        face_value=100.0,
        coupon_rate=0.05,
    )
    assert semi == [
        (datetime.date(2025, 7, 15), 2.5, 0.0),
        (datetime.date(2026, 1, 15), 2.5, 0.0),
        (datetime.date(2026, 7, 15), 2.5, 0.0),
        (datetime.date(2027, 1, 15), 2.5, 100.0),
    ]

    # 1-year quarterly (freq=4, 8%, face=1000): 4 flows of 20.0, final principal 1000.0.
    quarterly = generate_schedule(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2026, 1, 15),
        frequency=4,
        face_value=1000.0,
        coupon_rate=0.08,
    )
    assert quarterly == [
        (datetime.date(2025, 4, 15), 20.0, 0.0),
        (datetime.date(2025, 7, 15), 20.0, 0.0),
        (datetime.date(2025, 10, 15), 20.0, 0.0),
        (datetime.date(2026, 1, 15), 20.0, 1000.0),
    ]

    # 3-month monthly (freq=12, 6%, face=1200): 3 flows of 6.0, final principal 1200.0.
    monthly = generate_schedule(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2025, 4, 15),
        frequency=12,
        face_value=1200.0,
        coupon_rate=0.06,
    )
    assert monthly == [
        (datetime.date(2025, 2, 15), 6.0, 0.0),
        (datetime.date(2025, 3, 15), 6.0, 0.0),
        (datetime.date(2025, 4, 15), 6.0, 1200.0),
    ]


def test_zero_coupon_bond_gives_single_cash_flow() -> None:
    """Verify zero-coupon bond yields exactly one cash flow at maturity; e.g. coupon_rate=0.0 -> [(maturity, 0.0, face)]."""
    # 5-year zero-coupon bond (2025-01-15 to 2030-01-15, face=100, coupon_rate=0.0):
    # Exactly 1 cash flow on maturity: (2030-01-15, 0.0, 100.0).
    zcb = generate_schedule(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2030, 1, 15),
        frequency=1,
        face_value=100.0,
        coupon_rate=0.0,
    )
    assert zcb == [(datetime.date(2030, 1, 15), 0.0, 100.0)]

    # Zero-coupon with Following adjustment when maturity falls on Saturday 2027-07-31:
    # 2027-07-31 is Saturday (2025-07-31 Thu -> 2026-07-31 Fri -> 2027-07-31 Sat) -> Monday 2027-08-02.
    zcb_adj = generate_schedule(
        issue=datetime.date(2025, 7, 31),
        maturity=datetime.date(2027, 7, 31),
        frequency=2,
        face_value=100.0,
        coupon_rate=0.0,
        business_day_convention="Following",
    )
    assert zcb_adj == [(datetime.date(2027, 8, 2), 0.0, 100.0)]


def test_weekend_and_holiday_adjustments() -> None:
    """Verify Following vs Modified Following vs Unadjusted on Saturday dates and holidays; e.g. 2025-05-31 -> 2025-06-02 vs 2025-05-30."""
    # Calendar check: 2025-01-01 is Wed; +149 days to 2025-05-30 (149 = 21*7 + 2 -> Fri), so 2025-05-31 is Saturday.
    sat_month_end = datetime.date(2025, 5, 31)
    assert is_weekend(sat_month_end) is True
    assert is_weekend(datetime.date(2025, 6, 1)) is True  # Sunday
    assert is_weekend(datetime.date(2025, 5, 30)) is False  # Friday
    assert is_business_day(datetime.date(2025, 5, 30), set()) is True

    # 2025-05-31 (Saturday, month-end):
    # - Unadjusted: stays 2025-05-31
    # - Following: Sat May 31 -> Sun Jun 1 -> Mon 2025-06-02 (crosses into June)
    # - Modified Following: forward crosses into June, so roll backward to Fri 2025-05-30
    assert adjust(sat_month_end, "Unadjusted", set()) == datetime.date(2025, 5, 31)
    assert adjust(sat_month_end, "Following", set()) == datetime.date(2025, 6, 2)
    assert adjust(sat_month_end, "Modified Following", set()) == datetime.date(2025, 5, 30)

    # Same month-end Saturday if Friday 2025-05-30 is ALSO a holiday: rolls back to Thursday 2025-05-29.
    assert adjust(sat_month_end, "Modified Following", {datetime.date(2025, 5, 30)}) == datetime.date(2025, 5, 29)

    # Mid-month Saturday 2025-03-15 (2025-01-01 Wed + 73 days = 10*7 + 3 -> Sat):
    # Forward is Mon 2025-03-17 (same month), so Following and Modified Following both yield 2025-03-17.
    # If Mon 2025-03-17 is a holiday, both advance to Tue 2025-03-18.
    sat_mid_month = datetime.date(2025, 3, 15)
    assert adjust(sat_mid_month, "Following", set()) == datetime.date(2025, 3, 17)
    assert adjust(sat_mid_month, "Modified Following", set()) == datetime.date(2025, 3, 17)
    assert adjust(sat_mid_month, "Modified Following", {datetime.date(2025, 3, 17)}) == datetime.date(2025, 3, 18)

    # Schedule integration: default unadjusted vs Following vs Modified Following on 2025-05-31 maturity.
    unadj = generate_schedule(
        issue=datetime.date(2024, 11, 30),
        maturity=datetime.date(2025, 5, 31),
        frequency=2,
        face_value=100.0,
        coupon_rate=0.06,
    )
    foll = generate_schedule(
        issue=datetime.date(2024, 11, 30),
        maturity=datetime.date(2025, 5, 31),
        frequency=2,
        face_value=100.0,
        coupon_rate=0.06,
        business_day_convention="Following",
    )
    mod_foll = generate_schedule(
        issue=datetime.date(2024, 11, 30),
        maturity=datetime.date(2025, 5, 31),
        frequency=2,
        face_value=100.0,
        coupon_rate=0.06,
        business_day_convention="Modified Following",
    )
    assert unadj == [(datetime.date(2025, 5, 31), 3.0, 100.0)]
    assert foll == [(datetime.date(2025, 6, 2), 3.0, 100.0)]
    assert mod_foll == [(datetime.date(2025, 5, 30), 3.0, 100.0)]


def test_month_end_schedule_through_february_leap_and_non_leap() -> None:
    """Verify backward month-end schedule across leap (2024-02-29) and non-leap (2025-02-28) February; e.g. EOM True vs False."""
    # Semi-annual 2023-08-31 to 2025-02-28 with EOM=True:
    # Maturity 2025-02-28 is month-end -> backward 6m steps snap to 2024-08-31, 2024-02-29 (leap), 2023-08-31 (==issue).
    leap_semi_dates = generate_coupon_dates(
        issue=datetime.date(2023, 8, 31),
        maturity=datetime.date(2025, 2, 28),
        frequency=2,
        end_of_month=True,
    )
    assert leap_semi_dates == [
        datetime.date(2024, 2, 29),
        datetime.date(2024, 8, 31),
        datetime.date(2025, 2, 28),
    ]

    # Monthly EOM=True across leap Feb 2024 (2024-01-31 to 2024-04-30):
    # Dates: 2024-02-29, 2024-03-31, 2024-04-30.
    leap_monthly = generate_coupon_dates(
        issue=datetime.date(2024, 1, 31),
        maturity=datetime.date(2024, 4, 30),
        frequency=12,
        end_of_month=True,
    )
    assert leap_monthly == [
        datetime.date(2024, 2, 29),
        datetime.date(2024, 3, 31),
        datetime.date(2024, 4, 30),
    ]

    # Monthly EOM=True across non-leap Feb 2025 (2025-01-31 to 2025-04-30):
    # Dates: 2025-02-28, 2025-03-31, 2025-04-30.
    non_leap_monthly = generate_coupon_dates(
        issue=datetime.date(2025, 1, 31),
        maturity=datetime.date(2025, 4, 30),
        frequency=12,
        end_of_month=True,
    )
    assert non_leap_monthly == [
        datetime.date(2025, 2, 28),
        datetime.date(2025, 3, 31),
        datetime.date(2025, 4, 30),
    ]

    # Monthly EOM=False from 2025-04-30 (day=30) to 2025-01-30:
    # Target day stays 30 (clamped to 28 in Feb): 2025-02-28, 2025-03-30, 2025-04-30 (Mar stays 30th, no drift to 28th).
    no_eom_monthly = generate_coupon_dates(
        issue=datetime.date(2025, 1, 30),
        maturity=datetime.date(2025, 4, 30),
        frequency=12,
        end_of_month=False,
    )
    assert no_eom_monthly == [
        datetime.date(2025, 2, 28),
        datetime.date(2025, 3, 30),
        datetime.date(2025, 4, 30),
    ]

    # Semi-annual 2026-04-30 to 2027-04-30 (Apr 30 is month-end of 30-day month; Oct has 31 days):
    # - end_of_month=False (also default): keeps day=min(30, 31)=30 -> [2026-10-30, 2027-04-30].
    # - end_of_month=True (opt-in): snaps Oct 2026 to month-end 31 -> [2026-10-31, 2027-04-30].
    assert generate_coupon_dates(
        issue=datetime.date(2026, 4, 30),
        maturity=datetime.date(2027, 4, 30),
        frequency=2,
    ) == [datetime.date(2026, 10, 30), datetime.date(2027, 4, 30)]
    assert generate_coupon_dates(
        issue=datetime.date(2026, 4, 30),
        maturity=datetime.date(2027, 4, 30),
        frequency=2,
        end_of_month=False,
    ) == [datetime.date(2026, 10, 30), datetime.date(2027, 4, 30)]
    assert generate_coupon_dates(
        issue=datetime.date(2026, 4, 30),
        maturity=datetime.date(2027, 4, 30),
        frequency=2,
        end_of_month=True,
    ) == [datetime.date(2026, 10, 31), datetime.date(2027, 4, 30)]


def test_short_first_period_stub_pro_rating() -> None:
    """Verify backward generation creates a short first stub pro-rated by day_count; e.g. 90/180 of 3.0 == 1.5."""
    # Issue 2025-04-15, Maturity 2026-01-15, freq=2, face=100, rate=6%, day_count='30/360 US':
    # Backward grid: 2026-01-15, 2025-07-15, prev_notional=2025-01-15 (< issue).
    # Regular semi-annual coupon = 100 * 0.06 / 2 = 3.0.
    # Full notional period 2025-01-15 -> 2025-07-15 under 30/360 US = 180 days.
    # Short first stub 2025-04-15 -> 2025-07-15 under 30/360 US = 30*(7-4) + (15-15) = 90 days.
    # Stub coupon = 3.0 * (90 / 180) = 1.5.
    stub_sched = generate_schedule(
        issue=datetime.date(2025, 4, 15),
        maturity=datetime.date(2026, 1, 15),
        frequency=2,
        face_value=100.0,
        coupon_rate=0.06,
        day_count_convention="30/360 US",
    )
    assert len(stub_sched) == 2
    assert stub_sched[0][0] == datetime.date(2025, 7, 15)
    assert stub_sched[0][1] == pytest.approx(1.5, abs=1e-15)
    assert stub_sched[0][2] == 0.0
    assert stub_sched[1] == (datetime.date(2026, 1, 15), 3.0, 100.0)


def test_invalid_calendar_and_schedule_inputs_raise_errors() -> None:
    """Verify unknown conventions and malformed schedule inputs raise clear ValueError/TypeError; e.g. freq=3 -> ValueError."""
    # Calendar validation errors
    with pytest.raises(ValueError, match="Unknown business-day convention"):
        normalize_business_day_convention("Preceding")
    with pytest.raises(ValueError, match="Unknown business-day convention"):
        adjust(datetime.date(2025, 5, 31), "BadRule", set())
    with pytest.raises(TypeError):
        adjust(datetime.date(2025, 5, 31), "Following", "2025-01-01")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        is_weekend(datetime.datetime(2025, 5, 31, 12, 0))

    # Schedule validation errors: invalid frequency (not in 1, 2, 4, 12)
    for bad_freq in (0, 3, 6, -2):
        with pytest.raises(ValueError, match="frequency"):
            generate_schedule(datetime.date(2025, 1, 15), datetime.date(2026, 1, 15), bad_freq, 100.0, 0.05)
    with pytest.raises(TypeError):
        generate_schedule(datetime.date(2025, 1, 15), datetime.date(2026, 1, 15), True, 100.0, 0.05)  # type: ignore[arg-type]

    # Negative coupon rate
    with pytest.raises(ValueError, match="coupon_rate"):
        generate_schedule(datetime.date(2025, 1, 15), datetime.date(2026, 1, 15), 1, 100.0, -0.01)

    # Face value <= 0
    for bad_face in (0.0, -100.0):
        with pytest.raises(ValueError, match="face_value"):
            generate_schedule(datetime.date(2025, 1, 15), datetime.date(2026, 1, 15), 1, bad_face, 0.05)

    # Issue date on or after maturity
    with pytest.raises(ValueError, match="strictly before"):
        generate_schedule(datetime.date(2026, 1, 15), datetime.date(2026, 1, 15), 1, 100.0, 0.05)
    with pytest.raises(ValueError, match="strictly before"):
        generate_schedule(datetime.date(2027, 1, 15), datetime.date(2026, 1, 15), 1, 100.0, 0.05)
