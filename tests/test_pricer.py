"""Hand-calculated unit tests and cross-checks for bond.py and pricer.py."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import datetime
import math
import pytest

from bondengine.bond import Bond
from bondengine.daycount import day_count
from bondengine.pricer import accrued_interest, clean_price, dirty_price
from bondengine.schedule import generate_schedule


def test_3yr_6pct_annual_bond_at_issue() -> None:
    """Verify 3-year 6% annual bond at 5% yield on issue date matches hand calculation; e.g. dirty == 102.7232."""
    # Hand calculation:
    # Bond: 3yr annual 6%, face 100, freq 1, 30/360 US, settlement = issue (2025-01-15), yield = 5%.
    # Cash flows: 6 at t=1, 6 at t=2, 106 at t=3.
    # PV = 6/1.05 + 6/1.05^2 + 106/1.05^3
    #    = 5.714285714285714 + 5.442176870748299 + 91.56678585291364 = 102.72324843794765 (~102.7232).
    # On issue date, accrued = 0, so clean == dirty.
    bond = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2028, 1, 15),
        coupon_rate=0.06,
        frequency=1,
        face_value=100.0,
        day_count_convention="30/360 US",
    )
    expected = 6.0 / 1.05 + 6.0 / (1.05**2) + 106.0 / (1.05**3)

    dirty = dirty_price(bond, datetime.date(2025, 1, 15), 0.05)
    accrued = accrued_interest(bond, datetime.date(2025, 1, 15))
    clean = clean_price(bond, datetime.date(2025, 1, 15), 0.05)

    assert dirty == pytest.approx(102.7232, abs=1e-4)
    assert dirty == pytest.approx(expected, abs=1e-12)
    assert accrued == 0.0
    assert clean == pytest.approx(dirty, abs=1e-15)


def test_5yr_zero_coupon_annual_frequency() -> None:
    """Verify 5-year zero-coupon bond at 5% yield (freq=1) matches 100 / 1.05^5; e.g. 78.3526."""
    # Hand calculation:
    # Zero-coupon: 5 years (2025-01-15 to 2030-01-15), face 100, freq 1, yield 5%.
    # PV = 100 / (1 + 0.05)^5 = 100 / 1.2762815625 = 78.35261664684589 (~78.3526).
    zcb = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2030, 1, 15),
        coupon_rate=0.0,
        frequency=1,
        face_value=100.0,
        day_count_convention="30/360 US",
    )
    expected_issue = 100.0 / (1.05**5)

    assert dirty_price(zcb, datetime.date(2025, 1, 15), 0.05) == pytest.approx(78.3526, abs=1e-4)
    assert dirty_price(zcb, datetime.date(2025, 1, 15), 0.05) == pytest.approx(expected_issue, abs=1e-12)
    assert accrued_interest(zcb, datetime.date(2027, 7, 15)) == 0.0

    # Mid-life zero-coupon check at 2027-07-15 (2.5 years remaining: w=180/360=0.5, k=3 -> 0.5 + 3 - 1 = 2.5):
    # PV = 100 / 1.05^2.5 = 88.51700409749459.
    expected_mid = 100.0 / (1.05**2.5)
    assert dirty_price(zcb, datetime.date(2027, 7, 15), 0.05) == pytest.approx(expected_mid, abs=1e-12)
    assert clean_price(zcb, datetime.date(2027, 7, 15), 0.05) == pytest.approx(expected_mid, abs=1e-12)


def test_par_bond_on_coupon_date_clean_price_100() -> None:
    """Verify coupon_rate == yield on a coupon date yields clean_price == 100; e.g. 6% semi-annual at 6% == 100.0."""
    # Hand calculation:
    # 3-year semi-annual 6% bond (2025-01-15 to 2028-01-15), face 100, yield 6% (y/2 = 0.03).
    # On coupon date 2026-01-15, 4 semi-annual coupons of 3.0 remain + 100 at k=4.
    # PV = 3/1.03 + 3/1.03^2 + 3/1.03^3 + 103/1.03^4 = 100.0; accrued = 0 -> clean = 100.0.
    bond = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2028, 1, 15),
        coupon_rate=0.06,
        frequency=2,
        face_value=100.0,
        day_count_convention="30/360 US",
    )
    for coupon_dt in (datetime.date(2025, 1, 15), datetime.date(2025, 7, 15), datetime.date(2026, 1, 15)):
        assert accrued_interest(bond, coupon_dt) == 0.0
        assert dirty_price(bond, coupon_dt, 0.06) == pytest.approx(100.0, abs=1e-12)
        assert clean_price(bond, coupon_dt, 0.06) == pytest.approx(100.0, abs=1e-12)

    # Hand calculation for month-end issue/maturity under default end_of_month=False:
    # Bond: 2026-04-30 to 2027-04-30, semi-annual (freq=2), 6% coupon, yield 6% (y/2 = 0.03), face 100.
    # Under default end_of_month=False: backward 6m coupon dates are [2026-10-30, 2027-04-30].
    # At issue 2026-04-30 (coupon date): w = days(2026-04-30, 2026-10-30) / days(2026-04-30, 2026-10-30) = 1.0.
    # Cash flows: 3.0 at k=1 (2026-10-30), 103.0 at k=2 (2027-04-30).
    # PV = 3.0 / 1.03 + 103.0 / 1.03^2 = (3.0*1.03 + 103.0) / 1.0609 = 106.09 / 1.0609 = 100.0.
    apr_bond = Bond(
        issue=datetime.date(2026, 4, 30),
        maturity=datetime.date(2027, 4, 30),
        coupon_rate=0.06,
        frequency=2,
        face_value=100.0,
        day_count_convention="30/360 US",
    )
    assert apr_bond.end_of_month is False
    assert dirty_price(apr_bond, datetime.date(2026, 4, 30), 0.06) == pytest.approx(100.0, abs=1e-12)


def test_accrued_interest_rules_and_bounds() -> None:
    """Verify accrued interest mid-period, on coupon dates, before next coupon, and in short first stub; e.g. 1.5."""
    # Given: 3-year semi-annual 6% bond issued 2025-01-15, settlement 2025-04-15, 30/360 US:
    # 2025-01-15 to 2025-04-15 = 90 days under 30/360 US -> 100 * 0.06 * (90/360) = 3.0 * (90/180) = 1.5.
    bond = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2028, 1, 15),
        coupon_rate=0.06,
        frequency=2,
        face_value=100.0,
        day_count_convention="30/360 US",
    )
    period_coupon = 100.0 * 0.06 / 2.0  # 3.0
    assert accrued_interest(bond, datetime.date(2025, 4, 15)) == pytest.approx(1.5, abs=1e-15)

    # Zero on coupon dates and maturity date; never exceeds one period coupon (3.0) just before coupon date.
    for dt in (
        datetime.date(2025, 1, 15),
        datetime.date(2025, 7, 15),
        datetime.date(2026, 1, 15),
        datetime.date(2028, 1, 15),
    ):
        assert accrued_interest(bond, dt) == 0.0

    # Day before 2025-07-15: 2025-01-15 to 2025-07-14 = 179 days -> 100 * 0.06 * (179/360) = 2.983333... < 3.0.
    acc_before = accrued_interest(bond, datetime.date(2025, 7, 14))
    assert acc_before == pytest.approx(100.0 * 0.06 * (179.0 / 360.0), abs=1e-15)
    assert 0.0 <= acc_before <= period_coupon

    # Short first stub (issued 2025-04-15, matures 2026-01-15, semi-annual 6%, 30/360 US):
    # Inside stub on 2025-05-15: accrue from issue 2025-04-15 (30 days) -> 3.0 * (30/180) = 0.5.
    stub_bond = Bond(
        issue=datetime.date(2025, 4, 15),
        maturity=datetime.date(2026, 1, 15),
        coupon_rate=0.06,
        frequency=2,
        face_value=100.0,
        day_count_convention="30/360 US",
    )
    assert accrued_interest(stub_bond, datetime.date(2025, 4, 15)) == 0.0
    assert accrued_interest(stub_bond, datetime.date(2025, 5, 15)) == pytest.approx(0.5, abs=1e-15)
    assert accrued_interest(stub_bond, datetime.date(2025, 7, 15)) == 0.0


def test_accrued_interest_actual_360_and_actual_365_bounds() -> None:
    """Verify ratio-based accrued interest under Actual/360 and Actual/365 Fixed matches hand calculation and never exceeds one period coupon."""
    # Hand calculation for 2025-07-15 -> 2026-01-15 (semi-annual 6%, face 100, period_coupon = 3.0):
    # Calendar days in period [2025-07-15, 2026-01-15):
    # Jul(31-15=16) + Aug(31) + Sep(30) + Oct(31) + Nov(30) + Dec(31) + Jan(15) = 184 days.
    # At settlement 2025-10-15: Jul(16) + Aug(31) + Sep(30) + Oct(15) = 92 days -> 3.0 * (92/184) = 1.5.
    # At settlement 2026-01-14 (day before coupon): 183 days -> 3.0 * (183/184) = 549/184 < 3.0.
    for conv in ("Actual/360", "Actual/365 Fixed"):
        bond = Bond(
            issue=datetime.date(2025, 7, 15),
            maturity=datetime.date(2028, 7, 15),
            coupon_rate=0.06,
            frequency=2,
            face_value=100.0,
            day_count_convention=conv,
        )
        period_coupon = 100.0 * 0.06 / 2.0  # 3.0
        assert accrued_interest(bond, datetime.date(2025, 10, 15)) == pytest.approx(1.5, abs=1e-15)

        expected_day_before = 3.0 * (183.0 / 184.0)
        acc_day_before = accrued_interest(bond, datetime.date(2026, 1, 14))
        assert acc_day_before == pytest.approx(expected_day_before, abs=1e-15)
        assert 0.0 <= acc_day_before <= period_coupon

        for offset_days in (0, 1, 30, 92, 150, 183):
            settle = bond.issue + datetime.timedelta(days=offset_days)
            acc = accrued_interest(bond, settle)
            assert 0.0 <= acc <= period_coupon
        assert accrued_interest(bond, datetime.date(2026, 1, 15)) == 0.0


def test_settlement_on_maturity_and_unadjusted_period_bounds() -> None:
    """Verify maturity settlement gives 0.0 dirty/accrued and business-day convention does not shift accrual/discount bounds."""
    coupon_bond = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2028, 1, 15),
        coupon_rate=0.06,
        frequency=2,
        face_value=100.0,
    )
    zcb = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2030, 1, 15),
        coupon_rate=0.0,
        frequency=1,
        face_value=100.0,
    )
    for b in (coupon_bond, zcb):
        assert accrued_interest(b, b.maturity) == 0.0
        assert dirty_price(b, b.maturity, 0.05) == 0.0
        assert clean_price(b, b.maturity, 0.05) == 0.0

    # Weekend maturity 2025-05-31 (Sat) with Modified Following vs Unadjusted:
    # Unadjusted accrual/discount bounds are identical (2024-11-30 to 2025-05-31 = 180 days under 30/360 US).
    # On 2025-02-28: 2024-11-30 to 2025-02-28 is 360*1 + 30*(2-11) + (28-30) = 88 days (Feb 28 only becomes 30
    # when the start date is also the last day of February), whereas from 2025-02-28 to 2025-05-31 the start
    # date IS the last day of February (d1 -> 30, d2 -> 30), so 30*3 + (30-30) = 90 days.
    # So accrued = 3.0 * 88/180 = 1.4666666666666667, and dirty = 103 / 1.025^(90/180).
    unadj = Bond(
        issue=datetime.date(2024, 11, 30),
        maturity=datetime.date(2025, 5, 31),
        coupon_rate=0.06,
        frequency=2,
        face_value=100.0,
        day_count_convention="30/360 US",
        business_day_convention="Unadjusted",
    )
    mod_foll = Bond(
        issue=datetime.date(2024, 11, 30),
        maturity=datetime.date(2025, 5, 31),
        coupon_rate=0.06,
        frequency=2,
        face_value=100.0,
        day_count_convention="30/360 US",
        business_day_convention="Modified Following",
    )
    settle = datetime.date(2025, 2, 28)
    assert accrued_interest(mod_foll, settle) == pytest.approx(3.0 * (88.0 / 180.0), abs=1e-15)
    assert dirty_price(mod_foll, settle, 0.05) == pytest.approx(dirty_price(unadj, settle, 0.05), abs=1e-15)


def test_dirty_price_between_coupons_independent_cross_check() -> None:
    """Cross-check dirty(settlement) == PV(prev_coupon) * (1 + y/f)^d via independent schedule sum."""
    # Bond: 3-year semi-annual 6% (2025-01-15 to 2028-01-15), face 100, 30/360 US, yield 5%.
    # Settlement = 2026-10-15 (between prev_coupon = 2026-07-15 and next_coupon = 2027-01-15).
    # Under 30/360 US: days(2026-07-15, 2026-10-15) = 90, days(2026-07-15, 2027-01-15) = 180 -> d = 90/180 = 0.5.
    # Independent PV at prev_coupon 2026-07-15 over remaining flows (2027-01-15: 3, 2027-07-15: 3, 2028-01-15: 103):
    # PV_prev = 3/1.025 + 3/1.025^2 + 103/1.025^3.
    # dirty(2026-10-15) must equal PV_prev * (1.025)^0.5.
    bond = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2028, 1, 15),
        coupon_rate=0.06,
        frequency=2,
        face_value=100.0,
        day_count_convention="30/360 US",
    )
    prev_coupon = datetime.date(2026, 7, 15)
    next_coupon = datetime.date(2027, 1, 15)
    settlement = datetime.date(2026, 10, 15)
    y = 0.05
    f = 2

    sched = generate_schedule(
        issue=bond.issue,
        maturity=bond.maturity,
        frequency=bond.frequency,
        face_value=bond.face_value,
        coupon_rate=bond.coupon_rate,
        day_count_convention=bond.day_count_convention,
    )
    remaining_after_prev = [c + p for dt, c, p in sched if dt > prev_coupon]
    pv_prev = sum(cf / ((1.0 + y / f) ** idx) for idx, cf in enumerate(remaining_after_prev, start=1))
    d = day_count(prev_coupon, settlement, bond.day_count_convention) / day_count(
        prev_coupon, next_coupon, bond.day_count_convention
    )
    independent_dirty = pv_prev * ((1.0 + y / f) ** d)

    assert dirty_price(bond, settlement, y) == pytest.approx(independent_dirty, rel=1e-13, abs=1e-13)

    # Also cross-check inside a short first stub:
    # issue = 2025-04-15 (prev_notional = 2025-01-15, first_coupon = 2025-07-15), settlement = 2025-05-15 (30 days in).
    # Stub cash flows: 1.5 on 2025-07-15 (at t=0.5 periods from issue), 103.0 on 2026-01-15 (at t=1.5 periods from issue).
    # PV_issue = 1.5 / 1.025^0.5 + 103.0 / 1.025^1.5; elapsed fraction d = 30/180 = 1/6.
    stub_bond = Bond(
        issue=datetime.date(2025, 4, 15),
        maturity=datetime.date(2026, 1, 15),
        coupon_rate=0.06,
        frequency=2,
        face_value=100.0,
        day_count_convention="30/360 US",
    )
    pv_issue = 1.5 / (1.025**0.5) + 103.0 / (1.025**1.5)
    independent_stub_dirty = pv_issue * (1.025 ** (30.0 / 180.0))
    assert dirty_price(stub_bond, datetime.date(2025, 5, 15), 0.05) == pytest.approx(
        independent_stub_dirty, rel=1e-13, abs=1e-13
    )


def test_price_strictly_decreases_as_yield_increases() -> None:
    """Verify dirty and clean prices strictly decrease as yield increases (including 0 and negative yields)."""
    bond = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2028, 1, 15),
        coupon_rate=0.06,
        frequency=2,
        face_value=100.0,
        day_count_convention="30/360 US",
    )
    zcb = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2030, 1, 15),
        coupon_rate=0.0,
        frequency=1,
        face_value=100.0,
    )
    yields = (-0.015, 0.0, 0.02, 0.05, 0.06, 0.12, 0.30)

    for settle in (datetime.date(2025, 1, 15), datetime.date(2025, 4, 15)):
        dirties = [dirty_price(bond, settle, y) for y in yields]
        cleans = [clean_price(bond, settle, y) for y in yields]
        assert all(earlier > later for earlier, later in zip(dirties, dirties[1:]))
        assert all(earlier > later for earlier, later in zip(cleans, cleans[1:]))

    zcb_prices = [dirty_price(zcb, datetime.date(2025, 1, 15), y) for y in yields]
    assert all(earlier > later for earlier, later in zip(zcb_prices, zcb_prices[1:]))


def test_pricer_and_bond_error_cases() -> None:
    """Verify invalid settlement dates, invalid yields (<= -f, NaN/inf), and invalid Bond fields raise clear errors."""
    bond = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2028, 1, 15),
        coupon_rate=0.06,
        frequency=2,
        face_value=100.0,
    )

    # Bond immutability check
    with pytest.raises(FrozenInstanceError):
        bond.coupon_rate = 0.08  # type: ignore[misc]

    # Settlement before issue or after maturity
    with pytest.raises(ValueError, match="before issue"):
        dirty_price(bond, datetime.date(2025, 1, 14), 0.05)
    with pytest.raises(ValueError, match="before issue"):
        accrued_interest(bond, datetime.date(2025, 1, 14))
    with pytest.raises(ValueError, match="after maturity"):
        dirty_price(bond, datetime.date(2028, 1, 16), 0.05)
    with pytest.raises(ValueError, match="after maturity"):
        clean_price(bond, datetime.date(2028, 1, 16), 0.05)

    # Invalid yields: <= -frequency and non-finite
    for bad_yield in (-2.0, -2.5, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            dirty_price(bond, datetime.date(2025, 4, 15), bad_yield)
        with pytest.raises(ValueError):
            clean_price(bond, datetime.date(2025, 4, 15), bad_yield)

    # Maturity date boundary: payment on maturity is excluded (0.0)
    assert accrued_interest(bond, bond.maturity) == 0.0
    assert dirty_price(bond, bond.maturity, 0.05) == 0.0
    assert clean_price(bond, bond.maturity, 0.05) == 0.0

    # Invalid Bond construction
    with pytest.raises(ValueError, match="frequency"):
        Bond(datetime.date(2025, 1, 15), datetime.date(2028, 1, 15), 0.05, 3)
    with pytest.raises(ValueError, match="face_value"):
        Bond(datetime.date(2025, 1, 15), datetime.date(2028, 1, 15), 0.05, 1, face_value=0.0)
    with pytest.raises(ValueError, match="face_value"):
        Bond(datetime.date(2025, 1, 15), datetime.date(2028, 1, 15), 0.05, 1, face_value=-50.0)
    with pytest.raises(ValueError, match="coupon_rate"):
        Bond(datetime.date(2025, 1, 15), datetime.date(2028, 1, 15), -0.01, 1)
    with pytest.raises(ValueError, match="strictly before"):
        Bond(datetime.date(2028, 1, 15), datetime.date(2028, 1, 15), 0.05, 1)
    with pytest.raises(ValueError, match="strictly before"):
        Bond(datetime.date(2029, 1, 15), datetime.date(2028, 1, 15), 0.05, 1)
