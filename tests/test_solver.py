"""Hand-calculated and property-based tests for solver.py."""

from __future__ import annotations

import datetime
import math
import sys
from hypothesis import assume, given, settings, strategies as st
import pytest

from bondengine.bond import Bond
from bondengine.daycount import SUPPORTED_CONVENTIONS, day_count
from bondengine.pricer import clean_price, dirty_price
from bondengine.schedule import SUPPORTED_FREQUENCIES, coupon_period_bounds
from bondengine.solver import YieldResult, yield_from_price


def test_3yr_6pct_annual_bond_exact_yield() -> None:
    """Verify hand-calculated 3-year 6% annual dirty price gives yield 0.05; e.g. 102.72324843794765 -> 0.05."""
    # Hand calculation:
    # 3-year annual 6% bond (2025-01-15 to 2028-01-15), face 100, yield 5%.
    # dirty_price = 6/1.05 + 6/1.05^2 + 106/1.05^3 = 102.72324843794765.
    bond = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2028, 1, 15),
        coupon_rate=0.06,
        frequency=1,
        face_value=100.0,
        day_count_convention="30/360 US",
    )
    hand_price = 6.0 / 1.05 + 6.0 / (1.05**2) + 106.0 / (1.05**3)
    res = yield_from_price(bond, datetime.date(2025, 1, 15), hand_price)
    assert isinstance(res, YieldResult)
    assert res.method == "newton"
    assert res.iterations >= 1
    assert res.yield_ == pytest.approx(0.05, abs=1e-12)
    assert dirty_price(bond, datetime.date(2025, 1, 15), res.yield_) == pytest.approx(hand_price, abs=1e-12)


def test_5yr_zero_coupon_annual_exact_yield() -> None:
    """Verify 5-year zero-coupon annual price 100 / 1.05^5 gives yield 0.05; e.g. 78.3526166... -> 0.05."""
    # Hand calculation:
    # 5-year zero-coupon (2025-01-15 to 2030-01-15), face 100, frequency 1, yield 5%.
    # price = 100 / 1.05^5 = 78.35261664684589.
    zcb = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2030, 1, 15),
        coupon_rate=0.0,
        frequency=1,
        face_value=100.0,
        day_count_convention="30/360 US",
    )
    hand_price = 100.0 / (1.05**5)
    res = yield_from_price(zcb, datetime.date(2025, 1, 15), hand_price)
    assert res.yield_ == pytest.approx(0.05, abs=1e-12)
    assert dirty_price(zcb, datetime.date(2025, 1, 15), res.yield_) == pytest.approx(hand_price, abs=1e-12)


@pytest.mark.parametrize("y", (-0.01, 0.0, 0.02, 0.05, 0.10, 0.30))
def test_round_trip_yield_across_bond_types_and_maturities(y: float) -> None:
    """Verify yield_from_price(dirty/clean_price(y)) recovers y within 1e-10 across varied bonds."""
    # Semi-annual bond settled on coupon date and between coupon dates
    semi = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2028, 1, 15),
        coupon_rate=0.06,
        frequency=2,
        face_value=100.0,
        day_count_convention="30/360 US",
    )
    # Zero-coupon bond
    zcb = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2030, 1, 15),
        coupon_rate=0.0,
        frequency=1,
        face_value=100.0,
        day_count_convention="Actual/365 Fixed",
    )
    # 30-year semi-annual bond
    long_30yr = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2055, 1, 15),
        coupon_rate=0.045,
        frequency=2,
        face_value=100.0,
        day_count_convention="Actual/Actual ISDA",
    )
    # Short first stub bond
    stub = Bond(
        issue=datetime.date(2025, 4, 15),
        maturity=datetime.date(2026, 1, 15),
        coupon_rate=0.06,
        frequency=2,
        face_value=100.0,
        day_count_convention="30/360 US",
    )
    # Bond settled just 4 days before maturity
    near_maturity = Bond(
        issue=datetime.date(2020, 1, 15),
        maturity=datetime.date(2025, 1, 15),
        coupon_rate=0.05,
        frequency=2,
        face_value=100.0,
        day_count_convention="Actual/365 Fixed",
    )

    cases = (
        (semi, datetime.date(2025, 1, 15)),
        (semi, datetime.date(2025, 4, 15)),
        (zcb, datetime.date(2025, 1, 15)),
        (zcb, datetime.date(2027, 6, 10)),
        (long_30yr, datetime.date(2025, 1, 15)),
        (long_30yr, datetime.date(2025, 10, 20)),
        (stub, datetime.date(2025, 5, 15)),
        (near_maturity, datetime.date(2025, 1, 11)),
    )
    for bond, settle in cases:
        p_dirty = dirty_price(bond, settle, y)
        res_dirty = yield_from_price(bond, settle, p_dirty, price_type="dirty")
        assert abs(res_dirty.yield_ - y) <= 1e-10
        assert abs(dirty_price(bond, settle, res_dirty.yield_) - p_dirty) <= 1e-12

        p_clean = clean_price(bond, settle, y)
        if p_clean > 0.0:
            res_clean = yield_from_price(bond, settle, p_clean, price_type="clean")
            assert abs(res_clean.yield_ - y) <= 1e-10
            assert abs(clean_price(bond, settle, res_clean.yield_) - p_clean) <= 1e-12


def test_newton_divergence_triggers_brent_fallback() -> None:
    """Verify cases where Newton alone fails or diverges still converge accurately via Brent fallback."""
    # Case 1: 30-year zero-coupon at very high yield (y = 5.0 = 500%).
    # P(y) = 100 / (1 + y)^30; starting from default 0.05, Newton takes tiny ~(1+y)/30 steps and cannot finish in 30 steps.
    long_zcb = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2055, 1, 15),
        coupon_rate=0.0,
        frequency=1,
        face_value=100.0,
        day_count_convention="30/360 US",
    )
    target_y = 5.0
    # Hand calculation: 100 / (1 + 5.0)^30 = 100 / 6^30
    target_price = 100.0 / (6.0**30)
    res_high_y = yield_from_price(long_zcb, datetime.date(2025, 1, 15), target_price)
    assert res_high_y.method == "brent"
    assert abs(res_high_y.yield_ - target_y) <= 1e-10
    assert abs(dirty_price(long_zcb, datetime.date(2025, 1, 15), res_high_y.yield_) - target_price) <= 1e-12

    # Case 2: High initial_guess (y0 = 3.0) on a 30-year coupon bond priced near par (y = 0.06).
    # In the flat tail at y0=3.0, Newton's tangent overshoots below -frequency on step 1 and falls back to Brent.
    long_coupon = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2055, 1, 15),
        coupon_rate=0.06,
        frequency=2,
        face_value=100.0,
        day_count_convention="30/360 US",
    )
    res_overshoot = yield_from_price(long_coupon, datetime.date(2025, 1, 15), 100.0, initial_guess=3.0)
    assert res_overshoot.method == "brent"
    assert abs(res_overshoot.yield_ - 0.06) <= 1e-10


@settings(max_examples=100, deadline=None, derandomize=True)
@given(
    issue_offset_days=st.integers(min_value=0, max_value=3650),
    term_days=st.integers(min_value=10, max_value=35 * 365),
    settle_frac=st.floats(min_value=0.0, max_value=0.98, allow_nan=False, allow_infinity=False),
    coupon_rate=st.one_of(st.just(0.0), st.floats(min_value=0.005, max_value=0.15, allow_nan=False, allow_infinity=False)),
    frequency=st.sampled_from(SUPPORTED_FREQUENCIES),
    face_value=st.floats(min_value=10.0, max_value=1e7, allow_nan=False, allow_infinity=False),
    day_count_conv=st.sampled_from(SUPPORTED_CONVENTIONS),
    y=st.floats(min_value=-0.02, max_value=0.5, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_round_trip_yield_from_dirty_price(
    issue_offset_days: int,
    term_days: int,
    settle_frac: float,
    coupon_rate: float,
    frequency: int,
    face_value: float,
    day_count_conv: str,
    y: float,
) -> None:
    """Verify yield_from_price(dirty_price(y)) == y within 1e-10 across random valid bonds and yields in [-0.02, 0.5]."""
    issue = datetime.date(2020, 1, 1) + datetime.timedelta(days=issue_offset_days)
    maturity = issue + datetime.timedelta(days=term_days)
    settle_days = int(settle_frac * (term_days - 1))
    settlement = issue + datetime.timedelta(days=settle_days)

    bond = Bond(
        issue=issue,
        maturity=maturity,
        coupon_rate=coupon_rate,
        frequency=frequency,
        face_value=face_value,
        day_count_convention=day_count_conv,
    )
    _, period_start, next_coupon = coupon_period_bounds(
        issue=bond.issue,
        maturity=bond.maturity,
        frequency=bond.frequency,
        settlement=settlement,
        end_of_month=bond.end_of_month,
    )
    assume(next_coupon is not None)
    # Exclude degenerate 30/360 30th-to-31st boundary right before maturity where w == 0 makes price constant in y.
    assume(day_count(settlement, next_coupon, bond.day_count_convention) > 0)

    target_dirty = dirty_price(bond, settlement, y)
    assume(target_dirty > 0.0 and math.isfinite(target_dirty))

    res = yield_from_price(bond, settlement, target_dirty, price_type="dirty")
    assert abs(res.yield_ - y) <= 1e-10
    # One IEEE-754 float64 step at 12,042 is ~1.8e-12, so a fixed 1e-12 bound cannot hold for large faces.
    tol_eff = max(1e-12, 16.0 * sys.float_info.epsilon * target_dirty)
    assert abs(dirty_price(bond, settlement, res.yield_) - target_dirty) <= tol_eff


def test_solver_error_cases() -> None:
    """Verify clear ValueError/TypeError for invalid prices, price_type, maturity settlement, unreachable prices, and non-convergence."""
    bond = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2028, 1, 15),
        coupon_rate=0.06,
        frequency=2,
        face_value=100.0,
        day_count_convention="30/360 US",
    )

    # Target price <= 0 or non-finite
    for bad_price in (0.0, -10.0, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            yield_from_price(bond, datetime.date(2025, 4, 15), bad_price, price_type="dirty")
        with pytest.raises(ValueError):
            yield_from_price(bond, datetime.date(2025, 4, 15), bad_price, price_type="clean")

    # Invalid price_type
    for bad_type in ("mid", "", "DIRTY", "dirty "):
        with pytest.raises(ValueError, match="price_type"):
            yield_from_price(bond, datetime.date(2025, 4, 15), 100.0, price_type=bad_type)

    # Settlement on maturity (no remaining cash flows), before issue, or after maturity
    with pytest.raises(ValueError, match="no remaining cash flows"):
        yield_from_price(bond, bond.maturity, 100.0)
    with pytest.raises(ValueError, match="before issue"):
        yield_from_price(bond, datetime.date(2025, 1, 14), 100.0)
    with pytest.raises(ValueError, match="after maturity"):
        yield_from_price(bond, datetime.date(2028, 1, 16), 100.0)

    # Unreachable high price on a 1-day-to-maturity bond (even as y -> -frequency, price < 110 < 1e6)
    short_bond = Bond(
        issue=datetime.date(2025, 1, 10),
        maturity=datetime.date(2025, 1, 15),
        coupon_rate=0.05,
        frequency=1,
        face_value=100.0,
        day_count_convention="Actual/365 Fixed",
    )
    with pytest.raises(ValueError, match="cannot be achieved"):
        yield_from_price(short_bond, datetime.date(2025, 1, 14), 1e6)

    # Unreachable low price when w == 0 on 30th before 31st coupon date under 30/360 US:
    # 2025-03-30 to 2025-03-31 has 0 days under 30/360 US -> next coupon CF_1 = 3.0 has exponent 0, so P(y) > 3.0 for all y.
    bond_31 = Bond(
        issue=datetime.date(2024, 3, 31),
        maturity=datetime.date(2026, 3, 31),
        coupon_rate=0.06,
        frequency=2,
        face_value=100.0,
        day_count_convention="30/360 US",
    )
    with pytest.raises(ValueError, match="minimum achievable price"):
        yield_from_price(bond_31, datetime.date(2025, 3, 30), 2.0)

    # Zero remaining period fraction in final period makes price constant in y (not identifiable)
    with pytest.raises(ValueError, match="constant with respect to yield"):
        yield_from_price(bond_31, datetime.date(2026, 3, 30), 103.0)

    # Non-convergence when iteration budget is insufficient for Brent fallback
    long_zcb = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2055, 1, 15),
        coupon_rate=0.0,
        frequency=1,
        face_value=100.0,
    )
    with pytest.raises(ValueError, match="did not converge"):
        yield_from_price(long_zcb, datetime.date(2025, 1, 15), 100.0 / (6.0**30), max_iter=5)


@pytest.mark.parametrize("face_value", (1_000.0, 10_000.0, 1_000_000.0, 10_000_000.0))
def test_large_face_value_round_trip(face_value: float) -> None:
    """Verify dirty and clean price-mode round trips recover yield within 1e-10 for face values up to 10,000,000; e.g. 1e7 par/zcb."""
    y = 0.05

    # Hand calculation Case 1: 3-year semi-annual 6% bond (2025-01-15 to 2028-01-15, 30/360 US)
    # settled mid-period at 2025-04-15 (90/180 = 0.5 period elapsed, w = 0.5 remaining).
    # Per-period coupon C = 0.03 * face, accrued = 0.5 * C = 0.015 * face.
    # Remaining 6 coupon dates have exponents t = 0.5, 1.5, 2.5, 3.5, 4.5, 5.5 at r = y/2 = 0.025.
    semi = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2028, 1, 15),
        coupon_rate=0.06,
        frequency=2,
        face_value=face_value,
        day_count_convention="30/360 US",
    )
    settle_semi = datetime.date(2025, 4, 15)
    coupon_cf = 0.03 * face_value
    accrued = 0.5 * coupon_cf
    r = y / 2.0
    hand_semi_dirty = sum(coupon_cf / ((1.0 + r) ** (k - 0.5)) for k in range(1, 6)) + (face_value + coupon_cf) / ((1.0 + r) ** 5.5)
    hand_semi_clean = hand_semi_dirty - accrued

    res_semi_dirty = yield_from_price(semi, settle_semi, hand_semi_dirty, price_type="dirty")
    assert abs(res_semi_dirty.yield_ - y) <= 1e-10
    res_semi_clean = yield_from_price(semi, settle_semi, hand_semi_clean, price_type="clean")
    assert abs(res_semi_clean.yield_ - y) <= 1e-10

    # Hand calculation Case 2: 5-year zero-coupon annual bond (2025-01-01 to 2030-01-01, Actual/365 Fixed)
    # settled at 2026-07-01: 2026 is non-leap (365 days), 2026-07-01 to 2027-01-01 = 31+31+30+31+30+31 = 184 days,
    # plus 3 full periods (2027..2030) => t = 3 + 184/365. Accrued = 0, so dirty == clean = face / (1 + y)^t.
    zcb = Bond(
        issue=datetime.date(2025, 1, 1),
        maturity=datetime.date(2030, 1, 1),
        coupon_rate=0.0,
        frequency=1,
        face_value=face_value,
        day_count_convention="Actual/365 Fixed",
    )
    settle_zcb = datetime.date(2026, 7, 1)
    t_zcb = 3.0 + 184.0 / 365.0
    hand_zcb_price = face_value / ((1.0 + y) ** t_zcb)

    res_zcb_dirty = yield_from_price(zcb, settle_zcb, hand_zcb_price, price_type="dirty")
    assert abs(res_zcb_dirty.yield_ - y) <= 1e-10
    res_zcb_clean = yield_from_price(zcb, settle_zcb, hand_zcb_price, price_type="clean")
    assert abs(res_zcb_clean.yield_ - y) <= 1e-10
