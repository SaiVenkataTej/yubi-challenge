"""Hand-calculated and finite-difference tests for risk.py."""

from __future__ import annotations

import datetime
import math
import pytest

from bondengine.bond import Bond
from bondengine.daycount import year_fraction
from bondengine.pricer import dirty_price
from bondengine.risk import RiskMeasures, estimate_price_change, risk_measures


def test_5yr_zero_coupon_annual_hand_calculated_risk() -> None:
    """Verify 5-year annual zero-coupon at 5% matches hand-derived Macaulay, modified, convexity, DV01, and elasticity."""
    # Hand calculation:
    # 5-year zero-coupon (2025-01-15 to 2030-01-15), annual (f=1), face 100, y = 0.05, settlement on issue.
    # P = 100 / 1.05^5 = 78.35261664684589.
    # Macaulay = 5.0 exactly.
    # Modified = 5 / 1.05 = 4.761904761904762.
    # Convexity = 5 * 6 / 1.05^2 = 30 / 1.1025 = 27.210884353741495.
    # DV01 = (5 / 1.05) * (100 / 1.05^5) * 0.0001.
    # Yield elasticity = (5 / 1.05) * 0.05 = 5 / 21.
    zcb = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2030, 1, 15),
        coupon_rate=0.0,
        frequency=1,
        face_value=100.0,
        day_count_convention="30/360 US",
    )
    risk = risk_measures(zcb, datetime.date(2025, 1, 15), 0.05)

    expected_price = 100.0 / (1.05**5)
    expected_mac = 5.0
    expected_mod = 5.0 / 1.05
    expected_conv = 30.0 / 1.1025
    expected_dv01 = expected_mod * expected_price * 0.0001
    expected_elast = expected_mod * 0.05

    assert isinstance(risk, RiskMeasures)
    assert risk.dirty_price == pytest.approx(expected_price, abs=1e-12)
    assert risk.macaulay_duration == pytest.approx(expected_mac, abs=1e-14)
    assert risk.modified_duration == pytest.approx(expected_mod, abs=1e-14)
    assert risk.convexity == pytest.approx(expected_conv, abs=1e-13)
    assert risk.dv01 == pytest.approx(expected_dv01, abs=1e-14)
    assert risk.yield_elasticity == pytest.approx(expected_elast, abs=1e-14)


def test_3yr_6pct_annual_bond_hand_calculated_risk() -> None:
    """Verify 3-year 6% annual bond at 5% matches hand-derived PVs, Macaulay (~2.8358), modified, convexity, and DV01."""
    # Hand calculation:
    # 3-year 6% annual (2025-01-15 to 2028-01-15), face 100, f=1, y=0.05, settlement on issue:
    # PV1 = 6 / 1.05 = 5.714285714285714
    # PV2 = 6 / 1.05^2 = 5.442176870748299
    # PV3 = 106 / 1.05^3 = 91.56678585291364
    # P = PV1 + PV2 + PV3 = 102.72324843794765
    # Macaulay = (1*PV1 + 2*PV2 + 3*PV3) / P = 291.2989970145232 / 102.72324843794765 = 2.8357650646917044 (~2.8358)
    # Modified = Macaulay / 1.05 = 2.7007286330397184
    # Convexity = (1*2*PV1 + 2*3*PV2 + 3*4*PV3) / (P * 1.05^2)
    # DV01 = Modified * P * 0.0001
    bond = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2028, 1, 15),
        coupon_rate=0.06,
        frequency=1,
        face_value=100.0,
        day_count_convention="30/360 US",
    )
    pv1 = 6.0 / 1.05
    pv2 = 6.0 / (1.05**2)
    pv3 = 106.0 / (1.05**3)
    p = pv1 + pv2 + pv3
    mac = (1.0 * pv1 + 2.0 * pv2 + 3.0 * pv3) / p
    mod = mac / 1.05
    conv = (1.0 * 2.0 * pv1 + 2.0 * 3.0 * pv2 + 3.0 * 4.0 * pv3) / (p * (1.05**2))
    dv01 = mod * p * 0.0001

    risk = risk_measures(bond, datetime.date(2025, 1, 15), 0.05)
    assert risk.dirty_price == pytest.approx(p, abs=1e-12)
    assert risk.macaulay_duration == pytest.approx(2.8358, abs=1e-4)
    assert risk.macaulay_duration == pytest.approx(mac, abs=1e-13)
    assert risk.modified_duration == pytest.approx(mod, abs=1e-13)
    assert risk.convexity == pytest.approx(conv, abs=1e-12)
    assert risk.dv01 == pytest.approx(dv01, abs=1e-14)
    assert risk.yield_elasticity == pytest.approx(mod * 0.05, abs=1e-14)


@pytest.mark.parametrize(
    ("bond", "settlement", "y"),
    [
        # 3-year 6% annual on issue
        (
            Bond(datetime.date(2025, 1, 15), datetime.date(2028, 1, 15), 0.06, 1, 100.0, "30/360 US"),
            datetime.date(2025, 1, 15),
            0.05,
        ),
        # 3-year 6% semi-annual settled between coupon dates (2026-10-15)
        (
            Bond(datetime.date(2025, 1, 15), datetime.date(2028, 1, 15), 0.06, 2, 100.0, "30/360 US"),
            datetime.date(2026, 10, 15),
            0.05,
        ),
        # 3-year 6% semi-annual between coupon dates at negative yield
        (
            Bond(datetime.date(2025, 1, 15), datetime.date(2028, 1, 15), 0.06, 2, 100.0, "30/360 US"),
            datetime.date(2026, 10, 15),
            -0.01,
        ),
    ],
)
def test_finite_difference_cross_checks_via_dirty_price_only(
    bond: Bond,
    settlement: datetime.date,
    y: float,
) -> None:
    """Cross-check modified_duration, convexity, and DV01 against independent central differences of dirty_price."""
    risk = risk_measures(bond, settlement, y)
    p0 = dirty_price(bond, settlement, y)

    # Independent central difference for modified duration: -(P(y+h) - P(y-h)) / (2*h*P(y)), h = 1e-5.
    h_dur = 1e-5
    fd_mod = -(dirty_price(bond, settlement, y + h_dur) - dirty_price(bond, settlement, y - h_dur)) / (2.0 * h_dur * p0)
    assert risk.modified_duration == pytest.approx(fd_mod, abs=1e-7)

    # Independent central difference for convexity: (P(y+h) + P(y-h) - 2*P(y)) / (h^2 * P(y)), h = 1e-4.
    h_conv = 1e-4
    fd_conv = (
        dirty_price(bond, settlement, y + h_conv) + dirty_price(bond, settlement, y - h_conv) - 2.0 * p0
    ) / ((h_conv**2) * p0)
    assert risk.convexity == pytest.approx(fd_conv, abs=1e-5)

    # Independent central difference for 1 bp move: -(P(y + 1bp) - P(y - 1bp)) / 2.
    bp = 0.0001
    fd_dv01 = -(dirty_price(bond, settlement, y + bp) - dirty_price(bond, settlement, y - bp)) / 2.0
    assert risk.dv01 == pytest.approx(fd_dv01, abs=1e-7)


def test_estimate_price_change_second_order_beats_first_order() -> None:
    """Verify second-order Taylor estimate with convexity is more accurate than duration-only for delta_y = +/- 0.005."""
    bond = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2035, 1, 15),
        coupon_rate=0.05,
        frequency=2,
        face_value=100.0,
        day_count_convention="30/360 US",
    )
    settle = datetime.date(2026, 10, 15)
    y = 0.06
    risk = risk_measures(bond, settle, y)
    p0 = dirty_price(bond, settle, y)

    for delta_y in (-0.005, 0.005):
        actual_change = dirty_price(bond, settle, y + delta_y) - p0
        first_order_only = -risk.dirty_price * risk.modified_duration * delta_y
        second_order = estimate_price_change(risk, delta_y)
        assert abs(second_order - actual_change) < abs(first_order_only - actual_change)


def test_plain_bond_duration_convexity_and_coupon_ordering() -> None:
    """Verify convexity > 0, macaulay <= years to maturity, and modified duration decreases as coupon rate rises."""
    issue = datetime.date(2025, 1, 15)
    maturity = datetime.date(2035, 1, 15)
    settle = datetime.date(2026, 4, 15)
    y = 0.05

    coupon_rates = (0.0, 0.02, 0.06, 0.10)
    mod_durations: list[float] = []
    years_left = year_fraction(settle, maturity, "30/360 US")

    for rate in coupon_rates:
        bond = Bond(issue, maturity, rate, frequency=2, face_value=100.0, day_count_convention="30/360 US")
        r = risk_measures(bond, settle, y)
        assert r.convexity > 0.0
        assert r.macaulay_duration <= years_left + 1e-12
        mod_durations.append(r.modified_duration)

    assert all(earlier > later for earlier, later in zip(mod_durations, mod_durations[1:]))


def test_risk_error_cases() -> None:
    """Verify clear errors on maturity/before-issue/after-maturity settlements, invalid yields, and invalid estimate inputs."""
    bond = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2028, 1, 15),
        coupon_rate=0.06,
        frequency=2,
        face_value=100.0,
    )

    with pytest.raises(ValueError, match="maturity"):
        risk_measures(bond, bond.maturity, 0.05)
    with pytest.raises(ValueError, match="before issue"):
        risk_measures(bond, datetime.date(2025, 1, 14), 0.05)
    with pytest.raises(ValueError, match="after maturity"):
        risk_measures(bond, datetime.date(2028, 1, 16), 0.05)

    for bad_y in (-2.0, -2.5, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            risk_measures(bond, datetime.date(2025, 4, 15), bad_y)

    valid_risk = risk_measures(bond, datetime.date(2025, 4, 15), 0.05)
    with pytest.raises(ValueError):
        estimate_price_change(valid_risk, math.nan)
    with pytest.raises(TypeError):
        estimate_price_change("not_risk", 0.001)  # type: ignore[arg-type]
