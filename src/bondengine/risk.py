"""Bond interest-rate risk measures (duration, convexity, DV01, yield elasticity)."""

from __future__ import annotations

from dataclasses import dataclass
import datetime
import math

from bondengine.bond import Bond
from bondengine.pricer import _validate_settlement, _validate_yield
from bondengine.solver import _cash_flow_terms


@dataclass(frozen=True)
class RiskMeasures:
    """Dirty-price risk metrics under periodic compounding; e.g. RiskMeasures(dirty_price=100.0, macaulay_duration=2.8, modified_duration=2.7, convexity=9.0, dv01=0.027, yield_elasticity=0.135)."""

    dirty_price: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float
    yield_elasticity: float


def risk_measures(bond: Bond, settlement: datetime.date, yield_: float) -> RiskMeasures:
    """Compute dirty-price risk measures under P(y) = sum CF * (1 + y/f)^(-t) where t is in coupon periods and f = bond.frequency; yield_elasticity = modified_duration * y = -(dP/P)/(dy/y) represents percentage price change per percentage yield change; e.g. risk_measures(zcb_5yr, date(2025, 1, 15), 0.05).macaulay_duration -> 5.0."""
    _validate_settlement(bond, settlement)
    if settlement == bond.maturity:
        raise ValueError("settlement on maturity has no remaining cash flows; risk measures are undefined")
    y = _validate_yield(yield_, bond.frequency)

    terms = _cash_flow_terms(bond, settlement)
    freq = bond.frequency
    base = 1.0 + y / freq

    price = 0.0
    weighted_time = 0.0
    conv_numer = 0.0
    for t, cash_flow in terms:
        pv = cash_flow / (base**t)
        price += pv
        weighted_time += (t / freq) * pv
        conv_numer += pv * t * (t + 1.0)

    if not math.isfinite(price) or price <= 0.0:
        raise ValueError(f"Computed dirty price ({price}) must be finite and positive for risk measures")

    macaulay_duration = weighted_time / price
    modified_duration = macaulay_duration / base
    convexity = conv_numer / (price * (freq * freq) * (base * base))
    dv01 = modified_duration * price * 0.0001
    yield_elasticity = modified_duration * y

    return RiskMeasures(
        dirty_price=price,
        macaulay_duration=macaulay_duration,
        modified_duration=modified_duration,
        convexity=convexity,
        dv01=dv01,
        yield_elasticity=yield_elasticity,
    )


def estimate_price_change(risk: RiskMeasures, delta_y: float) -> float:
    """Estimate dirty price change via second-order Taylor expansion: P * (-modified_duration * delta_y + 0.5 * convexity * delta_y^2); e.g. estimate_price_change(risk, 0.005)."""
    if not isinstance(risk, RiskMeasures):
        raise TypeError(f"risk must be RiskMeasures, got {type(risk).__name__}")
    if isinstance(delta_y, bool) or not isinstance(delta_y, (int, float)):
        raise TypeError(f"delta_y must be numeric, got {type(delta_y).__name__}")
    dy = float(delta_y)
    if not math.isfinite(dy):
        raise ValueError(f"delta_y must be finite, got {delta_y}")
    return risk.dirty_price * (-risk.modified_duration * dy + 0.5 * risk.convexity * (dy * dy))
