"""Yield-to-maturity root finder using Newton's method with Brent bracketed fallback."""

from __future__ import annotations

from dataclasses import dataclass
import datetime
import math
import sys

from bondengine.bond import Bond
from bondengine.daycount import day_count
from bondengine.pricer import accrued_interest, dirty_price
from bondengine.schedule import coupon_period_bounds, generate_coupon_dates, generate_schedule

_EPS: float = sys.float_info.epsilon
_VALID_PRICE_TYPES: frozenset[str] = frozenset({"dirty", "clean"})


@dataclass(frozen=True)
class YieldResult:
    """Result of solving yield-to-maturity from price; e.g. YieldResult(yield_=0.05, method='newton', iterations=4)."""

    yield_: float
    method: str
    iterations: int


def _validate_solver_inputs(
    bond: Bond,
    settlement: datetime.date,
    price: float,
    price_type: str,
    price_tol: float,
    max_iter: int,
) -> float:
    """Validate bond, settlement (< maturity), finite positive price, and price_type; e.g. _validate_solver_inputs(bond, date(2025, 1, 15), 100.0, 'dirty', 1e-12, 200) -> 100.0."""
    if not isinstance(bond, Bond):
        raise TypeError(f"bond must be Bond, got {type(bond).__name__}")
    if isinstance(settlement, datetime.datetime) or not isinstance(settlement, datetime.date):
        raise TypeError(f"settlement must be datetime.date (not datetime), got {type(settlement).__name__}")
    if settlement < bond.issue:
        raise ValueError(f"settlement ({settlement.isoformat()}) cannot be before issue ({bond.issue.isoformat()})")
    if settlement > bond.maturity:
        raise ValueError(f"settlement ({settlement.isoformat()}) cannot be after maturity ({bond.maturity.isoformat()})")
    if settlement == bond.maturity:
        raise ValueError("settlement on maturity has no remaining cash flows; yield is undefined")

    if not isinstance(price_type, str):
        raise TypeError(f"price_type must be str, got {type(price_type).__name__}")
    if price_type not in _VALID_PRICE_TYPES:
        raise ValueError(f"price_type must be 'dirty' or 'clean', got {price_type!r}")

    if isinstance(price, bool) or not isinstance(price, (int, float)):
        raise TypeError(f"price must be numeric, got {type(price).__name__}")
    target = float(price)
    if not math.isfinite(target) or target <= 0.0:
        raise ValueError(f"target price must be finite and > 0, got {price}")

    if isinstance(price_tol, bool) or not isinstance(price_tol, (int, float)) or price_tol <= 0.0:
        raise ValueError(f"price_tol must be > 0, got {price_tol}")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError(f"max_iter must be a positive int, got {max_iter}")

    return target


def _cash_flow_terms(bond: Bond, settlement: datetime.date) -> list[tuple[float, float]]:
    """Precompute (period_exponent, cash_flow_amount) pairs strictly after settlement matching dirty_price; e.g. _cash_flow_terms(bond, date(2025, 1, 15))."""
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
        raise ValueError("No remaining cash flows after settlement; yield is undefined")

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
    return [
        (w + period_index_by_date[unadj_dt] - 1, amount)
        for unadj_dt, amount in cash_flows
        if unadj_dt > settlement
    ]


def _eval_price_and_deriv(
    terms: list[tuple[float, float]],
    frequency: int,
    y: float,
) -> tuple[float, float]:
    """Evaluate dirty price and dP/dy from precomputed (exponent, amount) terms; e.g. _eval_price_and_deriv([(1.0, 105.0)], 1, 0.05)."""
    base = 1.0 + y / frequency
    if base <= 0.0:
        raise ValueError(f"yield_ ({y}) must be > -{frequency}")
    pv = 0.0
    dpv_dy = 0.0
    for exp, amount in terms:
        discounted = amount / (base**exp)
        pv += discounted
        dpv_dy -= (exp * discounted) / (frequency * base)
    return pv, dpv_dy


def _eval_price_safe(terms: list[tuple[float, float]], frequency: int, y: float) -> float:
    """Evaluate dirty price at y, returning +inf on overflow near -frequency and 0.0 if large y overflows discounting; e.g. _eval_price_safe([(1.0, 105.0)], 1, 0.05)."""
    base = 1.0 + y / frequency
    if base <= 0.0:
        raise ValueError(f"yield_ ({y}) must be > -{frequency}")
    pv = 0.0
    for exp, amount in terms:
        if exp == 0.0:
            pv += amount
            continue
        try:
            factor = base**exp
        except OverflowError:
            factor = math.inf if base > 1.0 else 0.0
        if factor == 0.0:
            return math.inf
        pv += amount / factor
    return pv


def _find_bracket(
    terms: list[tuple[float, float]],
    frequency: int,
    target_dirty: float,
) -> tuple[float, float, float, float]:
    """Find [low, high] with low > -frequency such that P(low) >= target_dirty >= P(high) and finite residuals; e.g. _find_bracket([(1.0, 105.0)], 1, 100.0)."""
    if all(exp == 0.0 for exp, _ in terms):
        const_price = sum(amount for _, amount in terms)
        raise ValueError(
            f"Bond price ({const_price}) is constant with respect to yield on a zero-fraction final period; "
            f"cannot solve yield for target {target_dirty}"
        )

    # Find finite lower bound just above -frequency where P(low) >= target_dirty.
    eps = 1e-6 * frequency
    low = -frequency + eps
    p_low = _eval_price_safe(terms, frequency, low)
    if not math.isfinite(p_low):
        # Step eps up toward 0 until P(low) is finite (handles very long bonds where base**(-N) overflows float64).
        while not math.isfinite(p_low) and eps < 0.99 * frequency:
            eps = min(eps * 10.0, 0.99 * frequency)
            low = -frequency + eps
            p_low = _eval_price_safe(terms, frequency, low)
    while p_low < target_dirty and eps > 1e-14 * frequency:
        eps *= 0.01
        candidate = -frequency + eps
        if candidate <= -frequency:
            break
        p_cand = _eval_price_safe(terms, frequency, candidate)
        if not math.isfinite(p_cand):
            break
        low = candidate
        p_low = p_cand

    if not math.isfinite(p_low) or p_low < target_dirty:
        raise ValueError(
            f"Target dirty price {target_dirty} cannot be achieved by any representable yield > -{frequency}"
        )

    # Widen upper bound automatically until P(high) <= target_dirty.
    high = 1.0
    p_high = _eval_price_safe(terms, frequency, high)
    max_upper = 1e9
    while p_high > target_dirty and high < max_upper:
        high *= 2.0
        p_high = _eval_price_safe(terms, frequency, high)

    if p_high > target_dirty:
        raise ValueError(
            f"Target dirty price {target_dirty} is below minimum achievable price ({p_high}) up to yield {high}"
        )

    return low, high, p_low - target_dirty, p_high - target_dirty


def _newton_solve(
    terms: list[tuple[float, float]],
    frequency: int,
    target_dirty: float,
    low: float,
    high: float,
    initial_y: float,
    price_tol: float,
    max_newton_iter: int,
) -> tuple[float | None, int]:
    """Run Newton's method inside (low, high); return (yield_ or None if fallback needed, iterations); e.g. _newton_solve(terms, 1, 100.0, -0.99, 1.0, 0.05, 1e-12, 30)."""
    y = initial_y
    prev_abs_err = math.inf
    increases = 0
    for iteration in range(1, max_newton_iter + 1):
        try:
            pv, deriv = _eval_price_and_deriv(terms, frequency, y)
        except (OverflowError, ValueError):
            return None, iteration
        if not (math.isfinite(pv) and math.isfinite(deriv)):
            return None, iteration

        err = pv - target_dirty
        abs_err = abs(err)
        if abs_err <= price_tol:
            if abs(deriv) > 0.0 and abs(err / deriv) <= 1e-12:
                return y, iteration
            if iteration == max_newton_iter:
                return None, iteration

        if abs(deriv) <= 1e-15:
            return None, iteration
        if iteration > 1 and abs_err > prev_abs_err * (1.0 + 1e-12):
            increases += 1
            if increases >= 3:
                return None, iteration
        else:
            increases = 0

        y_next = y - err / deriv
        if not math.isfinite(y_next) or y_next <= low or y_next >= high:
            return None, iteration

        if abs(y_next - y) <= 1e-14 * (1.0 + abs(y)) and abs_err <= price_tol:
            return y_next, iteration

        prev_abs_err = abs_err
        y = y_next

    return None, max_newton_iter


def _brent_solve(
    terms: list[tuple[float, float]],
    frequency: int,
    target_dirty: float,
    low: float,
    high: float,
    f_low: float,
    f_high: float,
    price_tol: float,
    max_iter: int,
) -> tuple[float, int]:
    """Run Brent-Dekker bracketed root finder on [low, high]; raises ValueError if non-convergent; e.g. _brent_solve(terms, 1, 100.0, -0.99, 1.0, 99.0, -50.0, 1e-12, 200)."""
    if abs(f_low) <= price_tol and abs(high - low) <= 1e-12:
        return low, 0
    if abs(f_high) <= price_tol and abs(high - low) <= 1e-12:
        return high, 0

    a, b, c = low, high, low
    fa, fb, fc = f_low, f_high, f_low
    d = b - a
    e = d
    yield_tol = 1e-12

    for iteration in range(1, max_iter + 1):
        if (fb > 0.0 and fc > 0.0) or (fb < 0.0 and fc < 0.0):
            c = a
            fc = fa
            d = b - a
            e = d
        if abs(fc) < abs(fb):
            a = b
            b = c
            c = a
            fa = fb
            fb = fc
            fc = fa

        tol_act = 2.0 * _EPS * abs(b) + _EPS
        m = 0.5 * (c - b)

        if abs(fb) <= price_tol and (abs(m) <= yield_tol or abs(m) <= tol_act):
            return b, iteration
        if abs(m) <= tol_act:
            if abs(fb) <= price_tol:
                return b, iteration
            raise ValueError(f"Brent fallback reached machine bracket limit without meeting price tolerance ({abs(fb):.3e})")

        if abs(e) >= tol_act and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = 2.0 * m * s
                q = 1.0 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * m * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            p = abs(p)
            min1 = 3.0 * m * q - abs(tol_act * q)
            min2 = abs(e * q)
            if 2.0 * p < (min1 if min1 < min2 else min2):
                e = d
                d = p / q
            else:
                d = m
                e = d
        else:
            d = m
            e = d

        a = b
        fa = fb
        if abs(d) > tol_act:
            b += d
        else:
            b += math.copysign(tol_act, m)
        fb = _eval_price_safe(terms, frequency, b) - target_dirty
        if fb == 0.0:
            return b, iteration

    raise ValueError(f"Yield solver did not converge within {max_iter} Brent iterations (residual {abs(fb):.3e})")


def yield_from_price(
    bond: Bond,
    settlement: datetime.date,
    price: float,
    price_type: str = "dirty",
    initial_guess: float | None = None,
    price_tol: float = 1e-12,
    max_iter: int = 200,
) -> YieldResult:
    """Solve periodic yield where dirty_price(bond, settlement, yield_) matches target_dirty within tol_eff = max(price_tol, 16 * sys.float_info.epsilon * target_dirty), where price_tol acts as a minimum absolute price tolerance scaled up for large face values whose float64 ULP exceeds 1e-12 (adding accrued_interest when price_type=='clean'). Uses Newton's method first with Brent's bracketed fallback: Newton converges quadratically near the root, while Brent guarantees convergence when Newton overshoots below -frequency, diverges on flat high-yield tails, crawls slowly on steep convex curves, or hits a near-zero derivative; e.g. yield_from_price(bond_3yr_6pct, date(2025, 1, 15), 102.72324843794765).yield_ -> 0.05."""
    target_input = _validate_solver_inputs(bond, settlement, price, price_type, price_tol, max_iter)
    target_dirty = target_input + accrued_interest(bond, settlement) if price_type == "clean" else target_input
    tol_eff = max(price_tol, 16.0 * _EPS * target_dirty)

    terms = _cash_flow_terms(bond, settlement)
    low, high, f_low, f_high = _find_bracket(terms, bond.frequency, target_dirty)

    if initial_guess is not None:
        if isinstance(initial_guess, bool) or not isinstance(initial_guess, (int, float)) or not math.isfinite(initial_guess):
            raise ValueError(f"initial_guess must be finite numeric, got {initial_guess}")
        start_y = float(initial_guess)
    else:
        default_y = bond.coupon_rate if bond.coupon_rate > 0.0 else 0.05
        start_y = min(max(default_y, 0.5 * (low + max(low, -0.5 * bond.frequency))), 0.5 * high)

    max_newton_iter = min(30, max_iter)
    newton_y, newton_iters = _newton_solve(
        terms=terms,
        frequency=bond.frequency,
        target_dirty=target_dirty,
        low=low,
        high=high,
        initial_y=start_y,
        price_tol=tol_eff,
        max_newton_iter=max_newton_iter,
    )
    if newton_y is not None and abs(dirty_price(bond, settlement, newton_y) - target_dirty) <= tol_eff:
        return YieldResult(yield_=newton_y, method="newton", iterations=newton_iters)

    remaining_iters = max_iter - newton_iters
    if remaining_iters < 1:
        raise ValueError(f"Yield solver did not converge within {max_iter} iterations")

    brent_y, brent_iters = _brent_solve(
        terms=terms,
        frequency=bond.frequency,
        target_dirty=target_dirty,
        low=low,
        high=high,
        f_low=f_low,
        f_high=f_high,
        price_tol=tol_eff,
        max_iter=remaining_iters,
    )
    residual = abs(dirty_price(bond, settlement, brent_y) - target_dirty)
    if residual > tol_eff:
        raise ValueError(f"Yield solver final price residual ({residual:.3e}) exceeds tolerance ({tol_eff:.3e})")
    return YieldResult(yield_=brent_y, method="brent", iterations=newton_iters + brent_iters)
