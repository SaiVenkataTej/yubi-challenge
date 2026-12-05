"""Property-based invariants, batch fuzzing, determinism, and hand-derived edge cases."""

from __future__ import annotations

import calendar
import csv
import datetime
import math
from pathlib import Path
import sys
import tempfile

from hypothesis import assume, given, settings, strategies as st
import pytest

from bondengine.batch import process_file, process_rows
from bondengine.bond import Bond
from bondengine.business_days import SUPPORTED_BUSINESS_DAY_CONVENTIONS
from bondengine.daycount import SUPPORTED_CONVENTIONS, day_count
from bondengine.io import INPUT_COLUMNS
from bondengine.pricer import accrued_interest, clean_price, dirty_price
from bondengine.schedule import SUPPORTED_FREQUENCIES, generate_coupon_dates
from bondengine.solver import yield_from_price


def _add_months(anchor: datetime.date, months: int) -> datetime.date:
    """Add an integer number of months to anchor preserving day <= 28; e.g. _add_months(date(2025, 1, 15), 6) -> date(2025, 7, 15)."""
    total_months = anchor.year * 12 + (anchor.month - 1) + months
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    last_day = calendar.monthrange(year, month)[1]
    return datetime.date(year, month, min(anchor.day, last_day))


@st.composite
def _valid_bond_and_settlement(draw: st.DrawFn) -> tuple[Bond, datetime.date]:
    """Generate a random valid Bond and settlement date in [issue, maturity); e.g. _valid_bond_and_settlement()."""
    issue_offset = draw(st.integers(min_value=0, max_value=3650))
    term_days = draw(st.integers(min_value=2, max_value=40 * 365))
    issue = datetime.date(2018, 1, 1) + datetime.timedelta(days=issue_offset)
    maturity = issue + datetime.timedelta(days=term_days)
    settle_days = draw(st.integers(min_value=0, max_value=term_days - 1))
    settlement = issue + datetime.timedelta(days=settle_days)

    coupon_rate = draw(
        st.one_of(
            st.just(0.0),
            st.floats(min_value=0.001, max_value=0.15, allow_nan=False, allow_infinity=False),
        )
    )
    frequency = draw(st.sampled_from(SUPPORTED_FREQUENCIES))
    face_value = draw(st.floats(min_value=10.0, max_value=1e7, allow_nan=False, allow_infinity=False))
    day_count_conv = draw(st.sampled_from(SUPPORTED_CONVENTIONS))
    bdc = draw(st.sampled_from(SUPPORTED_BUSINESS_DAY_CONVENTIONS))
    eom = draw(st.booleans())
    bond = Bond(
        issue=issue,
        maturity=maturity,
        coupon_rate=coupon_rate,
        frequency=frequency,
        face_value=face_value,
        day_count_convention=day_count_conv,
        end_of_month=eom,
        business_day_convention=bdc,
    )
    return bond, settlement


@settings(max_examples=100, derandomize=True, deadline=None)
@given(
    bond_and_settle=_valid_bond_and_settlement(),
    y_low=st.floats(min_value=-0.05, max_value=0.40, allow_nan=False, allow_infinity=False),
    delta_y=st.floats(min_value=1e-4, max_value=0.25, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_price_strictly_decreases_as_yield_increases(
    bond_and_settle: tuple[Bond, datetime.date],
    y_low: float,
    delta_y: float,
) -> None:
    """Verify dirty and clean prices strictly decrease when yield increases across random bonds; e.g. P(y+dy) < P(y)."""
    bond, settlement = bond_and_settle
    unadj_dates = generate_coupon_dates(
        issue=bond.issue,
        maturity=bond.maturity,
        frequency=bond.frequency,
        end_of_month=bond.end_of_month,
        business_day_convention="Unadjusted",
    )
    remaining = [dt for dt in unadj_dates if dt > settlement]
    assume(len(remaining) > 0)
    # Exclude degenerate single remaining cash flow on 30th before 31st maturity under 30/360 where day_count==0 gives exponent 0.
    assume(not (len(remaining) == 1 and day_count(settlement, remaining[0], bond.day_count_convention) == 0))

    y_high = y_low + delta_y
    p_low = dirty_price(bond, settlement, y_low)
    p_high = dirty_price(bond, settlement, y_high)
    assume(math.isfinite(p_low) and math.isfinite(p_high))

    assert p_high < p_low
    assert clean_price(bond, settlement, y_high) < clean_price(bond, settlement, y_low)


@settings(max_examples=100, derandomize=True, deadline=None)
@given(
    issue_year=st.integers(min_value=2018, max_value=2026),
    issue_month=st.integers(min_value=1, max_value=12),
    issue_day=st.integers(min_value=1, max_value=28),
    num_periods=st.integers(min_value=1, max_value=60),
    coupon_rate=st.floats(min_value=0.0, max_value=0.15, allow_nan=False, allow_infinity=False),
    frequency=st.sampled_from(SUPPORTED_FREQUENCIES),
    period_choice=st.integers(min_value=0, max_value=59),
)
def test_hypothesis_par_bond_on_regular_coupon_date_is_100(
    issue_year: int,
    issue_month: int,
    issue_day: int,
    num_periods: int,
    coupon_rate: float,
    frequency: int,
    period_choice: int,
) -> None:
    """Verify par bond (coupon_rate == yield) on any regular coupon date has clean price == 100 within 1e-9; e.g. par clean == 100."""
    # Hand reasoning:
    # With issue_day <= 28 and maturity spaced by num_periods * (12 / frequency) months (30/360 US,
    # Unadjusted, end_of_month=False), every period is regular (zero stub). Settled on coupon date k with
    # N = num_periods - k full periods left (t = 1..N), accrued interest = 0 and r = c/f = y/f.
    # For r > 0: P = sum_{j=1..N} 100*r/(1+r)^j + 100/(1+r)^N = 100*(1 - (1+r)^(-N)) + 100*(1+r)^(-N) = 100.
    # For r == 0: P = 100 / 1^N = 100.
    issue = datetime.date(issue_year, issue_month, issue_day)
    step_months = 12 // frequency
    maturity = _add_months(issue, num_periods * step_months)

    bond = Bond(
        issue=issue,
        maturity=maturity,
        coupon_rate=coupon_rate,
        frequency=frequency,
        face_value=100.0,
        day_count_convention="30/360 US",
        end_of_month=False,
        business_day_convention="Unadjusted",
    )
    coupon_dates = generate_coupon_dates(
        issue=issue,
        maturity=maturity,
        frequency=frequency,
        end_of_month=False,
        business_day_convention="Unadjusted",
    )
    regular_settlements = [issue, *coupon_dates[:-1]]
    settlement = regular_settlements[period_choice % len(regular_settlements)]

    cp = clean_price(bond, settlement, coupon_rate)
    assert abs(cp - 100.0) <= 1e-9


@settings(max_examples=100, derandomize=True, deadline=None)
@given(
    bond_and_settle=_valid_bond_and_settlement(),
    y=st.floats(min_value=-0.02, max_value=0.30, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_accrued_bounds_and_clean_plus_accrued_eq_dirty(
    bond_and_settle: tuple[Bond, datetime.date],
    y: float,
) -> None:
    """Verify accrued is in [0, one period coupon] and clean + accrued matches dirty within a few float steps across all conventions."""
    bond, settlement = bond_and_settle
    one_period_coupon = bond.face_value * bond.coupon_rate / bond.frequency
    ai = accrued_interest(bond, settlement)
    assert 0.0 <= ai <= one_period_coupon

    dp = dirty_price(bond, settlement, y)
    cp = clean_price(bond, settlement, y)
    assume(math.isfinite(dp) and math.isfinite(cp))
    # In IEEE-754 float64, (dirty - accrued) + accrued may differ from dirty by one float step.
    assert abs((cp + ai) - dp) <= 4.0 * sys.float_info.epsilon * abs(dp)


@settings(max_examples=100, derandomize=True, deadline=None)
@given(
    issue_year=st.integers(min_value=2018, max_value=2026),
    issue_month=st.integers(min_value=1, max_value=12),
    issue_day=st.integers(min_value=1, max_value=28),
    num_periods=st.integers(min_value=1, max_value=40),
    frequency=st.sampled_from(SUPPORTED_FREQUENCIES),
    face_value=st.floats(min_value=10.0, max_value=1e7, allow_nan=False, allow_infinity=False),
    day_count_conv=st.sampled_from(SUPPORTED_CONVENTIONS),
    y=st.floats(min_value=-0.02, max_value=0.30, allow_nan=False, allow_infinity=False),
)
def test_hypothesis_zero_coupon_at_issue_matches_closed_form(
    issue_year: int,
    issue_month: int,
    issue_day: int,
    num_periods: int,
    frequency: int,
    face_value: float,
    day_count_conv: str,
    y: float,
) -> None:
    """Verify zero-coupon price at issue matches face / (1 + y/f)^n across frequencies and day counts; e.g. zcb == face/(1+y/f)^n."""
    # Hand formula:
    # A zero-coupon bond with regular period spacing (no stub, settlement == issue) has first-period
    # fraction w = day_count(issue, next_coupon) / day_count(issue, next_coupon) = 1.0 and exponent n.
    # Accrued interest = 0.0, so dirty_price == clean_price == face_value / (1 + y/frequency)^num_periods.
    issue = datetime.date(issue_year, issue_month, issue_day)
    maturity = _add_months(issue, num_periods * (12 // frequency))

    bond = Bond(
        issue=issue,
        maturity=maturity,
        coupon_rate=0.0,
        frequency=frequency,
        face_value=face_value,
        day_count_convention=day_count_conv,
        end_of_month=False,
        business_day_convention="Unadjusted",
    )
    expected = face_value / ((1.0 + y / frequency) ** num_periods)
    dp = dirty_price(bond, issue, y)
    cp = clean_price(bond, issue, y)
    assert math.isclose(dp, expected, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(cp, expected, rel_tol=1e-12, abs_tol=1e-12)


_FUZZ_CELL_STRATEGY = st.one_of(
    st.sampled_from(
        [
            "",
            " ",
            "nan",
            "NaN",
            "-inf",
            "inf",
            "1e500",
            "-1e500",
            "999999999999999999999999",
            "-100",
            "0",
            "0.0",
            "true",
            "false",
            "maybe",
            "2025-01-15",
            "2025-02-30",
            "2025/01/15",
            "30/360 US",
            "\u2603\u00e9\u4e2d\u6587",
        ]
    ),
    st.text(max_size=25),
)


@settings(max_examples=100, derandomize=True, deadline=None)
@given(
    rows=st.lists(
        st.fixed_dictionaries({col: _FUZZ_CELL_STRATEGY for col in INPUT_COLUMNS}),
        min_size=0,
        max_size=15,
    )
)
def test_hypothesis_fuzz_batch_never_raises_and_preserves_invariant(rows: list[dict[str, str]]) -> None:
    """Verify arbitrary malformed/unicode/extreme rows never crash process_rows and keep total == priced + errors; e.g. N == p + e."""
    res = process_rows(rows, workers=1)
    assert res.total_rows == len(rows)
    assert res.total_rows == len(res.priced_rows) + len(res.error_rows)


@settings(max_examples=40, derandomize=True, deadline=None)
@given(
    specs=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=1500),
            st.integers(min_value=365, max_value=6 * 365),
            st.integers(min_value=0, max_value=330),
            st.one_of(st.just(0.0), st.floats(min_value=0.01, max_value=0.09, allow_nan=False, allow_infinity=False)),
            st.sampled_from(SUPPORTED_FREQUENCIES),
            st.sampled_from(SUPPORTED_CONVENTIONS),
            st.sampled_from(SUPPORTED_BUSINESS_DAY_CONVENTIONS),
            st.booleans(),
            st.booleans(),
            st.floats(min_value=0.005, max_value=0.09, allow_nan=False, allow_infinity=False),
            st.sampled_from(("dirty", "clean")),
        ),
        min_size=1,
        max_size=12,
    )
)
def test_hypothesis_batch_determinism_byte_identical(specs: list[tuple[object, ...]]) -> None:
    """Verify two independent process_file runs on identical random valid rows yield byte-identical output CSVs; e.g. b1 == b2."""
    raw_rows: list[dict[str, str]] = []
    for idx, (
        issue_off,
        term_days,
        settle_off,
        coupon,
        freq,
        dc,
        bdc,
        eom,
        use_price,
        y_val,
        p_type,
    ) in enumerate(specs, start=1):
        issue = datetime.date(2020, 1, 1) + datetime.timedelta(days=int(issue_off))  # type: ignore[arg-type]
        maturity = issue + datetime.timedelta(days=int(term_days))  # type: ignore[arg-type]
        settlement = issue + datetime.timedelta(days=int(settle_off))  # type: ignore[arg-type]
        coupon_round = round(float(coupon), 4)  # type: ignore[arg-type]
        if use_price:
            bond = Bond(issue, maturity, coupon_round, int(freq), 100.0, str(dc), bool(eom), str(bdc))  # type: ignore[arg-type]
            quote = clean_price(bond, settlement, float(y_val)) if p_type == "clean" else dirty_price(bond, settlement, float(y_val))  # type: ignore[arg-type]
            y_str = ""
            p_str = f"{round(quote, 4):.4f}"
            pt_str = str(p_type)
        else:
            y_str = f"{round(float(y_val), 6):.6f}"  # type: ignore[arg-type]
            p_str = ""
            pt_str = ""

        raw_rows.append(
            {
                "bond_id": f"DET_{idx:03d}",
                "issue": issue.isoformat(),
                "maturity": maturity.isoformat(),
                "coupon_rate": f"{coupon_round:.4f}",
                "frequency": str(freq),
                "face_value": "100",
                "day_count": str(dc),
                "business_day_convention": str(bdc),
                "end_of_month": "true" if eom else "false",
                "settlement": settlement.isoformat(),
                "yield": y_str,
                "price": p_str,
                "price_type": pt_str,
            }
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        in_csv = base / "in.csv"
        with in_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=INPUT_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(raw_rows)

        out1, err1 = base / "r1.csv", base / "e1.csv"
        out2, err2 = base / "r2.csv", base / "e2.csv"
        s1 = process_file(in_csv, out1, err1, workers=1)
        s2 = process_file(in_csv, out2, err2, workers=1)

        assert s1.total_rows == len(raw_rows)
        assert s2.total_rows == len(raw_rows)
        assert out1.read_bytes() == out2.read_bytes()
        assert err1.read_bytes() == err2.read_bytes()


def test_edge_leap_day_issue_2024_02_29() -> None:
    """Verify hand-calculated valuation for a leap-day 2024-02-29 issued bond; e.g. Actual/Actual ISDA across 365 days."""
    # Hand calculation:
    # Issue 2024-02-29 (leap year), maturity 2026-02-28, annual 6%, face 100, EOM True, Actual/Actual ISDA.
    # Unadjusted coupon schedule backward from 2026-02-28 (EOM): [2025-02-28, 2026-02-28].
    # Settlement 2024-08-29 sits inside [2024-02-29, 2025-02-28]:
    #   2024-02-29 -> 2024-08-29 = 31(Mar)+30(Apr)+31(May)+30(Jun)+31(Jul)+29(Aug) = 182 days.
    #   2024-08-29 -> 2025-02-28 = 2(Aug)+30(Sep)+31(Oct)+30(Nov)+31(Dec)+31(Jan)+28(Feb) = 183 days.
    #   Full period = 182 + 183 = 365 days.
    # accrued_interest = 6.0 * (182 / 365) = 2.9917808219178083
    # w = 183 / 365; yield 5% => dirty = 6 / 1.05^(183/365) + 106 / 1.05^(1 + 183/365).
    bond = Bond(
        issue=datetime.date(2024, 2, 29),
        maturity=datetime.date(2026, 2, 28),
        coupon_rate=0.06,
        frequency=1,
        face_value=100.0,
        day_count_convention="Actual/Actual ISDA",
        end_of_month=True,
    )
    settle = datetime.date(2024, 8, 29)
    w = 183.0 / 365.0
    hand_accrued = 6.0 * 182.0 / 365.0
    hand_dirty = 6.0 / (1.05 ** w) + 106.0 / (1.05 ** (1.0 + w))
    hand_clean = hand_dirty - hand_accrued

    assert accrued_interest(bond, settle) == pytest.approx(hand_accrued, rel=0, abs=1e-12)
    assert dirty_price(bond, settle, 0.05) == pytest.approx(hand_dirty, rel=0, abs=1e-12)
    assert clean_price(bond, settle, 0.05) == pytest.approx(hand_clean, rel=0, abs=1e-12)
    assert yield_from_price(bond, settle, hand_dirty).yield_ == pytest.approx(0.05, rel=0, abs=1e-10)


def test_edge_40_year_maturity() -> None:
    """Verify hand-calculated 40-year semi-annual bond pricing and yield recovery; e.g. 80-period annuity formula."""
    # Hand calculation:
    # 40-year semi-annual 5% bond (2025-01-15 to 2065-01-15), 80 coupons of 2.5, face 100.
    # At par yield y=0.05 (r=0.025): dirty = clean = 100.0.
    # At yield y=0.04 (r=0.02): dirty = 2.5 * (1 - 1.02^(-80)) / 0.02 + 100 * 1.02^(-80).
    bond = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2065, 1, 15),
        coupon_rate=0.05,
        frequency=2,
        face_value=100.0,
        day_count_convention="30/360 US",
    )
    settle = datetime.date(2025, 1, 15)
    assert dirty_price(bond, settle, 0.05) == pytest.approx(100.0, rel=0, abs=1e-11)

    r = 0.02
    hand_dirty = 2.5 * (1.0 - (1.0 + r) ** (-80)) / r + 100.0 * ((1.0 + r) ** (-80))
    assert dirty_price(bond, settle, 0.04) == pytest.approx(hand_dirty, rel=0, abs=1e-11)
    assert yield_from_price(bond, settle, hand_dirty).yield_ == pytest.approx(0.04, rel=0, abs=1e-10)


def test_edge_settlement_one_day_before_maturity() -> None:
    """Verify bond settled one day before maturity matches exact hand formula and recovers yield; e.g. w = 1/365."""
    # Hand calculation:
    # 1-year annual 6% bond (2025-01-15 to 2026-01-15), Actual/365 Fixed, settled 2026-01-14.
    # Full period days = 365; accrued days = 364; remaining days = 1 (w = 1/365).
    # accrued = 6.0 * (364 / 365) = 5.9835616438356165
    # dirty(y=0.05) = 106.0 / 1.05^(1/365); clean = dirty - accrued.
    bond = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2026, 1, 15),
        coupon_rate=0.06,
        frequency=1,
        face_value=100.0,
        day_count_convention="Actual/365 Fixed",
    )
    settle = datetime.date(2026, 1, 14)
    hand_accrued = 6.0 * 364.0 / 365.0
    hand_dirty = 106.0 / (1.05 ** (1.0 / 365.0))
    hand_clean = hand_dirty - hand_accrued

    assert accrued_interest(bond, settle) == pytest.approx(hand_accrued, rel=0, abs=1e-12)
    assert dirty_price(bond, settle, 0.05) == pytest.approx(hand_dirty, rel=0, abs=1e-12)
    assert clean_price(bond, settle, 0.05) == pytest.approx(hand_clean, rel=0, abs=1e-12)
    assert yield_from_price(bond, settle, hand_dirty, price_type="dirty").yield_ == pytest.approx(0.05, rel=0, abs=1e-10)
    assert yield_from_price(bond, settle, hand_clean, price_type="clean").yield_ == pytest.approx(0.05, rel=0, abs=1e-10)


def test_edge_negative_yield_minus_one_percent() -> None:
    """Verify hand-calculated dirty price and solver round-trip at yield -0.01 (-1%); e.g. 2/0.99 + 102/0.99^2."""
    # Hand calculation:
    # 2-year annual 2% bond (2025-01-15 to 2027-01-15), face 100, settled at issue, y = -0.01.
    # dirty = 2 / (1 - 0.01) + 102 / (1 - 0.01)^2 = 2/0.99 + 102/0.9801 = 106.09121518212427.
    bond = Bond(
        issue=datetime.date(2025, 1, 15),
        maturity=datetime.date(2027, 1, 15),
        coupon_rate=0.02,
        frequency=1,
        face_value=100.0,
        day_count_convention="30/360 US",
    )
    settle = datetime.date(2025, 1, 15)
    hand_dirty = 2.0 / 0.99 + 102.0 / (0.99 ** 2)

    assert dirty_price(bond, settle, -0.01) == pytest.approx(hand_dirty, rel=0, abs=1e-12)
    assert yield_from_price(bond, settle, hand_dirty).yield_ == pytest.approx(-0.01, rel=0, abs=1e-10)


def test_edge_face_value_ten_million_yield_and_price_modes() -> None:
    """Verify 10,000,000 face value valuation in batch yield mode and price mode against hand annuity formula; e.g. 1e7 round-trip."""
    # Hand calculation:
    # 3-year semi-annual 6% bond (2025-01-15 to 2028-01-15), face 10,000,000, 30/360 US, settled 2025-01-15.
    # 6 regular coupons of C = 300,000; at yield = 0.04 (r = 0.02):
    # hand_dirty = 300,000 * (1 - 1.02^(-6)) / 0.02 + 10,000,000 * 1.02^(-6) = 10,560,143.091272984.
    face = 10_000_000.0
    c_cf = 300_000.0
    r = 0.02
    hand_dirty = c_cf * (1.0 - (1.0 + r) ** (-6)) / r + face * ((1.0 + r) ** (-6))

    rows = [
        {
            "bond_id": "BIG_Y",
            "issue": "2025-01-15",
            "maturity": "2028-01-15",
            "coupon_rate": "0.06",
            "frequency": "2",
            "face_value": "10000000",
            "day_count": "30/360 US",
            "business_day_convention": "Unadjusted",
            "end_of_month": "false",
            "settlement": "2025-01-15",
            "yield": "0.04",
            "price": "",
            "price_type": "",
        },
        {
            "bond_id": "BIG_P",
            "issue": "2025-01-15",
            "maturity": "2028-01-15",
            "coupon_rate": "0.06",
            "frequency": "2",
            "face_value": "10000000",
            "day_count": "30/360 US",
            "business_day_convention": "Unadjusted",
            "end_of_month": "false",
            "settlement": "2025-01-15",
            "yield": "",
            "price": repr(hand_dirty),
            "price_type": "dirty",
        },
    ]
    res = process_rows(rows, workers=1)
    assert res.total_rows == 2
    assert len(res.error_rows) == 0
    row_y, row_p = res.priced_rows

    assert abs(row_y.dirty_price - hand_dirty) <= 1e-6
    assert row_y.accrued_interest == 0.0
    assert row_y.solver_method == ""
    assert abs(row_p.yield_ - 0.04) <= 1e-10
    assert row_p.solver_method in ("newton", "brent")
