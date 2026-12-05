"""Tests for CSV I/O, batch valuation parity, determinism, multiprocessing, and CLI."""

from __future__ import annotations

import calendar
import csv
import datetime
from pathlib import Path
import random

import pytest

from bondengine.batch import process_file, process_rows
from bondengine.bond import Bond
from bondengine.cli import main as cli_main
from bondengine.io import ERROR_COLUMNS, INPUT_COLUMNS, OUTPUT_COLUMNS
from bondengine.pricer import accrued_interest, clean_price, dirty_price
from bondengine.risk import risk_measures
from bondengine.solver import yield_from_price

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV_PATH = PROJECT_ROOT / "data" / "sample_bonds.csv"


def _make_row(
    bond_id: str,
    issue: str,
    maturity: str,
    coupon_rate: str,
    frequency: str,
    settlement: str,
    *,
    face_value: str = "100",
    day_count: str = "30/360 US",
    business_day_convention: str = "Unadjusted",
    end_of_month: str = "false",
    yield_val: str = "",
    price: str = "",
    price_type: str = "",
) -> dict[str, str]:
    """Build a raw CSV row dictionary matching INPUT_COLUMNS; e.g. _make_row('B1', '2025-01-15', '2028-01-15', '0.06', '1', '2025-01-15', yield_val='0.06')."""
    return {
        "bond_id": bond_id,
        "issue": issue,
        "maturity": maturity,
        "coupon_rate": coupon_rate,
        "frequency": frequency,
        "face_value": face_value,
        "day_count": day_count,
        "business_day_convention": business_day_convention,
        "end_of_month": end_of_month,
        "settlement": settlement,
        "yield": yield_val,
        "price": price,
        "price_type": price_type,
    }


def test_hand_calculated_par_zero_coupon_and_mid_period_rows() -> None:
    """Verify batch valuation matches closed-form hand arithmetic for yield and price rows; e.g. 3y 6% par bond gives dirty=100."""
    # Hand calculation Case A (3-year annual 6% bond at 6% yield on issue date):
    # CF at t=1: 6, PV = 6 / 1.06
    # CF at t=2: 6, PV = 6 / 1.06^2
    # CF at t=3: 106, PV = 106 / 1.06^3
    # dirty_price = 6/1.06 + 6/1.06^2 + 106/1.06^3 = 100.0
    # accrued_interest = 0.0 (settlement == issue), clean_price = 100.0
    # macaulay_duration = (1*(6/1.06) + 2*(6/1.06^2) + 3*(106/1.06^3)) / 100.0
    # modified_duration = macaulay_duration / 1.06
    # convexity = (1*2*(6/1.06^3) + 2*3*(6/1.06^4) + 3*4*(106/1.06^5)) / 100.0
    # dv01 = modified_duration * 100.0 * 0.0001
    # yield_elasticity = modified_duration * 0.06
    r = 0.06
    par_dirty = 6.0 / (1 + r) + 6.0 / (1 + r) ** 2 + 106.0 / (1 + r) ** 3
    par_mac = (1.0 * 6.0 / (1 + r) + 2.0 * 6.0 / (1 + r) ** 2 + 3.0 * 106.0 / (1 + r) ** 3) / par_dirty
    par_mod = par_mac / (1 + r)
    par_conv = (2.0 * 6.0 / (1 + r) ** 3 + 6.0 * 6.0 / (1 + r) ** 4 + 12.0 * 106.0 / (1 + r) ** 5) / par_dirty
    par_dv01 = par_mod * par_dirty * 0.0001
    par_elast = par_mod * r

    # Hand calculation Case B (2-year annual zero-coupon bond, Actual/365 Fixed, settled on issue):
    # 2025 (365 days) + 2026 (365 days) = 730 days, t = 2.0 periods.
    # Target price P = 100 / 1.05^2 = 90.70294784580499 => yield = (100/P)^(1/2) - 1 = 0.05.
    # macaulay_duration = 2.0, modified_duration = 2.0 / 1.05, convexity = (2 * 3) / 1.05^2 = 6 / 1.1025.
    z_price = 100.0 / (1.05 ** 2)
    z_y = 0.05
    z_mac = 2.0
    z_mod = 2.0 / 1.05
    z_conv = 6.0 / (1.05 ** 2)

    # Hand calculation Case C (semi-annual 6% 30/360 US bond settled midway at 2025-04-15, yield=0.06):
    # Days from 2025-01-15 to 2025-04-15 = 90; period days = 180 => ratio = 0.5.
    # accrued_interest = 3.0 * 0.5 = 1.5.
    # Discounting from 2025-01-15 gave 100.0; compounding by 0.5 period gives dirty = 100 * 1.03^0.5.
    # Clean price = 100 * 1.03^0.5 - 1.5. Passing this clean price solves back to yield = 0.06.
    mid_dirty = 100.0 * (1.03 ** 0.5)
    mid_clean = mid_dirty - 1.5

    rows = [
        _make_row("PAR_Y", "2025-01-15", "2028-01-15", "0.06", "1", "2025-01-15", yield_val="0.06"),
        _make_row("ZERO_P", "2025-01-01", "2027-01-01", "0.0", "1", "2025-01-01", day_count="Actual/365 Fixed", price=repr(z_price), price_type="clean"),
        _make_row("MID_CLEAN", "2025-01-15", "2028-01-15", "0.06", "2", "2025-04-15", price=repr(mid_clean), price_type="clean"),
    ]
    result = process_rows(rows, workers=1)
    assert result.total_rows == 3
    assert len(result.error_rows) == 0
    assert len(result.priced_rows) == 3

    p_a, p_b, p_c = result.priced_rows
    assert p_a.solver_method == ""
    assert p_a.dirty_price == pytest.approx(par_dirty, rel=0, abs=1e-12)
    assert p_a.clean_price == pytest.approx(par_dirty, rel=0, abs=1e-12)
    assert p_a.accrued_interest == 0.0
    assert p_a.macaulay_duration == pytest.approx(par_mac, rel=0, abs=1e-12)
    assert p_a.modified_duration == pytest.approx(par_mod, rel=0, abs=1e-12)
    assert p_a.convexity == pytest.approx(par_conv, rel=0, abs=1e-12)
    assert p_a.dv01 == pytest.approx(par_dv01, rel=0, abs=1e-12)
    assert p_a.yield_elasticity == pytest.approx(par_elast, rel=0, abs=1e-12)

    assert p_b.solver_method in ("newton", "brent")
    assert p_b.yield_ == pytest.approx(z_y, rel=0, abs=1e-12)
    assert p_b.dirty_price == pytest.approx(z_price, rel=0, abs=1e-12)
    assert p_b.clean_price == pytest.approx(z_price, rel=0, abs=1e-12)
    assert p_b.accrued_interest == 0.0
    assert p_b.macaulay_duration == pytest.approx(z_mac, rel=0, abs=1e-12)
    assert p_b.modified_duration == pytest.approx(z_mod, rel=0, abs=1e-12)
    assert p_b.convexity == pytest.approx(z_conv, rel=0, abs=1e-12)

    assert p_c.solver_method in ("newton", "brent")
    assert p_c.yield_ == pytest.approx(0.06, rel=0, abs=1e-12)
    assert p_c.accrued_interest == pytest.approx(1.5, rel=0, abs=1e-12)
    assert p_c.dirty_price == pytest.approx(mid_dirty, rel=0, abs=1e-12)
    assert p_c.clean_price == pytest.approx(mid_clean, rel=0, abs=1e-12)


def test_sample_bonds_csv_24_row_invariant_errors_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Run CLI on sample_bonds.csv verifying 20 priced + 4 errors = 24 invariant and error details; e.g. 24 == 20 + 4."""
    results_csv = tmp_path / "results.csv"
    errors_csv = tmp_path / "errors.csv"

    exit_code = cli_main(
        [
            "--input",
            str(SAMPLE_CSV_PATH),
            "--output",
            str(results_csv),
            "--errors",
            str(errors_csv),
        ]
    )
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "Rows read:   24" in stdout
    assert "Priced:      20" in stdout
    assert "Errors:      4" in stdout
    assert "bonds/sec" in stdout

    with results_csv.open("r", encoding="utf-8", newline="") as f:
        result_rows = list(csv.DictReader(f))
        assert tuple(result_rows[0].keys()) == OUTPUT_COLUMNS
    with errors_csv.open("r", encoding="utf-8", newline="") as f:
        error_rows = list(csv.DictReader(f))
        assert tuple(error_rows[0].keys()) == ERROR_COLUMNS

    assert len(result_rows) == 20
    assert len(error_rows) == 4
    assert len(result_rows) + len(error_rows) == 24

    by_id = {row["bond_id"]: (int(row["row_number"]), row["reason"]) for row in error_rows}
    assert set(by_id) == {
        "BAD_DAYCOUNT",
        "BAD_DATES_ORDER",
        "BAD_BOTH_YIELD_PRICE",
        "BAD_MALFORMED_DATE",
    }
    assert "Unknown or ambiguous day-count convention" in by_id["BAD_DAYCOUNT"][1]
    assert "strictly before maturity date" in by_id["BAD_DATES_ORDER"][1]
    assert "either yield or price, not both" in by_id["BAD_BOTH_YIELD_PRICE"][1]
    assert "YYYY-MM-DD" in by_id["BAD_MALFORMED_DATE"][1]


def test_byte_identical_determinism_across_runs(tmp_path: Path) -> None:
    """Confirm running process_file twice produces byte-identical results and errors CSVs; e.g. run1 == run2."""
    out1, err1 = tmp_path / "r1" / "results.csv", tmp_path / "r1" / "errors.csv"
    out2, err2 = tmp_path / "r2" / "results.csv", tmp_path / "r2" / "errors.csv"

    s1 = process_file(SAMPLE_CSV_PATH, out1, err1, workers=1)
    s2 = process_file(SAMPLE_CSV_PATH, out2, err2, workers=1)

    assert (s1.total_rows, s1.priced_count, s1.error_count) == (24, 20, 4)
    assert (s2.total_rows, s2.priced_count, s2.error_count) == (24, 20, 4)
    assert out1.read_bytes() == out2.read_bytes()
    assert err1.read_bytes() == err2.read_bytes()


def test_exact_float_parity_200_random_seeded_bonds(tmp_path: Path) -> None:
    """Verify exact IEEE-754 float == parity on 200 seeded random valid bonds (memory and CSV round-trip); e.g. dp == dirty_price(...)."""
    rng = random.Random(2026)
    day_counts = ("30/360 US", "30E/360", "Actual/360", "Actual/365 Fixed", "Actual/Actual ISDA")
    bdcs = ("Unadjusted", "Following", "Modified Following")
    freqs = (1, 2, 4, 12)

    raw_rows: list[dict[str, str]] = []
    specs: list[tuple[Bond, datetime.date, float | None, float | None, str]] = []
    for idx in range(1, 201):
        y0 = rng.randint(2019, 2025)
        m0 = rng.randint(1, 12)
        d0 = min(rng.choice((1, 10, 15, 28, 30, 31)), calendar.monthrange(y0, m0)[1])
        issue = datetime.date(y0, m0, d0)
        tenor = rng.randint(1, 6)
        maturity = datetime.date(y0 + tenor, m0, min(d0, calendar.monthrange(y0 + tenor, m0)[1]))
        settlement = issue + datetime.timedelta(days=rng.randint(0, max((maturity - issue).days - 30, 0)))

        coupon = 0.0 if rng.random() < 0.1 else round(rng.uniform(0.01, 0.085), 4)
        freq = rng.choice(freqs)
        dc = rng.choice(day_counts)
        bdc = rng.choice(bdcs)
        eom = rng.random() < 0.25

        if idx % 2 == 1:
            face = float(rng.choice((100, 1000)))
            y_val = round(rng.uniform(-0.005, 0.095), 6)
            p_val = None
            p_type = "dirty"
            bond = Bond(issue, maturity, coupon, freq, face, dc, eom, bdc)
        else:
            face = 100.0
            bond = Bond(issue, maturity, coupon, freq, face, dc, eom, bdc)
            y_target = rng.uniform(0.005, 0.09)
            p_type = rng.choice(("dirty", "clean"))
            quote = clean_price(bond, settlement, y_target) if p_type == "clean" else dirty_price(bond, settlement, y_target)
            p_val = round(quote, 4)
            y_val = None

        specs.append((bond, settlement, y_val, p_val, p_type))
        raw_rows.append(
            _make_row(
                f"RND_{idx:03d}",
                issue.isoformat(),
                maturity.isoformat(),
                f"{coupon:.4f}",
                str(freq),
                settlement.isoformat(),
                face_value=str(int(face)),
                day_count=dc,
                business_day_convention=bdc,
                end_of_month="true" if eom else "false",
                yield_val="" if y_val is None else repr(y_val),
                price="" if p_val is None else f"{p_val:.4f}",
                price_type="" if y_val is not None else p_type,
            )
        )

    csv_in = tmp_path / "rnd200.csv"
    csv_out = tmp_path / "rnd200_out.csv"
    csv_err = tmp_path / "rnd200_err.csv"
    with csv_in.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=INPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(raw_rows)

    summary = process_file(csv_in, csv_out, csv_err, workers=1)
    assert summary.total_rows == 200
    assert summary.priced_count == 200
    assert summary.error_count == 0

    mem_res = process_rows(raw_rows, workers=1)
    assert len(mem_res.priced_rows) == 200

    with csv_out.open("r", encoding="utf-8", newline="") as f:
        disk_rows = list(csv.DictReader(f))
    assert len(disk_rows) == 200

    for mem_row, disk_row, (bond, settle, y_in, p_in, p_type) in zip(mem_res.priced_rows, disk_rows, specs, strict=True):
        if y_in is not None:
            expected_y = y_in
            expected_method = ""
        else:
            assert p_in is not None
            solved = yield_from_price(bond, settle, p_in, price_type=p_type)
            expected_y = solved.yield_
            expected_method = solved.method

        exp_dp = dirty_price(bond, settle, expected_y)
        exp_cp = clean_price(bond, settle, expected_y)
        exp_ai = accrued_interest(bond, settle)
        exp_rm = risk_measures(bond, settle, expected_y)

        assert mem_row.yield_ == expected_y
        assert mem_row.dirty_price == exp_dp
        assert mem_row.clean_price == exp_cp
        assert mem_row.accrued_interest == exp_ai
        assert mem_row.macaulay_duration == exp_rm.macaulay_duration
        assert mem_row.modified_duration == exp_rm.modified_duration
        assert mem_row.convexity == exp_rm.convexity
        assert mem_row.dv01 == exp_rm.dv01
        assert mem_row.yield_elasticity == exp_rm.yield_elasticity
        assert mem_row.solver_method == expected_method

        assert float(disk_row["yield"]) == expected_y
        assert float(disk_row["dirty_price"]) == exp_dp
        assert float(disk_row["clean_price"]) == exp_cp
        assert float(disk_row["accrued_interest"]) == exp_ai
        assert float(disk_row["macaulay_duration"]) == exp_rm.macaulay_duration
        assert float(disk_row["modified_duration"]) == exp_rm.modified_duration
        assert float(disk_row["convexity"]) == exp_rm.convexity
        assert float(disk_row["dv01"]) == exp_rm.dv01
        assert float(disk_row["yield_elasticity"]) == exp_rm.yield_elasticity
        assert disk_row["solver_method"] == expected_method


def test_yield_vs_matching_price_round_trip_consistency() -> None:
    """Verify solving a yield-priced bond's output dirty/clean price recovers original yield within 1e-10; e.g. |y_solved - y_orig| < 1e-10."""
    yield_rows = [
        _make_row("RT1", "2025-01-15", "2030-01-15", "0.055", "2", "2026-04-01", yield_val="0.048"),
        _make_row("RT2", "2024-03-01", "2029-09-15", "0.04", "4", "2025-10-10", day_count="Actual/360", yield_val="0.0625"),
        _make_row("RT3", "2025-01-10", "2028-01-10", "0.0", "1", "2026-02-05", day_count="Actual/Actual ISDA", yield_val="0.0375"),
    ]
    pass1 = process_rows(yield_rows)
    assert len(pass1.error_rows) == 0

    price_rows: list[dict[str, str]] = []
    for base, priced in zip(yield_rows, pass1.priced_rows, strict=True):
        assert priced.solver_method == ""
        price_rows.append({**base, "bond_id": f"{priced.bond_id}_DIRTY", "yield": "", "price": repr(priced.dirty_price), "price_type": "dirty"})
        price_rows.append({**base, "bond_id": f"{priced.bond_id}_CLEAN", "yield": "", "price": repr(priced.clean_price), "price_type": "clean"})

    pass2 = process_rows(price_rows)
    assert len(pass2.error_rows) == 0

    expected_yields = [0.048, 0.048, 0.0625, 0.0625, 0.0375, 0.0375]
    for solved_row, orig_y in zip(pass2.priced_rows, expected_yields, strict=True):
        assert abs(solved_row.yield_ - orig_y) < 1e-10
        assert solved_row.solver_method in ("newton", "brent")


def test_empty_optional_columns_apply_exact_defaults() -> None:
    """Confirm empty optional columns default to face=100, 30/360 US, Unadjusted, end_of_month=False, price_type='dirty'; e.g. empty row == default row."""
    row_empty = _make_row(
        "DEF1",
        "2026-04-30",
        "2027-04-30",
        "0.06",
        "2",
        "2026-11-15",
        face_value="",
        day_count="",
        business_day_convention="",
        end_of_month="",
        price="100.25",
        price_type="",
    )
    row_explicit = _make_row(
        "DEF1",
        "2026-04-30",
        "2027-04-30",
        "0.06",
        "2",
        "2026-11-15",
        face_value="100",
        day_count="30/360 US",
        business_day_convention="Unadjusted",
        end_of_month="false",
        price="100.25",
        price_type="dirty",
    )
    res_empty = process_rows([row_empty])
    res_explicit = process_rows([row_explicit])
    assert res_empty.priced_rows == res_explicit.priced_rows

    # Also verify end_of_month default is False (not True) using Actual/365 Fixed where Oct 30 vs Oct 31 differs:
    # Unadjusted schedule 2026-04-30 -> 2027-04-30 (freq=2):
    #   eom=False gives coupon 2026-10-30 -> accrued on 2026-11-15 is 16 / 182 * 3.0 = 48 / 182.
    #   eom=True  gives coupon 2026-10-31 -> accrued on 2026-11-15 is 15 / 181 * 3.0 = 45 / 181.
    eom_default = _make_row(
        "EOM_DEF",
        "2026-04-30",
        "2027-04-30",
        "0.06",
        "2",
        "2026-11-15",
        day_count="Actual/365 Fixed",
        end_of_month="",
        yield_val="0.06",
    )
    eom_res = process_rows([eom_default])
    assert eom_res.priced_rows[0].accrued_interest == pytest.approx(3.0 * 16.0 / 182.0, rel=0, abs=1e-12)


def test_parallel_workers_byte_identical_to_single_worker(tmp_path: Path) -> None:
    """Confirm workers=2 output is byte-identical to workers=1 on sample_bonds.csv; e.g. results_w1 == results_w2."""
    out1, err1 = tmp_path / "w1" / "results.csv", tmp_path / "w1" / "errors.csv"
    out2, err2 = tmp_path / "w2" / "results.csv", tmp_path / "w2" / "errors.csv"

    s1 = process_file(SAMPLE_CSV_PATH, out1, err1, workers=1)
    s2 = process_file(SAMPLE_CSV_PATH, out2, err2, workers=2)

    assert (s1.total_rows, s1.priced_count, s1.error_count) == (s2.total_rows, s2.priced_count, s2.error_count)
    assert out1.read_bytes() == out2.read_bytes()
    assert err1.read_bytes() == err2.read_bytes()


def test_empty_header_only_missing_columns_and_row_validation_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify header-only CSV produces 0 rows without crash, missing column raises clear error, and malformed rows log errors; e.g. 0 == 0 + 0."""
    header_only = tmp_path / "empty_rows.csv"
    header_only.write_text(",".join(INPUT_COLUMNS) + "\n", encoding="utf-8")
    out_empty = tmp_path / "empty_out.csv"
    err_empty = tmp_path / "empty_err.csv"

    summary = process_file(header_only, out_empty, err_empty, workers=2)
    assert summary.total_rows == 0
    assert summary.priced_count == 0
    assert summary.error_count == 0
    assert out_empty.read_text(encoding="utf-8") == ",".join(OUTPUT_COLUMNS) + "\n"
    assert err_empty.read_text(encoding="utf-8") == ",".join(ERROR_COLUMNS) + "\n"

    missing_col_csv = tmp_path / "missing_col.csv"
    missing_col_csv.write_text("bond_id,issue,maturity\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required CSV column"):
        process_file(missing_col_csv, tmp_path / "m_out.csv", tmp_path / "m_err.csv")

    assert cli_main(["--input", str(missing_col_csv), "--output", str(out_empty), "--errors", str(err_empty)]) == 1
    assert "Missing required CSV column" in capsys.readouterr().err

    zero_byte_csv = tmp_path / "zero.csv"
    zero_byte_csv.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required header"):
        process_file(zero_byte_csv, tmp_path / "z_out.csv", tmp_path / "z_err.csv")

    bad_rows = [
        _make_row("BAD_EOM", "2025-01-15", "2028-01-15", "0.06", "1", "2025-01-15", end_of_month="maybe", yield_val="0.06"),
        _make_row("BAD_NEITHER", "2025-01-15", "2028-01-15", "0.06", "1", "2025-01-15"),
        _make_row("BAD_NAN", "2025-01-15", "2028-01-15", "0.06", "1", "2025-01-15", yield_val="nan"),
        _make_row("BAD_FREQ", "2025-01-15", "2028-01-15", "0.06", "2.5", "2025-01-15", yield_val="0.06"),
        _make_row("", "2025-01-15", "2028-01-15", "0.06", "1", "2025-01-15", yield_val="0.06"),
        _make_row("BAD_MAT", "2025-01-15", "2028-01-15", "0.06", "1", "2028-01-15", yield_val="0.06"),
        {**_make_row("BAD_EXTRA", "2025-01-15", "2028-01-15", "0.06", "1", "2025-01-15", yield_val="0.06"), None: ["extra"]},
    ]
    res_bad = process_rows(bad_rows, workers=1)
    assert res_bad.total_rows == len(bad_rows)
    assert len(res_bad.priced_rows) == 0
    assert len(res_bad.error_rows) == len(bad_rows)


def test_unexpected_exception_in_row_captured_as_error_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify unexpected exception (KeyError) in risk_measures logs ErrorRow with type+message without halting batch; e.g. 3 == 2 + 1."""
    import bondengine.batch as batch_mod

    orig_risk_measures = batch_mod.risk_measures

    def faulty_risk_measures(bond: Bond, settlement: datetime.date, yield_: float) -> object:
        # Target only the bond corresponding to bond_id='ERR_KEY' (identified by face_value=250.0).
        if bond.face_value == 250.0:
            raise KeyError("missing risk factor")
        return orig_risk_measures(bond, settlement, yield_)

    monkeypatch.setattr(batch_mod, "risk_measures", faulty_risk_measures)

    rows = [
        _make_row("OK_1", "2025-01-15", "2028-01-15", "0.06", "1", "2025-01-15", face_value="100", yield_val="0.06"),
        _make_row("ERR_KEY", "2025-01-15", "2028-01-15", "0.06", "1", "2025-01-15", face_value="250", yield_val="0.06"),
        _make_row("OK_2", "2025-01-15", "2028-01-15", "0.05", "2", "2025-04-15", face_value="100", yield_val="0.05"),
    ]
    res = process_rows(rows, workers=1)
    assert res.total_rows == 3
    assert len(res.priced_rows) == 2
    assert len(res.error_rows) == 1
    assert res.total_rows == len(res.priced_rows) + len(res.error_rows)
    assert [row.bond_id for row in res.priced_rows] == ["OK_1", "OK_2"]
    err = res.error_rows[0]
    assert err.row_number == 2
    assert err.bond_id == "ERR_KEY"
    assert "KeyError" in err.reason
    assert "missing risk factor" in err.reason
