"""Tests for firmetry.czech — Czech filing importer (F03)."""

from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path

import pyarrow.parquet as pq

from firmetry.czech import (
    MAPPING_VERSION,
    _fact_id,
    _locator,
    _parse_amount,
    _validate_row,
    import_cz,
)

HEADER = [
    "ico",
    "period_start",
    "period_end",
    "period_role",
    "filing_id",
    "available_at",
    "retrieved_at",
    "document_sha256",
    "page",
    "form_version",
    "scope",
    "statement",
    "row_code",
    "column_role",
    "raw_value",
    "currency",
    "multiplier",
    "status",
]

DOC_HASH = "a" * 64


def _row(
    ico: str = "12345678",
    period_start: str = "2023-01-01",
    period_end: str = "2023-12-31",
    period_role: str = "current",
    filing_id: str = "F001",
    available_at: str = "2024-06-01T00:00:00Z",
    retrieved_at: str = "2024-07-01T00:00:00Z",
    document_sha256: str = DOC_HASH,
    page: str = "1",
    form_version: str = "full",
    scope: str = "standalone",
    statement: str = "balance_sheet",
    row_code: str = "A",
    column_role: str = "current_net",
    raw_value: str = "1000",
    currency: str = "CZK",
    multiplier: str = "1",
    status: str = "observed",
) -> dict[str, str]:
    return {
        "ico": ico,
        "period_start": period_start,
        "period_end": period_end,
        "period_role": period_role,
        "filing_id": filing_id,
        "available_at": available_at,
        "retrieved_at": retrieved_at,
        "document_sha256": document_sha256,
        "page": page,
        "form_version": form_version,
        "scope": scope,
        "statement": statement,
        "row_code": row_code,
        "column_role": column_role,
        "raw_value": raw_value,
        "currency": currency,
        "multiplier": multiplier,
        "status": status,
    }


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HEADER)
        writer.writeheader()
        writer.writerows(rows)


def _balanced_bs_rows(
    ico: str = "12345678",
    assets: str = "1000",
    equity: str = "600",
    liabilities: str = "400",
    period_end: str = "2023-12-31",
    period_role: str = "current",
    filing_id: str = "F001",
    currency="CZK",
    multiplier="1",
    form_version: str = "full",
) -> list[dict[str, str]]:
    return [
        _row(
            ico=ico,
            currency=currency,
            multiplier=multiplier,
            column_role=period_role + "_net",
            period_start=period_end[:4] + "-01-01",
            statement="balance_sheet",
            row_code="A",
            raw_value=assets,
            period_end=period_end,
            period_role=period_role,
            filing_id=filing_id,
            form_version=form_version,
        ),
        _row(
            ico=ico,
            currency=currency,
            multiplier=multiplier,
            column_role=period_role + "_net",
            period_start=period_end[:4] + "-01-01",
            statement="balance_sheet",
            row_code="E",
            raw_value=equity,
            period_end=period_end,
            period_role=period_role,
            filing_id=filing_id,
            form_version=form_version,
        ),
        _row(
            ico=ico,
            currency=currency,
            multiplier=multiplier,
            column_role=period_role + "_net",
            period_start=period_end[:4] + "-01-01",
            statement="balance_sheet",
            row_code="L",
            raw_value=liabilities,
            period_end=period_end,
            period_role=period_role,
            filing_id=filing_id,
            form_version=form_version,
        ),
    ]


def _is_rows(
    ico: str = "12345678",
    g: str = "500",
    p: str = "300",
    t: str = "200",
    period_end: str = "2023-12-31",
    period_role: str = "current",
    filing_id: str = "F001",
    form_version: str = "full",
) -> list[dict[str, str]]:
    rows = [
        _row(
            ico=ico,
            statement="income_statement",
            row_code="G",
            raw_value=g,
            period_end=period_end,
            period_role=period_role,
            filing_id=filing_id,
            form_version=form_version,
        ),
        _row(
            ico=ico,
            statement="income_statement",
            row_code="P",
            raw_value=p,
            period_end=period_end,
            period_role=period_role,
            filing_id=filing_id,
            form_version=form_version,
        ),
    ]
    if t:
        rows.append(
            _row(
                ico=ico,
                statement="income_statement",
                row_code="T",
                raw_value=t,
                period_end=period_end,
                period_role=period_role,
                filing_id=filing_id,
                form_version=form_version,
            )
        )
    return rows


# ── helpers ──────────────────────────────────────────────────────────────


def _read_facts(out: Path):
    return pq.read_table(out / "facts.parquet").to_pylist()


def _read_checks(out: Path):
    return pq.read_table(out / "checks.parquet").to_pylist()


def _read_ratios(out: Path):
    return pq.read_table(out / "ratios.parquet").to_pylist()


def _read_coverage(out: Path):
    return pq.read_table(out / "coverage.parquet").to_pylist()


def _read_manifest(out: Path) -> dict[str, str]:
    rows = pq.read_table(out / "manifest.parquet").to_pylist()
    return {r["key"]: r["value"] for r in rows}


def _read_quarantine(out: Path) -> list[dict]:
    path = out / "quarantine.jsonl"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ── unit tests ───────────────────────────────────────────────────────────


class TestParseAmount:
    def test_normal(self):
        assert _parse_amount("1000", "1") == Decimal(1000)

    def test_multiplier(self):
        assert _parse_amount("5", "1000") == Decimal(5000)

    def test_blank_returns_none(self):
        assert _parse_amount("", "1") is None

    def test_whitespace_returns_none(self):
        assert _parse_amount("  ", "1") is None

    def test_invalid_returns_none(self):
        assert _parse_amount("abc", "1") is None

    def test_negative(self):
        assert _parse_amount("-50", "1") == Decimal(-50)

    def test_decimal(self):
        assert _parse_amount("12.34", "1") == Decimal("12.34")


class TestFactId:
    def test_deterministic(self):
        a = _fact_id(
            "CZ:123", "hash1", "p1:rA:c0", "A_current_net", "2023-12-31", "reported"
        )
        b = _fact_id(
            "CZ:123", "hash1", "p1:rA:c0", "A_current_net", "2023-12-31", "reported"
        )
        assert a == b

    def test_different_concept(self):
        a = _fact_id(
            "CZ:123", "hash1", "p1:rA:c0", "A_current_net", "2023-12-31", "reported"
        )
        b = _fact_id(
            "CZ:123", "hash1", "p1:rA:c0", "E_current_net", "2023-12-31", "reported"
        )
        assert a != b

    def test_with_parents(self):
        a = _fact_id("CZ:123", "h", "loc", "c", "p", "derived", ["x", "y"])
        b = _fact_id("CZ:123", "h", "loc", "c", "p", "derived", ["y", "x"])
        assert a != b


class TestLocator:
    def test_format(self):
        assert _locator("1", "A", "current_net") == "p1:rA:ccurrent_net"


class TestValidateRow:
    def test_valid_row(self):
        row = _row()
        errors = _validate_row(row, 2)
        assert errors == []

    def test_invalid_form_version(self):
        row = _row(form_version="bogus")
        errors = _validate_row(row, 2)
        assert any("form_version" in e for e in errors)

    def test_invalid_statement(self):
        row = _row(statement="cash_flow")
        errors = _validate_row(row, 2)
        assert any("statement" in e for e in errors)

    def test_invalid_status(self):
        row = _row(status="maybe")
        errors = _validate_row(row, 2)
        assert any("status" in e for e in errors)

    def test_observed_non_numeric(self):
        row = _row(status="observed", raw_value="not_a_number")
        errors = _validate_row(row, 2)
        assert any("invalid amount" in e for e in errors)

    def test_blank_status_allows_empty_value(self):
        row = _row(status="blank", raw_value="")
        errors = _validate_row(row, 2)
        assert errors == []

    def test_t_only_full_form(self):
        row = _row(
            statement="income_statement", row_code="T", form_version="small_abbreviated"
        )
        errors = _validate_row(row, 2)
        assert any("T only valid for full" in e for e in errors)

    def test_bs_wrong_row_code(self):
        row = _row(statement="balance_sheet", row_code="G")
        errors = _validate_row(row, 2)
        assert any("not in" in e for e in errors)

    def test_invalid_multiplier(self):
        row = _row(multiplier="-1")
        errors = _validate_row(row, 2)
        assert any("units" in e for e in errors)

    def test_invalid_scope(self):
        row = _row(scope="mixed")
        errors = _validate_row(row, 2)
        assert any("scope" in e for e in errors)


# ── integration tests ────────────────────────────────────────────────────


class TestImportCZBasic:
    def test_balanced_filing(self, tmp_path: Path):
        csv_path = tmp_path / "input.csv"
        out = tmp_path / "out"
        rows = _balanced_bs_rows() + _is_rows()
        _write_csv(csv_path, rows)
        rc = import_cz(csv_path, out)
        assert rc == 0

        facts = _read_facts(out)
        # 3 BS + 3 IS = 6 reported facts
        reported = [f for f in facts if f["origin"] == "reported"]
        assert len(reported) == 6

        # firm_id prefix
        assert all(f["firm_id"] == "CZ:12345678" for f in facts)

        # mapping version
        assert all(f["mapping_version"] == MAPPING_VERSION for f in facts)

        # checks: balance rule should pass (1000 == 600 + 400)
        checks = _read_checks(out)
        balance_checks = [c for c in checks if c["rule"] == "balance"]
        assert len(balance_checks) >= 1
        assert balance_checks[0]["result"] == "pass"

        # manifest
        manifest = _read_manifest(out)
        assert manifest["mapping_version"] == MAPPING_VERSION
        assert manifest["complete"] == "true"

        # quarantine empty
        q = _read_quarantine(out)
        assert q == []

    def test_derived_sales(self, tmp_path: Path):
        csv_path = tmp_path / "input.csv"
        out = tmp_path / "out"
        rows = _balanced_bs_rows() + _is_rows(g="500", p="300")
        _write_csv(csv_path, rows)
        rc = import_cz(csv_path, out)
        assert rc == 0

        facts = _read_facts(out)
        derived = [f for f in facts if f["origin"] == "derived"]
        assert len(derived) == 1
        assert derived[0]["concept"] == "sales"
        assert Decimal(derived[0]["amount"]) == Decimal(800)
        assert len(derived[0]["parent_fact_ids"]) == 2

    def test_no_derived_when_component_missing(self, tmp_path: Path):
        csv_path = tmp_path / "input.csv"
        out = tmp_path / "out"
        # Only G, no P
        rows = _balanced_bs_rows() + [
            _row(statement="income_statement", row_code="G", raw_value="500"),
        ]
        _write_csv(csv_path, rows)
        rc = import_cz(csv_path, out)
        assert rc == 0

        facts = _read_facts(out)
        derived = [f for f in facts if f["origin"] == "derived"]
        assert len(derived) == 0

    def test_no_derived_when_blank(self, tmp_path: Path):
        csv_path = tmp_path / "input.csv"
        out = tmp_path / "out"
        rows = _balanced_bs_rows() + [
            _row(statement="income_statement", row_code="G", raw_value="500"),
            _row(
                statement="income_statement", row_code="P", raw_value="", status="blank"
            ),
        ]
        _write_csv(csv_path, rows)
        rc = import_cz(csv_path, out)
        assert rc == 0

        facts = _read_facts(out)
        derived = [f for f in facts if f["origin"] == "derived"]
        assert len(derived) == 0

    def test_ratios_computed(self, tmp_path: Path):
        csv_path = tmp_path / "input.csv"
        out = tmp_path / "out"
        rows = _balanced_bs_rows(assets="1000", equity="600")
        _write_csv(csv_path, rows)
        rc = import_cz(csv_path, out)
        assert rc == 0

        ratios = _read_ratios(out)
        assert len(ratios) == 1
        assert Decimal(ratios[0]["ratio"]) == Decimal("0.6000")

    def test_zero_assets_no_ratio(self, tmp_path: Path):
        csv_path = tmp_path / "input.csv"
        out = tmp_path / "out"
        rows = _balanced_bs_rows(assets="0", equity="0", liabilities="0")
        _write_csv(csv_path, rows)
        rc = import_cz(csv_path, out)
        assert rc == 0

        ratios = _read_ratios(out)
        assert len(ratios) == 0


class TestImportCZValidation:
    def test_missing_columns(self, tmp_path: Path):
        csv_path = tmp_path / "bad.csv"
        out = tmp_path / "out"
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["ico", "period_end"])
            writer.writeheader()
            writer.writerow({"ico": "123", "period_end": "2023-12-31"})
        rc = import_cz(csv_path, out)
        assert rc == 2
        q = _read_quarantine(out)
        assert any(r["reason_code"] == "missing_columns" for r in q)

    def test_empty_file(self, tmp_path: Path):
        csv_path = tmp_path / "empty.csv"
        out = tmp_path / "out"
        csv_path.write_text("")
        rc = import_cz(csv_path, out)
        assert rc == 2

    def test_invalid_row_quarantined(self, tmp_path: Path):
        csv_path = tmp_path / "input.csv"
        out = tmp_path / "out"
        rows = [_row(form_version="bogus")]
        _write_csv(csv_path, rows)
        rc = import_cz(csv_path, out)
        assert rc == 2
        q = _read_quarantine(out)
        assert any(r["reason_code"] == "validation_error" for r in q)


class TestImportCZReconciliation:
    def test_balance_fail(self, tmp_path: Path):
        csv_path = tmp_path / "input.csv"
        out = tmp_path / "out"
        # A=1000, E=600, L=300 → residual 100 → fail
        rows = _balanced_bs_rows(assets="1000", equity="600", liabilities="300")
        _write_csv(csv_path, rows)
        rc = import_cz(csv_path, out)
        assert rc == 2

        checks = _read_checks(out)
        balance = [c for c in checks if c["rule"] == "balance"]
        assert len(balance) == 1
        assert balance[0]["result"] == "fail"
        assert Decimal(balance[0]["residual"]) == Decimal(100)

        q = _read_quarantine(out)
        assert any(r["reason_code"] == "reconciliation_fail" for r in q)

    def test_balance_unavailable_missing_component(self, tmp_path: Path):
        csv_path = tmp_path / "input.csv"
        out = tmp_path / "out"
        # Only A and E, no L
        rows = [
            _row(statement="balance_sheet", row_code="A", raw_value="1000"),
            _row(statement="balance_sheet", row_code="E", raw_value="600"),
        ]
        _write_csv(csv_path, rows)
        rc = import_cz(csv_path, out)
        assert rc == 0

        checks = _read_checks(out)
        balance = [c for c in checks if c["rule"] == "balance"]
        assert len(balance) == 1
        assert balance[0]["result"] == "unavailable"


class TestImportCZIdempotent:
    def test_double_run_same_hash(self, tmp_path: Path):
        csv_path = tmp_path / "input.csv"
        out1 = tmp_path / "out1"
        out2 = tmp_path / "out2"
        rows = _balanced_bs_rows() + _is_rows()
        _write_csv(csv_path, rows)

        import_cz(csv_path, out1)
        import_cz(csv_path, out2)

        m1 = _read_manifest(out1)
        m2 = _read_manifest(out2)
        assert m1["facts_hash"] == m2["facts_hash"]
        assert m1["checks_hash"] == m2["checks_hash"]


class TestImportCZCoverage:
    def test_coverage_from_input(self, tmp_path: Path):
        csv_path = tmp_path / "input.csv"
        out = tmp_path / "out"
        rows = _balanced_bs_rows(ico="00000111") + _balanced_bs_rows(ico="00000222")
        _write_csv(csv_path, rows)
        rc = import_cz(csv_path, out)
        assert rc == 0

        coverage = _read_coverage(out)
        icos = {c["ico"] for c in coverage}
        assert "00000111" in icos
        assert "00000222" in icos
        assert all(c["has_filing"] for c in coverage)

    def test_coverage_with_sample_nonfilers(self, tmp_path: Path):
        csv_path = tmp_path / "input.csv"
        sample_path = tmp_path / "sample.csv"
        out = tmp_path / "out"

        rows = _balanced_bs_rows(ico="00000111")
        _write_csv(csv_path, rows)

        with open(sample_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=["ico", "year", "industry", "size_band"]
            )
            writer.writeheader()
            writer.writerow(
                {"ico": "00000111", "year": "2023", "industry": "C", "size_band": "S"}
            )
            writer.writerow(
                {"ico": "00000999", "year": "2023", "industry": "C", "size_band": "M"}
            )

        rc = import_cz(csv_path, out, sample=sample_path)
        assert rc == 0

        coverage = _read_coverage(out)
        by_ico = {c["ico"]: c for c in coverage}
        assert by_ico["00000111"]["has_filing"] is True
        assert by_ico["00000999"]["has_filing"] is False


class TestImportCZMultiCurrency:
    def test_eur_multiplier(self, tmp_path: Path):
        csv_path = tmp_path / "input.csv"
        out = tmp_path / "out"
        rows = _balanced_bs_rows(
            assets="100", equity="60", liabilities="40", currency="EUR", multiplier="1"
        )
        _write_csv(csv_path, rows)
        rc = import_cz(csv_path, out)
        assert rc == 0

        facts = _read_facts(out)
        a_fact = next(f for f in facts if f["concept"] == "assets")
        assert a_fact["currency"] == "EUR"
        assert Decimal(a_fact["amount"]) == Decimal(100)


class TestImportCZPriorPeriod:
    def test_prior_period_facts(self, tmp_path: Path):
        csv_path = tmp_path / "input.csv"
        out = tmp_path / "out"
        rows = _balanced_bs_rows(
            period_role="current", period_end="2023-12-31"
        ) + _balanced_bs_rows(period_role="prior", period_end="2022-12-31")
        _write_csv(csv_path, rows)
        rc = import_cz(csv_path, out)
        assert rc == 0

        facts = _read_facts(out)
        current = [f for f in facts if f["period_role"] == "current"]
        prior = [f for f in facts if f["period_role"] == "prior"]
        assert len(current) == 3
        assert len(prior) == 3

        checks = _read_checks(out)
        assert len(checks) == 2  # one per period


class TestImportCZSmallAbbreviated:
    def test_small_abbreviated_no_t_row(self, tmp_path: Path):
        csv_path = tmp_path / "input.csv"
        out = tmp_path / "out"
        rows = _balanced_bs_rows(form_version="small_abbreviated") + _is_rows(
            form_version="small_abbreviated", t=""
        )
        # Remove T row since small_abbreviated doesn't allow it
        rows = [r for r in rows if r["statement"] == "balance_sheet"]
        _write_csv(csv_path, rows)
        rc = import_cz(csv_path, out)
        assert rc == 0

        facts = _read_facts(out)
        assert all(f["template_id"] == "small_abbreviated" for f in facts)


class TestImportCZMicroAbbreviated:
    def test_micro_abbreviated(self, tmp_path: Path):
        csv_path = tmp_path / "input.csv"
        out = tmp_path / "out"
        rows = _balanced_bs_rows(form_version="micro_abbreviated")
        _write_csv(csv_path, rows)
        rc = import_cz(csv_path, out)
        assert rc == 0

        facts = _read_facts(out)
        assert all(f["template_id"] == "micro_abbreviated" for f in facts)


def test_profile_coverage_and_equivalent_currency(tmp_path):
    fixture = Path(__file__).parent / "fixtures/cz"
    assert import_cz(fixture / "cells.csv", tmp_path, fixture / "sample.csv") == 0
    assert {r["disclosure"] for r in _read_coverage(tmp_path)} == {
        "full",
        "micro_abbreviated",
        "small_abbreviated",
        "",
    }
    assert not any(
        f["concept"] == "liabilities_cz" and f["template_id"] == "micro_abbreviated"
        for f in _read_facts(tmp_path)
    )
    eur = tmp_path / "eur.csv"
    _write_csv(
        eur,
        _balanced_bs_rows(assets="100", equity="40", liabilities="60", currency="EUR"),
    )
    assert import_cz(eur, tmp_path / "eur") == 0
    assert (
        _read_ratios(tmp_path / "eur")[0]["ratio"] == _read_ratios(tmp_path)[0]["ratio"]
    )
