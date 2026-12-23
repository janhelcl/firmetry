"""Tests for F01 – offline statement replay."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from firmetry.replay import replay

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "sk699"
CASE = json.loads(
    (Path(__file__).resolve().parent.parent / "specs" / "replay-case.json").read_text()
)
EXPECTED = CASE["expected"]
CLOCK = lambda: datetime(2024, 5, 1, 10, 0, 0, tzinfo=UTC)


# ── helpers ──────────────────────────────────────────────────────────────


def _run(tmp_path: Path, fixture_dir: Path = FIXTURES, clock=CLOCK) -> tuple[int, Path]:
    out = tmp_path / "out"
    rc = replay(fixture_dir, out, clock=clock)
    return rc, out


def _facts(out: Path) -> list[dict]:
    return pq.read_table(out / "facts.parquet").to_pylist()


def _checks(out: Path) -> list[dict]:
    return pq.read_table(out / "checks.parquet").to_pylist()


def _quarantine(out: Path) -> list[dict]:
    p = out / "quarantine.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def _manifest(out: Path) -> dict:
    return json.loads((out / "manifest.json").read_text())


def _mutate(tmp_path: Path, filename: str, mutate_fn) -> Path:
    """Copy fixture dir, apply *mutate_fn* to one JSON file, return new dir."""
    dst = tmp_path / "mutated"
    dst.mkdir()
    for f in FIXTURES.iterdir():
        obj = json.loads(f.read_text())
        if f.name == filename:
            obj = mutate_fn(obj)
        (dst / f.name).write_text(json.dumps(obj, ensure_ascii=False))
    return dst


def _find_fact(
    facts: list[dict], concept: str, period_role: str, origin: str = "reported"
) -> dict | None:
    for f in facts:
        if (
            f["concept"] == concept
            and f["period_role"] == period_role
            and f["origin"] == origin
        ):
            return f
    return None


def _current_role() -> str:
    return "current"


def _prior_role() -> str:
    return "prior"


# ── clean run ────────────────────────────────────────────────────────────


class TestCleanRun:
    def test_exit_code(self, tmp_path: Path):
        rc, _ = _run(tmp_path)
        assert rc == 0

    def test_artifacts_exist(self, tmp_path: Path):
        _, out = _run(tmp_path)
        for name in ("facts.parquet", "checks.parquet", "manifest.json"):
            assert (out / name).exists(), f"missing {name}"

    def test_manifest_counts(self, tmp_path: Path):
        _, out = _run(tmp_path)
        m = _manifest(out)
        assert m["counts"]["emitted"] == 40  # 38 mapped + 2 derived sales
        assert m["counts"]["failed"] == 0

    def test_manifest_has_logical_hashes(self, tmp_path: Path):
        _, out = _run(tmp_path)
        m = _manifest(out)
        assert "logical_hashes" in m
        assert "facts" in m["logical_hashes"]
        assert "checks" in m["logical_hashes"]

    def test_manifest_versions(self, tmp_path: Path):
        _, out = _run(tmp_path)
        m = _manifest(out)
        assert "mapping_version" in m or "schema_version" in m


# ── fact values ──────────────────────────────────────────────────────────


class TestFactValues:
    @pytest.fixture(autouse=True)
    def _load(self, tmp_path: Path):
        _, self.out = _run(tmp_path)
        self.facts = _facts(self.out)

    def test_firm_id(self):
        assert all(f["firm_id"] == EXPECTED["firm_id"] for f in self.facts)

    def test_current_assets(self):
        f = _find_fact(self.facts, "assets", _current_role())
        assert f is not None
        assert float(f["amount"]) == EXPECTED["current"]["assets"]

    def test_prior_assets(self):
        f = _find_fact(self.facts, "assets", _prior_role())
        assert f is not None
        assert float(f["amount"]) == EXPECTED["prior"]["assets"]

    def test_current_equity(self):
        f = _find_fact(self.facts, "equity", _current_role())
        assert f is not None
        assert float(f["amount"]) == EXPECTED["current"]["equity"]

    def test_prior_equity(self):
        f = _find_fact(self.facts, "equity", _prior_role())
        assert f is not None
        assert float(f["amount"]) == EXPECTED["prior"]["equity"]

    def test_inventories_zero_current(self):
        f = _find_fact(self.facts, "inventories", _current_role())
        assert f is not None
        assert float(f["amount"]) == 0
        assert f["status"] == "observed"

    def test_inventories_blank_prior(self):
        f = _find_fact(self.facts, "inventories", _prior_role())
        assert f is not None
        assert f["status"] == "blank"
        assert f["amount"] is None

    def test_derived_sales_current(self):
        f = _find_fact(self.facts, "sales", _current_role(), origin="derived")
        assert f is not None
        assert float(f["amount"]) == EXPECTED["current"]["sales"]

    def test_derived_sales_prior(self):
        f = _find_fact(self.facts, "sales", _prior_role(), origin="derived")
        assert f is not None
        assert float(f["amount"]) == EXPECTED["prior"]["sales"]

    def test_net_turnover_preserved(self):
        f = _find_fact(self.facts, "net_turnover_sk", _current_role())
        assert f is not None
        assert float(f["amount"]) == EXPECTED["current"]["net_turnover_sk"]

    def test_net_result_pl(self):
        f = _find_fact(self.facts, "net_result_pl", _current_role())
        assert f is not None
        assert float(f["amount"]) == EXPECTED["current"]["net_result_pl"]

    def test_period_dates(self):
        for f in self.facts:
            assert (
                f["period_end"] == EXPECTED["current_end"]
                or f["period_end"] == EXPECTED["prior_end"]
            )

    def test_currency(self):
        for f in self.facts:
            assert f["currency"] == "EUR"

    def test_origin_values(self):
        origins = {f["origin"] for f in self.facts}
        assert origins <= {"reported", "derived"}

    def test_status_values(self):
        valid = {
            "observed",
            "blank",
            "undisclosed",
            "aggregated",
            "inapplicable",
            "unknown",
        }
        for f in self.facts:
            assert f["status"] in valid

    def test_observed_has_amount(self):
        for f in self.facts:
            if f["status"] == "observed":
                assert f["amount"] is not None

    def test_blank_has_no_amount(self):
        for f in self.facts:
            if f["status"] == "blank":
                assert f["amount"] is None

    def test_fact_count(self):
        assert len(self.facts) == 40  # 38 mapped + 2 derived

    def test_no_duplicate_fact_ids(self):
        ids = [f["fact_id"] for f in self.facts]
        assert len(ids) == len(set(ids))

    def test_source_locator_present(self):
        for f in self.facts:
            assert f.get("source_locator") is not None


# ── reconciliation checks ───────────────────────────────────────────────


class TestChecks:
    @pytest.fixture(autouse=True)
    def _load(self, tmp_path: Path):
        _, self.out = _run(tmp_path)
        self.checks = _checks(self.out)

    def test_all_checks_pass(self):
        assert len(self.checks) == EXPECTED["checks_passed"]
        for c in self.checks:
            assert c["result"] == "pass"

    def test_check_rules(self):
        rules = {c["rule"] for c in self.checks}
        assert rules == {"Assets", "Funding", "Balance", "Result"}

    def test_two_periods(self):
        periods = {c["period_end"] for c in self.checks}
        assert len(periods) == 2

    def test_residual_zero(self):
        for c in self.checks:
            assert float(c["residual"]) == 0


# ── idempotency ──────────────────────────────────────────────────────────


class TestIdempotency:
    def test_identical_logical_hashes(self, tmp_path: Path):
        out1 = tmp_path / "run1"
        out2 = tmp_path / "run2"
        replay(FIXTURES, out1, clock=CLOCK)
        replay(FIXTURES, out2, clock=CLOCK)
        m1 = json.loads((out1 / "manifest.json").read_text())
        m2 = json.loads((out2 / "manifest.json").read_text())
        assert m1["logical_hashes"] == m2["logical_hashes"]

    def test_no_duplicate_records(self, tmp_path: Path):
        out = tmp_path / "out"
        replay(FIXTURES, out, clock=CLOCK)
        facts = _facts(out)
        ids = [f["fact_id"] for f in facts]
        assert len(ids) == len(set(ids))

    def test_different_clock_same_hashes(self, tmp_path: Path):
        out1 = tmp_path / "run1"
        out2 = tmp_path / "run2"
        replay(FIXTURES, out1, clock=CLOCK)
        replay(FIXTURES, out2, clock=lambda: datetime(2025, 1, 1, tzinfo=UTC))
        m1 = json.loads((out1 / "manifest.json").read_text())
        m2 = json.loads((out2 / "manifest.json").read_text())
        # logical hashes exclude timestamps
        assert m1["logical_hashes"] == m2["logical_hashes"]


# ── mutations ────────────────────────────────────────────────────────────


class TestMutations:
    def test_mutated_number_fails_funding(self, tmp_path: Path):
        """Increase current equity by 10 → Funding check fails, exit 2."""

        def bump_equity(obj):
            # report table index 1 = funding, row 80 is equity
            # data is flat: row 80, col 0 (current) → index (80-79)*2 + 0 = 2
            tbl = obj["obsah"]["tabulky"][1]
            idx = 2  # row 80, col 0
            tbl["data"][idx] = str(int(tbl["data"][idx]) + 10)
            return obj

        d = _mutate(tmp_path, "report.json", bump_equity)
        rc, out = _run(tmp_path, fixture_dir=d)
        assert rc == 2
        checks = _checks(out)
        funding = [c for c in checks if c["rule"] == "Funding"]
        assert any(c["result"] == "fail" for c in funding)
        assert [c["residual"] for c in funding if c["result"] == "fail"] == [-10]

    def test_reversed_period(self, tmp_path: Path):
        """Swap period dates → invalid_period, no facts for that report."""

        def reverse_period(obj):
            obj["obdobieOd"] = "2023-12"
            obj["obdobieDo"] = "2023-01"
            return obj

        d = _mutate(tmp_path, "filing.json", reverse_period)
        rc, out = _run(tmp_path, fixture_dir=d)
        assert rc == 2
        assert _quarantine(out)[0]["reason"] == "invalid_period"
        facts = _facts(out)
        assert len(facts) == 0

    def test_truncated_table(self, tmp_path: Path):
        """Truncate a data array → shape_mismatch, no facts for that report."""

        def truncate(obj):
            obj["obsah"]["tabulky"][0]["data"] = obj["obsah"]["tabulky"][0]["data"][:10]
            return obj

        d = _mutate(tmp_path, "report.json", truncate)
        rc, out = _run(tmp_path, fixture_dir=d)
        assert rc == 2
        assert _quarantine(out)[0]["reason"] == "shape_mismatch"
        facts = _facts(out)
        assert len(facts) == 0

    def test_unsupported_template(self, tmp_path: Path):
        """Change template ID → unsupported_template, no facts."""

        def change_template(obj):
            obj["idSablony"] = 999
            return obj

        d = _mutate(tmp_path, "report.json", change_template)
        rc, out = _run(tmp_path, fixture_dir=d)
        assert rc == 2
        assert _quarantine(out)[0]["reason"] == "unsupported_template"
        facts = _facts(out)
        assert len(facts) == 0


# ── edge cases ───────────────────────────────────────────────────────────


class TestEdgeCases:
    def test_missing_sales_component_yields_no_derived(self, tmp_path: Path):
        """Blank one sales component → derived sales not emitted."""

        def blank_service(obj):
            # income table index 2, row 5 col 0 → (5-1)*2+0 = 8
            obj["obsah"]["tabulky"][2]["data"][8] = ""
            return obj

        d = _mutate(tmp_path, "report.json", blank_service)
        _rc, out = _run(tmp_path, fixture_dir=d)
        facts = _facts(out)
        derived_sales = [
            f for f in facts if f["concept"] == "sales" and f["origin"] == "derived"
        ]
        assert [f["period_role"] for f in derived_sales] == ["prior"]

    def test_rounded_check_within_tolerance(self, tmp_path: Path):
        """Small residual within half-unit per operand → result 'Rounded'."""

        def tiny_residual(obj):
            # Add 0.3 to current assets (row 1, col 2 → (1-1)*4+2 = 2)
            tbl = obj["obsah"]["tabulky"][0]
            idx = 2
            tbl["data"][idx] = str(float(tbl["data"][idx]) + 0.3)
            return obj

        d = _mutate(tmp_path, "report.json", tiny_residual)
        _rc, out = _run(tmp_path, fixture_dir=d)
        checks = _checks(out)
        assets_checks = [c for c in checks if c["rule"] == "Assets"]
        assert any(c["result"] == "rounded" for c in assets_checks)

    def test_unavailable_check_incomplete_inputs(self, tmp_path: Path):
        """Blank a check input → check result Unavailable."""

        def blank_accruals(obj):
            # assets row 74 col 2 → (74-1)*4+2 = 294
            obj["obsah"]["tabulky"][0]["data"][294] = ""
            return obj

        d = _mutate(tmp_path, "report.json", blank_accruals)
        _rc, out = _run(tmp_path, fixture_dir=d)
        checks = _checks(out)
        assets_checks = [c for c in checks if c["rule"] == "Assets"]
        assert any(c["result"] == "unavailable" for c in assets_checks)

    def test_quarantine_empty_on_clean_run(self, tmp_path: Path):
        _, out = _run(tmp_path)
        q = _quarantine(out)
        assert len(q) == 0

    def test_manifest_completeness_flag(self, tmp_path: Path):
        _, out = _run(tmp_path)
        m = _manifest(out)
        assert m.get("complete") is True or m.get("completeness") == "complete"

    def test_facts_have_mapping_version(self, tmp_path: Path):
        _, out = _run(tmp_path)
        facts = _facts(out)
        for f in facts:
            assert "mapping_version" in f
            assert f["mapping_version"]  # non-empty

    def test_derived_sales_has_parent_fact_ids(self, tmp_path: Path):
        _, out = _run(tmp_path)
        facts = _facts(out)
        sales = [
            f for f in facts if f["concept"] == "sales" and f["origin"] == "derived"
        ]
        assert len(sales) == 2
        for s in sales:
            parents = s.get("parent_fact_ids")
            assert parents is not None
            assert len(parents) == 3  # goods + product + service


@pytest.mark.parametrize(
    "key,value",
    [("multiplier", 1000), ("mena", "CZK"), ("idUctovnejZavierky", 99), ("id", 2**63)],
)
def test_bad_metadata(tmp_path, key, value):
    d = _mutate(tmp_path, "report.json", lambda obj: obj | {key: value})
    rc, out = _run(tmp_path, d)
    assert rc == 2 and not _facts(out)


@pytest.mark.parametrize("raw", [".", "1.001", "0" * 31, "NaN", 1])
def test_bad_decimal(tmp_path, raw):
    def edit(obj):
        obj["obsah"]["tabulky"][0]["data"][2] = raw
        return obj

    d = _mutate(tmp_path, "report.json", edit)
    rc, out = _run(tmp_path, d)
    assert rc == 2 and not _facts(out)


@pytest.mark.parametrize("part", ["columns", "rows", "name"])
def test_mapping_drift(tmp_path, part):
    def edit(obj):
        table = obj["tabulky"][0]
        if part == "columns":
            table["columns"].reverse()
        elif part == "rows":
            table["riadky"][0]["cisloRiadku"] = 2
        else:
            table["nazov"]["sk"] = "other"
        return obj

    rc, out = _run(tmp_path, _mutate(tmp_path, "template.json", edit))
    assert rc == 2 and not _facts(out)
    assert _quarantine(out)[0]["reason"] == "shape_mismatch"


def test_first_witness(tmp_path):
    rc, out = _run(tmp_path)
    assert rc == 0
    assert set(_manifest(out)["source_hashes"]) == {
        "entity",
        "filing",
        "report",
        "template",
    }
    assert all(
        f["available_at"] == CASE["retrieved_at"] and f["filed_on"] == "2024-04-02"
        for f in _facts(out)
    )


def test_unreviewed_template_content(tmp_path):
    def edit(obj):
        obj["tabulky"][0]["riadky"][0]["nazov"] = {"sk": "Changed meaning"}
        return obj

    rc, out = _run(tmp_path, _mutate(tmp_path, "template.json", edit))
    assert rc == 2 and not _facts(out)
    assert _quarantine(out)[0]["reason"] == "template_drift"


def test_reordered_template_keys(tmp_path):
    def edit(obj):
        return dict(reversed(obj.items()))

    rc, out = _run(tmp_path, _mutate(tmp_path, "template.json", edit))
    assert rc == 0 and len(_facts(out)) == 40
    assert {f["mapping_version"] for f in _facts(out)} == {"sk-699-v3"}
