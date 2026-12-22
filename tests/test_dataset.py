"""Tests for firmetry.dataset – leakage-safe example generation (F04)."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import pytest

from firmetry.dataset import (
    SPLIT_VERSION,
    build_examples,
    split_for,
    write_manifests,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fact(
    firm_id: str = "SK:00000001",
    concept: str = "assets",
    amount: float | None = 100_000.0,
    period_end: str = "2022-12-31",
    period_start: str = "2022-01-01",
    period_role: str = "current",
    status: str = "observed",
    statement: str = "balance_sheet",
    currency: str = "EUR",
    multiplier: int = 1,
    available_at: str = "2023-06-15",
    filed_on: str = "2023-06-15",
    source_hash: str = "abc123",
    source_locator: str = "row:10",
    template_id: str = "699",
    filing_id: str = "F1",
    report_id: str = "R1",
    origin: str = "reported",
    mapping_version: str = "1",
    **extra: object,
) -> dict:
    base: dict = {
        "fact_id": f"{firm_id}-{concept}-{period_end}",
        "firm_id": firm_id,
        "concept": concept,
        "amount": amount,
        "period_start": period_start,
        "period_end": period_end,
        "period_role": period_role,
        "status": status,
        "statement": statement,
        "currency": currency,
        "multiplier": multiplier,
        "available_at": available_at,
        "filed_on": filed_on,
        "source_hash": source_hash,
        "source_locator": source_locator,
        "template_id": template_id,
        "filing_id": filing_id,
        "report_id": report_id,
        "origin": origin,
        "mapping_version": mapping_version,
        "raw_value": str(amount) if amount is not None else "",
    }
    base.update(extra)
    return base


def _sales_components(
    firm_id: str = "SK:00000001",
    year: int = 2022,
    merch: float = 50_000.0,
    own: float = 30_000.0,
    svc: float = 20_000.0,
) -> list[dict]:
    pe = f"{year}-12-31"
    ps = f"{year}-01-01"
    return [
        _fact(
            firm_id, "merchandise_sales", merch, pe, ps, statement="income_statement"
        ),
        _fact(firm_id, "own_products_sales", own, pe, ps, statement="income_statement"),
        _fact(firm_id, "services_sales", svc, pe, ps, statement="income_statement"),
    ]


def _full_firm(
    firm_id: str = "SK:00000001",
    years: list[int] | None = None,
    assets: float = 100_000.0,
    sales_total: float = 200_000.0,
) -> list[dict]:
    """Generate a minimal firm with balance sheet + sales for multiple years."""
    if years is None:
        years = [2020, 2021, 2022]
    facts: list[dict] = []
    for y in years:
        pe = f"{y}-12-31"
        ps = f"{y}-01-01"
        avail = f"{y + 1}-06-15"
        facts.append(
            _fact(firm_id, "assets", assets, pe, ps, available_at=avail, filed_on=avail)
        )
        facts.append(
            _fact(
                firm_id,
                "equity",
                assets * 0.6,
                pe,
                ps,
                available_at=avail,
                filed_on=avail,
            )
        )
        facts.append(
            _fact(
                firm_id,
                "sales",
                sales_total,
                pe,
                ps,
                statement="income_statement",
                available_at=avail,
                filed_on=avail,
            )
        )
        facts.extend(
            _sales_components(
                firm_id, y, sales_total / 3, sales_total / 3, sales_total / 3
            )
        )
    return facts


# ---------------------------------------------------------------------------
# split_for
# ---------------------------------------------------------------------------


class TestSplitFor:
    def test_deterministic(self):
        assert split_for("CZ:12345678") == split_for("CZ:12345678")

    def test_known_bucket(self):
        raw = f"{SPLIT_VERSION}|CZ:12345678".encode()
        digest = hashlib.sha256(raw).digest()
        bucket = int.from_bytes(digest[:8], "big") % 100
        expected = (
            "train" if bucket <= 69 else ("validation" if bucket <= 84 else "test")
        )
        assert split_for("CZ:12345678") == expected

    def test_all_buckets_valid(self):
        for i in range(200):
            s = split_for(f"FIRM:{i}")
            assert s in ("train", "validation", "test")

    def test_distribution(self):
        counts = {"train": 0, "validation": 0, "test": 0}
        for i in range(1000):
            counts[split_for(f"FIRM:{i}")] += 1
        assert counts["train"] > 0
        assert counts["validation"] > 0
        assert counts["test"] > 0


# ---------------------------------------------------------------------------
# build_examples – basic
# ---------------------------------------------------------------------------


class TestBuildExamplesBasic:
    def test_invalid_task_raises(self):
        with pytest.raises(ValueError, match="Invalid task"):
            build_examples([], "X")

    def test_invalid_mask_raises(self):
        with pytest.raises(ValueError, match="Invalid mask"):
            build_examples([], "R", mask="bad")

    def test_empty_facts(self):
        examples, exclusions = build_examples([], "R")
        assert examples == []
        assert exclusions == []

    def test_no_assets_exclusion(self):
        facts = [_fact(concept="equity", amount=50_000.0)]
        examples, exclusions = build_examples(facts, "R")
        assert len(examples) == 0
        assert any(e["reason"] == "no_assets" for e in exclusions)


class TestTokensAndMasking:
    def test_R_masks_sales(self):
        facts = _full_firm()
        examples, _ = build_examples(facts, "R")
        concepts_in_tokens = {t[0] for t in examples[0]["tokens"]}
        masked = {"sales", "net_turnover", "goods_sales"}
        assert concepts_in_tokens.isdisjoint(masked)

    def test_coarse_excludes_inventories(self):
        facts = _full_firm()
        facts.append(
            _fact(concept="inventories", amount=10_000.0, statement="balance_sheet")
        )
        examples, _ = build_examples(facts, "R", mask="coarse")
        concepts_in_tokens = {t[0] for t in examples[0]["tokens"]}
        assert "inventories" not in concepts_in_tokens

    def test_rich_includes_inventories(self):
        facts = _full_firm()
        facts.append(
            _fact(concept="inventories", amount=10_000.0, statement="balance_sheet")
        )
        examples, _ = build_examples(facts, "R", mask="rich")
        concepts_in_tokens = {t[0] for t in examples[0]["tokens"]}
        assert "inventories" in concepts_in_tokens

    def test_year_offset_range(self):
        facts = _full_firm(years=[2018, 2019, 2020, 2021, 2022])
        examples, _ = build_examples(facts, "R")
        offsets = {t[2] for t in examples[0]["tokens"]}
        assert all(-4 <= o <= 0 for o in offsets)

    def test_token_structure(self):
        facts = _full_firm()
        examples, _ = build_examples(facts, "R")
        for token in examples[0]["tokens"]:
            assert len(token) == 6
            concept, stmt, offset, role, status, scaled = token
            assert isinstance(concept, str)
            assert isinstance(stmt, str)
            assert isinstance(offset, int)
            assert isinstance(role, str)
            assert isinstance(status, str)
            assert scaled is None or isinstance(scaled, float)


class TestLeakage:
    def test_hidden_sales_no_effect_on_tokens_R(self):
        """Changing hidden sales must not alter serialized model inputs for R."""
        facts_a = _full_firm(sales_total=200_000.0)
        facts_b = _full_firm(sales_total=999_999.0)
        ex_a, _ = build_examples(facts_a, "R")
        ex_b, _ = build_examples(facts_b, "R")
        tokens_a = json.dumps(ex_a[0]["tokens"], sort_keys=True)
        tokens_b = json.dumps(ex_b[0]["tokens"], sort_keys=True)
        assert tokens_a == tokens_b

    def test_hidden_sales_aliases_no_effect_R(self):
        """Changing sales components must not alter tokens for R."""
        facts_a = _full_firm(sales_total=200_000.0)
        facts_b = _full_firm(sales_total=200_000.0)
        # Replace components in facts_b with different values
        for f in facts_b:
            if f["concept"] in (
                "merchandise_sales",
                "own_products_sales",
                "services_sales",
            ):
                f["amount"] = 999_999.0
        ex_a, _ = build_examples(facts_a, "R")
        ex_b, _ = build_examples(facts_b, "R")
        tokens_a = json.dumps(ex_a[0]["tokens"], sort_keys=True)
        tokens_b = json.dumps(ex_b[0]["tokens"], sort_keys=True)
        assert tokens_a == tokens_b

    def test_source_fact_ids_exclude_masked(self):
        facts = _full_firm()
        examples, _ = build_examples(facts, "R")
        ex = examples[0]
        assert set(ex["source_fact_ids"]).isdisjoint(
            {f["fact_id"] for f in facts if f["concept"] == "sales"}
        )

    def test_future_restatement_not_in_prior_snapshot(self):
        """A restatement with later available_at should not leak into earlier vintage."""
        facts = _full_firm(years=[2022])
        # Add a restated version with later available_at
        restated = _fact(
            concept="assets",
            amount=999_999.0,
            period_end="2022-12-31",
            available_at="2024-01-01",
            filed_on="2024-01-01",
        )
        facts.append(restated)
        # With cutoff before restatement, should use original
        examples, _ = build_examples(facts, "R", cutoff=date(2023, 7, 1))
        assert len(examples) == 1
        assert examples[0]["scale"] == 100_000.0

    def test_disjoint_firm_sets_in_splits(self):
        """Different firms get deterministic, stable splits."""
        firm_ids = [f"FIRM:{i}" for i in range(50)]
        splits = {fid: split_for(fid) for fid in firm_ids}
        # Verify determinism
        for fid in firm_ids:
            assert splits[fid] == split_for(fid)


# ---------------------------------------------------------------------------
# Vintage selection
# ---------------------------------------------------------------------------


class TestWriteManifests:
    def test_creates_files(self, tmp_path: Path):
        facts = _full_firm()
        examples, exclusions = build_examples(facts, "R")
        hashes = write_manifests(tmp_path / "out", examples, exclusions)
        assert "examples_manifest.json" in hashes
        assert "exclusions_manifest.json" in hashes
        assert (tmp_path / "out" / "examples_manifest.json").exists()
        assert (tmp_path / "out" / "exclusions_manifest.json").exists()

    def test_deterministic_hashes(self, tmp_path: Path):
        facts = _full_firm()
        examples, exclusions = build_examples(facts, "R")
        h1 = write_manifests(tmp_path / "a", examples, exclusions)
        h2 = write_manifests(tmp_path / "b", examples, exclusions)
        assert h1 == h2

    def test_manifest_content(self, tmp_path: Path):
        facts = _full_firm()
        examples, exclusions = build_examples(facts, "R")
        write_manifests(tmp_path / "out", examples, exclusions)
        data = json.loads((tmp_path / "out" / "examples_manifest.json").read_text())
        assert data["hash"]
        assert data["count"] == 3
        assert data["data"][0]["firm_id"] == "SK:00000001"


# ---------------------------------------------------------------------------
# Multiple firms
# ---------------------------------------------------------------------------
