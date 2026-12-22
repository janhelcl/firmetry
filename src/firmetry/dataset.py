"""Firmetry dataset – leakage-safe example generation for benchmark v1."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1"
SPLIT_VERSION = "firmetry-v1"

ALLOWED_CONCEPTS = {
    "coarse": {"assets", "equity"},
    "rich": {"assets", "equity", "inventories", "short_term_receivables"},
}
FORECAST = {
    "sales",
    "goods_sales",
    "product_sales",
    "service_sales",
    "net_turnover_sk",
    "product_service_sales",
}
VALID_STATUSES = {
    "observed",
    "blank",
    "undisclosed",
    "aggregated",
    "inapplicable",
    "unknown",
}
VALID_PERIOD_ROLES = {"current", "comparative"}

# ---------------------------------------------------------------------------
# Split assignment
# ---------------------------------------------------------------------------


def split_for(firm_id: str) -> str:
    """Deterministic split from firm identifier.

    Hash ``firmetry-v1|CC:ICO``, first 8 bytes as unsigned big-endian, mod 100.
    0-69 train, 70-84 validation, 85-99 test.
    """
    raw = f"{SPLIT_VERSION}|{firm_id}".encode()
    digest = hashlib.sha256(raw).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    if bucket <= 69:
        return "train"
    if bucket <= 84:
        return "validation"
    return "test"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _year(dt_str: str) -> int:
    return int(dt_str[:4])


def _is_observed(fact: dict[str, Any]) -> bool:
    return fact.get("status") == "observed" and fact.get("amount") is not None


def _amount(fact: dict[str, Any]) -> float | None:
    if _is_observed(fact):
        return float(fact["amount"])
    return None


def _select_vintage(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep latest eligible version per (firm, period_end, concept).

    Prefer current over comparative within equal vintages.
    Reject unresolved conflicts (same vintage, different amounts).
    """
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for f in facts:
        key = (f["firm_id"], f["period_end"], f["concept"])
        groups.setdefault(key, []).append(f)

    selected: list[dict[str, Any]] = []
    for group in groups.values():
        # Group by vintage (available_at or filed_on)
        by_vintage: dict[str, list[dict[str, Any]]] = {}
        for f in group:
            v = f.get("available_at") or f.get("retrieved_at") or ""
            by_vintage.setdefault(v, []).append(f)

        latest_vintage = max(by_vintage.keys())
        candidates = by_vintage[latest_vintage]

        candidates = [
            f for f in candidates if f["period_role"] == "current"
        ] or candidates
        if len({(f["status"], f["amount"]) for f in candidates}) == 1:
            selected.append(min(candidates, key=lambda f: f["fact_id"]))
    return selected


def _build_tokens(
    firm_facts: list[dict[str, Any]],
    mask: str,
    target_year: int,
    scale: float,
    task: str,
) -> list[list[Any]]:
    """Build token list from allowlisted concepts after masking."""
    tokens: list[list[Any]] = []
    for f in firm_facts:
        concept = f["concept"]
        period_end = f.get("period_end", "")
        if not period_end:
            continue
        year = _year(period_end)
        offset = year - target_year
        if offset < -4 or offset > 0:
            continue

        amount = _amount(f)
        scaled = amount / scale if amount is not None else None

        tokens.append(
            [
                concept,
                f.get("statement", ""),
                offset,
                f.get("period_role", "current"),
                f.get("status", "unknown"),
                scaled,
            ]
        )

    tokens.sort(key=lambda t: (t[2], t[0], t[3]))
    return tokens


def _compute_scale(firm_facts: list[dict[str, Any]], target_year: int) -> float | None:
    """Get assets at target_year (current, observed, positive)."""
    for f in firm_facts:
        if (
            f["concept"] == "assets"
            and f.get("period_role") == "current"
            and _year(f.get("period_end", "")) == target_year
            and _is_observed(f)
            and float(f["amount"]) > 0
        ):
            return float(f["amount"])
    return None


def _make_example_id(firm_id: str, task: str, target_year: int, mask: str) -> str:
    raw = f"{firm_id}|{task}|{target_year}|{mask}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_examples(
    facts: list[dict[str, Any]],
    task: str,
    mask: str = "coarse",
    *,
    cutoff: date | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build leakage-safe examples from normalized facts.

    Parameters
    ----------
    facts : list[dict]
        Normalized facts (from pyarrow to_pylist).
    task : str
        ``"R"`` (reconstruct sales) or ``"F"`` (forecast next-year sales).
    mask : str
        ``"coarse"`` or ``"rich"``.
    cutoff : date, optional
        Maximum available_at date for vintage selection.

    Returns
    -------
    tuple[list[dict], list[dict]]
        (examples, exclusions)
    """
    if task not in ("R", "F"):
        raise ValueError(f"Invalid task {task!r}; expected 'R' or 'F'")
    if mask not in ALLOWED_CONCEPTS:
        raise ValueError(
            f"Invalid mask {mask!r}; expected one of {list(ALLOWED_CONCEPTS)}"
        )

    exclusions: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []

    # Validate input
    for f in facts:
        if f.get("status") not in VALID_STATUSES:
            exclusions.append(
                {
                    "firm_id": f.get("firm_id", ""),
                    "reason": "invalid_status",
                    "detail": f.get("status"),
                }
            )

    # Filter to valid facts
    valid_facts = [
        f for f in facts if f.get("status") in VALID_STATUSES and f.get("firm_id")
    ]

    # Derive sales from components
    all_facts = [
        f for f in valid_facts if f.get("available_at") or f.get("retrieved_at")
    ]
    if cutoff is not None:
        all_facts = [
            f
            for f in all_facts
            if str(f.get("available_at") or f["retrieved_at"])[:10]
            <= cutoff.isoformat()
        ]
    by_firm: dict[str, list[dict[str, Any]]] = {}
    for f in all_facts:
        by_firm.setdefault(f["firm_id"], []).append(f)

    # Build examples per firm
    for firm_id, firm_facts in sorted(by_firm.items()):
        # Determine target year: latest year with observed assets
        asset_years = sorted(
            {
                _year(f["period_end"])
                for f in firm_facts
                if f["concept"] == "assets"
                and _is_observed(f)
                and f.get("period_role") == "current"
            },
            reverse=True,
        )
        if not asset_years:
            exclusions.append({"firm_id": firm_id, "reason": "no_assets", "detail": ""})
            continue

        split = split_for(firm_id)
        allowed = ALLOWED_CONCEPTS[mask] | (FORECAST if task == "F" else set())

        def vintage(f):
            return f.get("available_at") or f["retrieved_at"]

        for anchor in asset_years:
            target_year = anchor + int(task == "F")
            fail = {"firm_id": firm_id, "year": target_year}
            if (split == "train" and target_year > 2022) or (
                split != "train"
                and target_year != {"validation": 2023, "test": 2024}[split]
            ):
                exclusions.append(fail | {"reason": "outside_split_year"})
                continue
            asof = min(
                vintage(f)
                for f in firm_facts
                if f["concept"] == "assets"
                and f["period_role"] == "current"
                and _year(f["period_end"]) == anchor
                and _is_observed(f)
            )
            visible = _select_vintage(
                [
                    f
                    for f in firm_facts
                    if f["concept"] in allowed
                    and anchor - 4 <= _year(f["period_end"]) <= anchor
                    and vintage(f) <= asof
                    and (
                        task == "F"
                        or (
                            f.get("origin", "reported") == "reported"
                            and f.get("statement") not in ("income", "income_statement")
                        )
                    )
                ]
            )
            scale = _compute_scale(visible, anchor)
            labels = _select_vintage(
                [
                    f
                    for f in firm_facts
                    if f["concept"] == "sales"
                    and f["period_role"] == "current"
                    and _year(f["period_end"]) == target_year
                ]
            )
            if (
                not scale
                or not labels
                or not _is_observed(labels[0])
                or labels[0]["amount"] < 0
            ):
                exclusions.append(fail | {"reason": "missing_scale_or_invalid_label"})
                continue
            label = labels[0]
            if (task == "F" and vintage(label) <= asof) or any(
                f.get("currency") != label.get("currency") for f in visible
            ):
                exclusions.append(fail | {"reason": "invalid_vintage_or_units"})
                continue
            target = float(label["amount"]) / scale
            tokens = _build_tokens(visible, mask, anchor, scale, task)
            source_ids = sorted(f["fact_id"] for f in visible)
            target_ids = [label["fact_id"]]
            industry = size = "unknown"
            example: dict[str, Any] = {
                "example_id": _make_example_id(firm_id, task, target_year, mask),
                "firm_id": firm_id,
                "split": split_for(firm_id),
                "task": task,
                "mask": mask,
                "cutoff": str(asof),
                "target_year": target_year,
                "source_fact_ids": source_ids,
                "target_ids": target_ids,
                "scale": scale,
                "target": target,
                "currency": label.get("currency", "unknown"),
                "tokens": tokens,
                "industry": industry,
                "size": size,
            }
            examples.append(example)

    return examples, exclusions


def write_manifests(
    out: Path,
    examples: list[dict[str, Any]],
    exclusions: list[dict[str, Any]],
) -> dict[str, str]:
    """Write immutable example and exclusion manifests with content hashes.

    Returns
    -------
    dict mapping manifest name to its SHA-256 hash.
    """
    out.mkdir(parents=True, exist_ok=True)

    # Sort examples deterministically
    for key, values in {
        "split": {e["firm_id"]: e["split"] for e in examples},
        "mask": {
            e["task"] + ":" + e["mask"]: sorted(
                ALLOWED_CONCEPTS[e["mask"]] | (FORECAST if e["task"] == "F" else set())
            )
            for e in examples
        },
    }.items():
        payload = json.dumps(values, sort_keys=True)
        with (out / f"{key}_manifest.json").open("x") as stream:
            json.dump(
                {
                    "version": SPLIT_VERSION,
                    "hash": hashlib.sha256(payload.encode()).hexdigest(),
                    "data": values,
                },
                stream,
            )
    sorted_examples = sorted(examples, key=lambda e: e["example_id"])
    sorted_exclusions = sorted(
        exclusions, key=lambda e: (e.get("firm_id", ""), e.get("reason", ""))
    )

    # Write examples manifest
    examples_payload = json.dumps(
        {
            "schema_version": SCHEMA_VERSION,
            "split_version": SPLIT_VERSION,
            "examples": sorted_examples,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    examples_hash = hashlib.sha256(examples_payload.encode()).hexdigest()
    examples_path = out / "examples_manifest.json"
    examples_path.write_text(
        json.dumps(
            {
                "hash": examples_hash,
                "count": len(sorted_examples),
                "data": sorted_examples,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Write exclusions manifest
    exclusions_payload = json.dumps(
        {"schema_version": SCHEMA_VERSION, "exclusions": sorted_exclusions},
        sort_keys=True,
        ensure_ascii=False,
    )
    exclusions_hash = hashlib.sha256(exclusions_payload.encode()).hexdigest()
    exclusions_path = out / "exclusions_manifest.json"
    exclusions_path.write_text(
        json.dumps(
            {
                "hash": exclusions_hash,
                "count": len(sorted_exclusions),
                "data": sorted_exclusions,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return {
        "examples_manifest.json": examples_hash,
        "exclusions_manifest.json": exclusions_hash,
    }
