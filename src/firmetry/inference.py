"""Inference module for Firmetry sales prediction.

Public API
----------
predict_sales(examples, checkpoint, manifest_hash, out) -> list[dict]

Each example is a plain dict with keys:
    firm_id, task (R|F), target_year, scale, currency, cutoff,
    mask, example_id, tokens, optional target (never used).

Returns a list of prediction dicts and writes predictions.parquet.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .dataset import ALLOWED_CONCEPTS, FORECAST
from .model import load_model

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_TASKS: frozenset[str] = frozenset({"R", "F"})
VALID_CURRENCIES: frozenset[str] = frozenset({"CZK", "EUR"})
QUANTILE_NAMES: tuple[str, str, str] = ("q10", "q50", "q90")
SUPPORTED_QUANTILES: tuple[float, float, float] = (0.10, 0.50, 0.90)

# ---------------------------------------------------------------------------
# Arrow schema (single source of truth)
# ---------------------------------------------------------------------------

_SCHEMA = pa.schema(
    [
        ("example_id", pa.string()),
        ("firm_id", pa.string()),
        ("task", pa.string()),
        ("target_year", pa.int32()),
        ("concept", pa.string()),
        ("cutoff", pa.string()),
        ("currency", pa.string()),
        ("q10", pa.float64()),
        ("q50", pa.float64()),
        ("q90", pa.float64()),
        ("checkpoint_id", pa.string()),
        ("manifest_hash", pa.string()),
        ("mask_version", pa.string()),
        ("estimate_status", pa.string()),
        ("unsupported_reason", pa.string()),
    ]
)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _checkpoint_sha256(path: Path) -> str:
    """Return hex-digest of the checkpoint file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_example(ex: dict[str, Any]) -> str | None:
    """Return an unsupported-reason string, or *None* when the example is valid."""
    # --- required keys ---
    required = {
        "firm_id",
        "task",
        "target_year",
        "scale",
        "currency",
        "cutoff",
        "mask",
        "example_id",
        "tokens",
    }
    missing = required - ex.keys()
    if missing:
        return f"missing keys: {sorted(missing)}"

    # --- task ---
    if ex["task"] not in VALID_TASKS:
        return f"unknown task: {ex['task']!r}"

    # --- scale ---
    scale = ex["scale"]
    if not isinstance(scale, (int, float)) or isinstance(scale, bool):
        return "scale is not numeric"
    if not math.isfinite(float(scale)) or float(scale) <= 0.0:
        return f"invalid scale: {scale}"

    # --- currency ---
    if ex["currency"] not in VALID_CURRENCIES:
        return f"unknown currency: {ex['currency']!r}"

    # --- tokens ---
    if not isinstance(ex["tokens"], list) or len(ex["tokens"]) == 0:
        return "tokens must be a non-empty list"

    if not isinstance(ex["mask"], str) or ex["mask"] not in ALLOWED_CONCEPTS:
        return "unknown mask"
    allowed = ALLOWED_CONCEPTS[ex["mask"]] | (FORECAST if ex["task"] == "F" else set())
    if any(
        len(t) != 6 or t[0] not in allowed or t[2] not in range(-4, 1)
        for t in ex["tokens"]
    ):
        return "unsupported or masked concept"
    if not any(t[0] == "assets" and t[2] == 0 and t[5] == 1 for t in ex["tokens"]):
        return "missing scale anchor"
    # --- target_year ---
    ty = ex["target_year"]
    if not isinstance(ty, int) or isinstance(ty, bool):
        return "target_year must be an integer"

    return None


def _run_predictor(
    predictor: Any,
    ex: dict[str, Any],
) -> tuple[float, float, float]:
    """Invoke *predictor* and return (q10, q50, q90) in base currency units.

    The predictor is expected to accept a batch of examples and return a
    sequence of three (q10, q50, q90) values expressed as ratios to *scale*.
    """
    # Build a clean input dict – never forward the target.
    clean = {
        "firm_id": ex["firm_id"],
        "task": ex["task"],
        "target_year": ex["target_year"],
        "scale": float(ex["scale"]),
        "currency": ex["currency"],
        "cutoff": ex["cutoff"],
        "mask": ex["mask"],
        "example_id": ex["example_id"],
        "tokens": ex["tokens"],
    }
    result = predictor([clean])[0]
    q10_r, q50_r, q90_r = float(result[0]), float(result[1]), float(result[2])

    scale = float(ex["scale"])
    q10 = q10_r * scale
    q50 = q50_r * scale
    q90 = q90_r * scale

    # Enforce monotonicity (clamp to preserve ordering).
    q10 = min(q10, q50)
    q90 = max(q90, q50)

    return q10, q50, q90


def _make_row(
    ex: dict[str, Any],
    ckpt_id: str,
    mf_hash: str,
    mv: str,
    status: str,
    reason: str,
    q10: float | None = None,
    q50: float | None = None,
    q90: float | None = None,
) -> dict[str, Any]:
    return {
        "example_id": ex.get("example_id", ""),
        "firm_id": ex.get("firm_id", ""),
        "task": ex.get("task", ""),
        "target_year": ex.get("target_year")
        if type(ex.get("target_year")) is int
        else None,
        "concept": "sales",
        "cutoff": ex.get("cutoff", ""),
        "currency": ex.get("currency", ""),
        "q10": q10,
        "q50": q50,
        "q90": q90,
        "checkpoint_id": ckpt_id,
        "manifest_hash": mf_hash,
        "mask_version": mv,
        "estimate_status": status,
        "unsupported_reason": reason,
    }


def _rows_to_table(rows: list[dict[str, Any]]) -> pa.Table:
    """Convert a list of row dicts into a typed Arrow table."""
    arrays: list[pa.Array] = []
    for field in _SCHEMA:
        col = [r[field.name] for r in rows]
        arrays.append(pa.array(col, type=field.type))
    return pa.table(
        {f.name: a for f, a in zip(_SCHEMA, arrays, strict=True)},
        schema=_SCHEMA,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def predict_sales(
    examples: list[dict[str, Any]],
    checkpoint: Path,
    manifest_hash: str,
    out: Path,
) -> list[dict[str, Any]]:
    """Run sales prediction on *examples* and persist results.

    Parameters
    ----------
    examples:
        List of example dicts.  Each must contain ``firm_id``, ``task``
        (``"R"`` or ``"F"``), ``target_year``, ``scale`` (positive float),
        ``currency``, ``cutoff``, ``mask``, ``example_id`` and ``tokens``.
        An optional ``target`` key is **never** read.
    checkpoint:
        Path to a serialised model checkpoint.
    manifest_hash:
        Hash of the source manifest for provenance tracking.
    out:
        Directory (created if absent) where ``predictions.parquet`` is written.

    Returns
    -------
    list[dict]
        One dict per example with keys matching the Arrow schema.
    """
    checkpoint = Path(checkpoint)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    ckpt_id = _checkpoint_sha256(checkpoint)
    predictor = load_model(checkpoint)

    rows: list[dict[str, Any]] = []

    for ex in examples:
        # ---- validation ----------------------------------------------------
        reason = _validate_example(ex)
        mv = "v1-" + str(ex.get("mask", ""))

        if reason is not None:
            rows.append(
                _make_row(ex, ckpt_id, manifest_hash, mv, "unsupported", reason)
            )
            continue

        # ---- inference -----------------------------------------------------
        try:
            q10, q50, q90 = _run_predictor(predictor, ex)
        except Exception as exc:  # noqa: BLE001
            rows.append(
                _make_row(
                    ex,
                    ckpt_id,
                    manifest_hash,
                    mv,
                    "error",
                    f"runtime error: {exc}",
                )
            )
            continue

        # ---- sanity checks on outputs --------------------------------------
        if not all(math.isfinite(v) for v in (q10, q50, q90)):
            rows.append(
                _make_row(
                    ex,
                    ckpt_id,
                    manifest_hash,
                    mv,
                    "unsupported",
                    "non-finite prediction",
                )
            )
            continue

        rows.append(
            _make_row(
                ex,
                ckpt_id,
                manifest_hash,
                mv,
                "estimated",
                "",
                q10=q10,
                q50=q50,
                q90=q90,
            )
        )

    # ---- persist -----------------------------------------------------------
    table = _rows_to_table(rows)
    parquet_path = out / "predictions.parquet"
    pq.write_table(table, parquet_path)

    return rows
