"""F03 – offline evidence gate for a reviewed Czech cell export.

The gate runs before ``firmetry cz import`` and answers one question: does every
cell in the reviewed export still point at bytes that exist locally, hash to the
recorded digest and cover the cited page, and does a reviewer stand behind each
cell?

Inputs

``--input``
    The reviewed cell CSV in the long format defined in ``docs/data.md`` and
    reused from :data:`firmetry.czech.REQUIRED_COLS`.
``--sources``
    A directory of authorized source documents named ``<sha256>.pdf``.
``--review``
    A separate review CSV. Each review event preserves the complete source
    cell row and adds ``reviewer``, ``reviewed_at``, ``extraction_method`` and
    ``extracted_at``. Timestamps are ISO-8601 with an offset.

Scope

Every check here is byte level and structural. A passing report states that the
referenced document exists, hashes to the recorded digest, is a PDF, declares a
page count covering the cited page, and has a complete review record. It states
nothing about whether the cited page shows the cited figure, whether the
disclosure satisfies the Accounting Act, whether a crosswalk label is correct or
whether any accounting identity holds. Those remain separate manual reviews.

Exit codes are 0 when every cell verifies, 2 for rejected evidence and 1 for
runtime errors. The report holds aggregate counts and input line numbers only,
never company identifiers, filing identifiers or document digests.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from .czech import (
    BS_ROWS,
    IS_ROWS,
    MAPPING_VERSION,
    REQUIRED_COLS,
    VALID_COL_ROLES,
    VALID_ROLES,
    VALID_STATEMENTS,
)

EXIT_OK = 0
EXIT_RUNTIME = 1
EXIT_VALIDATION = 2

SCHEMA_VERSION = "1"

ICO_RE = re.compile(r"[0-9]{8}")
PAGE_RE = re.compile(r"[1-9][0-9]*")
SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")

PDF_MAGIC = b"%PDF-"
MAGIC_WINDOW = 1024
#: Columns that tie a review row to one reviewed cell.
LINK_COLS = (
    "ico",
    "filing_id",
    "document_sha256",
    "page",
    "statement",
    "row_code",
    "column_role",
)
#: Required header of the review CSV: the link plus reviewer and extraction history.
REVIEW_COLS = tuple(sorted(REQUIRED_COLS)) + (
    "reviewer",
    "reviewed_at",
    "extraction_method",
    "extracted_at",
)
EXTRACTION_METHODS = frozenset(
    {
        "manual",
        "typed",
        "text_layer",
        "table_export",
        "ocr",
        "rekeyed",
    }
)
REPORT_NAME = "review_report.json"


def _link(row: dict[str, str]) -> tuple[str, ...]:
    return tuple((row.get(col) or "").strip() for col in LINK_COLS)


def _is_pdf(data: bytes) -> bool:
    return PDF_MAGIC in data[:MAGIC_WINDOW]


def _declared_page_count(data: bytes) -> int | None:
    try:
        reader = PdfReader(BytesIO(data), strict=True)
        return len(reader.pages) if not reader.is_encrypted else None
    except (PyPdfError, ValueError, TypeError, KeyError, IndexError, OSError):
        return None


def _tz_aware(value: str) -> bool:
    try:
        return datetime.fromisoformat(value).tzinfo is not None
    except ValueError:
        return False


def _read_csv(path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"{path.name}: no header row")
        missing = sorted(set(required) - set(reader.fieldnames))
        if missing:
            raise ValueError(f"{path.name}: missing columns {missing}")
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("duplicate CSV headers")
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError("inconsistent CSV row width")
        return rows


def _document_state(sources: Path, digest: str) -> tuple[str, int | None]:
    """Return one of ok, missing, unreadable, changed, not_pdf with a page count."""
    path = sources / f"{digest.lower()}.pdf"
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return "missing", None
    except OSError:
        return "unreadable", None
    if hashlib.sha256(data).hexdigest() != digest.lower():
        return "changed", None
    if not _is_pdf(data):
        return "not_pdf", None
    pages = _declared_page_count(data)
    return ("ok", pages) if pages else ("unreadable", None)


DOCUMENT_REASON = {
    "missing": "missing_document",
    "unreadable": "unreadable_document",
    "changed": "changed_document",
    "not_pdf": "not_a_pdf",
}


def _cell_problems(row: dict[str, str]) -> bool:
    """True when a link field is unusable, so the cell cannot be tied to a source."""
    if not ICO_RE.fullmatch((row.get("ico") or "").strip()):
        return True
    if row.get("statement") not in VALID_STATEMENTS:
        return True
    rows = BS_ROWS if row["statement"] == "balance_sheet" else IS_ROWS
    if row.get("row_code") not in rows:
        return True
    if row.get("period_role") not in VALID_ROLES:
        return True
    return row.get("column_role") not in VALID_COL_ROLES or not row["filing_id"].strip()


def _locations(findings: list[tuple[str, str, int | None]]) -> dict[str, list[str]]:
    grouped: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for reason, ref, line in findings:
        if line is not None:
            grouped[reason].append((ref, line))
    return {
        reason: [
            f"{ref}:{line}" for ref, line in sorted(items, key=lambda x: (x[0], x[1]))
        ]
        for reason, items in grouped.items()
    }


def verify(cells: Path, sources: Path, review_log: Path, out: Path) -> int:
    """Check a reviewed cell CSV against local source PDFs and a review CSV.

    Returns 0 when every cell resolves to unchanged bytes under review, 2 when
    any evidence or review record is rejected and 1 when an input cannot be read.
    Writes ``review_report.json`` under ``out``.
    """
    out.mkdir(parents=True, exist_ok=True)
    (out / REPORT_NAME).unlink(missing_ok=True)
    try:
        cell_rows = _read_csv(cells, REQUIRED_COLS)
        review_rows = _read_csv(review_log, REVIEW_COLS)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_VALIDATION
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME

    findings: list[tuple[str, str, int | None]] = []
    if not cell_rows:
        findings.append(("no_cells", "cells", None))

    documents: dict[str, tuple[str, int | None]] = {}
    referenced: set[str] = set()
    seen_cells: dict[tuple[str, ...], dict[str, str]] = {}
    verified_cells: set[tuple[str, ...]] = set()

    for line, row in enumerate(cell_rows, start=2):
        if _cell_problems(row):
            findings.append(("invalid_cell", "cells", line))
            continue
        digest = row["document_sha256"].strip().lower()
        if not SHA256_RE.fullmatch(digest):
            findings.append(("bad_hash", "cells", line))
            continue
        page = row["page"].strip()
        if len(page) > 9 or not PAGE_RE.fullmatch(page):
            findings.append(("invalid_page", "cells", line))
            continue
        key = _link(row)
        if key in seen_cells:
            findings.append(("duplicate_cell", "cells", line))
            verified_cells.discard(key)
            continue
        seen_cells[key] = row

        if digest not in documents:
            documents[digest] = _document_state(sources, digest)
        referenced.add(digest)
        status, pages = documents[digest]
        if status != "ok":
            findings.append((DOCUMENT_REASON[status], "cells", line))
        elif pages is not None and int(page) > pages:
            findings.append(("invalid_page", "cells", line))
        else:
            verified_cells.add(key)

    seen_reviews: set[tuple[tuple[str, ...], str, str]] = set()
    reviewed_cells: set[tuple[str, ...]] = set()
    review_events = 0
    for line, row in enumerate(review_rows, start=2):
        complete = True
        if not (row.get("reviewer") or "").strip():
            findings.append(("missing_reviewer", "review", line))
            complete = False
        if row.get("extraction_method") not in EXTRACTION_METHODS:
            findings.append(("unknown_extraction_method", "review", line))
            complete = False
        reviewed_at = (row.get("reviewed_at") or "").strip()
        if not _tz_aware(reviewed_at) or not _tz_aware(
            (row.get("extracted_at") or "").strip()
        ):
            findings.append(("invalid_review_stamp", "review", line))
            complete = False
        elif datetime.fromisoformat(reviewed_at) < datetime.fromisoformat(
            row["extracted_at"].strip()
        ):
            findings.append(("review_before_extraction", "review", line))
            complete = False
        key = _link(row)
        if key not in seen_cells:
            findings.append(("orphan_review", "review", line))
            continue
        if any(seen_cells[key][col] != row[col] for col in REQUIRED_COLS):
            findings.append(("changed_cell", "review", line))
            continue
        review_events += 1
        stamp = (key, (row.get("reviewer") or "").strip(), reviewed_at)
        if stamp in seen_reviews:
            findings.append(("duplicate_review", "review", line))
        seen_reviews.add(stamp)
        if complete:
            reviewed_cells.add(key)

    for key in sorted(seen_cells.keys() - reviewed_cells):
        findings.append(("unreviewed_cell", "cells", None))

    unreferenced = sum(
        1
        for path in sources.glob("*.pdf")
        if path.stem.lower() not in referenced and SHA256_RE.fullmatch(path.stem)
    )
    counts = Counter(reason for reason, _, _ in findings)
    report = {
        "schema_version": SCHEMA_VERSION,
        "mapping_version": MAPPING_VERSION,
        "complete": not findings,
        "scope": "byte-level evidence only; no legal or semantic validation",
        "cells": {
            "rows": len(cell_rows),
            "distinct": len(seen_cells),
            "verified": len(verified_cells & reviewed_cells),
            "reviewed": len(reviewed_cells),
        },
        "review_events": review_events,
        "documents": {
            "referenced": len(documents),
            "verified": sum(1 for status, _ in documents.values() if status == "ok"),
            "unreferenced": unreferenced,
            "by_status": dict(
                sorted(Counter(status for status, _ in documents.values()).items())
            ),
        },
        "findings": {
            "counts": dict(sorted(counts.items())),
            "locations": _locations(findings),
        },
    }
    path = out / REPORT_NAME
    path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"cells={report['cells']['rows']} documents={report['documents']['referenced']} "
        f"findings={len(findings)} out={path}"
    )
    return EXIT_OK if not findings else EXIT_VALIDATION


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m firmetry.cz_review",
        description="Verify Czech source evidence before importing reviewed cells.",
    )
    parser.add_argument("--input", type=Path, required=True, help="Reviewed cell CSV.")
    parser.add_argument(
        "--sources", type=Path, required=True, help="Directory of <sha256>.pdf files."
    )
    parser.add_argument(
        "--review", type=Path, required=True, help="Reviewer and extraction CSV."
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="Directory for review_report.json."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        return verify(args.input, args.sources, args.review, args.out)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME
    except csv.Error as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME


if __name__ == "__main__":
    sys.exit(main())
