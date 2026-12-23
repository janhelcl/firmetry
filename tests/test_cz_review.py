"""Synthetic tests for the F03 evidence gate in firmetry.cz_review.

Every document is generated in tmp_path from bytes built here. No registry data,
no network and no real filing appears in this file.
"""

from __future__ import annotations

import csv
import hashlib
import json
from io import BytesIO
from pathlib import Path

from pypdf import PdfWriter

from firmetry.cz_review import (
    EXIT_OK,
    EXIT_RUNTIME,
    EXIT_VALIDATION,
    REPORT_NAME,
    REVIEW_COLS,
    _declared_page_count,
    _document_state,
    _is_pdf,
    main,
    verify,
)

CELL_HEADER = [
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

ICO = "11111111"
FILING = "F-1"


def _pdf(pages: int | None = 3) -> bytes:
    if pages is None:
        return b"%PDF-1.7\n%%EOF\n"
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=400, height=600)
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _cell(
    digest: str,
    ico: str = ICO,
    filing_id: str = FILING,
    page: str = "1",
    statement: str = "balance_sheet",
    row_code: str = "A",
    column_role: str = "current_net",
    **overrides: str,
) -> dict[str, str]:
    row = {
        "ico": ico,
        "period_start": "2022-01-01",
        "period_end": "2022-12-31",
        "period_role": "current",
        "filing_id": filing_id,
        "available_at": "",
        "retrieved_at": "2023-05-01T00:00:00Z",
        "document_sha256": digest,
        "page": page,
        "form_version": "full",
        "scope": "standalone",
        "statement": statement,
        "row_code": row_code,
        "column_role": column_role,
        "raw_value": "2500",
        "currency": "CZK",
        "multiplier": "1",
        "status": "observed",
    }
    row.update(overrides)
    return row


def _review(
    digest: str,
    ico: str = ICO,
    filing_id: str = FILING,
    page: str = "1",
    statement: str = "balance_sheet",
    row_code: str = "A",
    column_role: str = "current_net",
    **overrides: str,
) -> dict[str, str]:
    row = {
        **_cell(digest, ico, filing_id, page, statement, row_code, column_role),
        "reviewer": "j.novak",
        "reviewed_at": "2026-01-05T09:00:00+00:00",
        "extraction_method": "manual",
        "extracted_at": "2026-01-04T09:00:00+00:00",
    }
    row.update(overrides)
    return row


def _write(path: Path, header: list[str], rows: list[dict[str, str]]) -> Path:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _store(sources: Path, data: bytes) -> str:
    digest = hashlib.sha256(data).hexdigest()
    sources.mkdir(parents=True, exist_ok=True)
    (sources / f"{digest}.pdf").write_bytes(data)
    return digest


def _report(out: Path) -> dict:
    return json.loads((out / REPORT_NAME).read_text(encoding="utf-8"))


def _counts(report: dict) -> dict[str, int]:
    return report["findings"]["counts"]


class TestByteHelpers:
    def test_pdf_magic_detected(self):
        assert _is_pdf(_pdf()) is True

    def test_pdf_magic_absent(self):
        assert _is_pdf(b"plain text, no header") is False

    def test_pdf_magic_beyond_window_ignored(self):
        assert _is_pdf(b"x" * 2048 + b"%PDF-1.7") is False

    def test_declared_count_read(self):
        assert _declared_page_count(_pdf(pages=7)) == 7

    def test_declared_count_absent(self):
        assert _declared_page_count(_pdf(pages=None)) is None

    def test_count_from_other_object_ignored(self):
        data = b"%PDF-1.7\n1 0 obj\n<< /Count 9 >>\nendobj\n"
        assert _declared_page_count(data) is None

    def test_document_state_ok(self, tmp_path: Path):
        sources = tmp_path / "sources"
        digest = _store(sources, _pdf(pages=2))
        assert _document_state(sources, digest) == ("ok", 2)

    def test_document_state_missing(self, tmp_path: Path):
        sources = tmp_path / "sources"
        sources.mkdir()
        assert _document_state(sources, "0" * 64) == ("missing", None)

    def test_document_state_missing_directory(self, tmp_path: Path):
        assert _document_state(tmp_path / "absent", "0" * 64) == ("missing", None)

    def test_document_state_changed(self, tmp_path: Path):
        sources = tmp_path / "sources"
        digest = _store(sources, _pdf(pages=2))
        (sources / f"{digest}.pdf").write_bytes(_pdf(pages=4))
        assert _document_state(sources, digest) == ("changed", None)

    def test_document_state_not_pdf(self, tmp_path: Path):
        sources = tmp_path / "sources"
        sources.mkdir()
        data = b"reviewed but not a document\n"
        digest = hashlib.sha256(data).hexdigest()
        (sources / f"{digest}.pdf").write_bytes(data)
        assert _document_state(sources, digest) == ("not_pdf", None)


class TestVerifyPasses:
    def test_clean_run(self, tmp_path: Path):
        sources = tmp_path / "sources"
        digest = _store(sources, _pdf(pages=4))
        cells = _write(
            tmp_path / "cells.csv",
            CELL_HEADER,
            [
                _cell(digest),
                _cell(digest, row_code="E", column_role="current_net"),
                _cell(
                    digest,
                    statement="income_statement",
                    row_code="G",
                    period_role="current",
                    column_role="current_net",
                ),
            ],
        )
        review = _write(
            tmp_path / "review.csv",
            list(REVIEW_COLS),
            [
                _review(digest),
                _review(digest, row_code="E"),
                _review(digest, statement="income_statement", row_code="G"),
            ],
        )
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_OK

        report = _report(out)
        assert report["complete"] is True
        assert report["findings"]["counts"] == {}
        assert report["cells"] == {
            "rows": 3,
            "distinct": 3,
            "verified": 3,
            "reviewed": 3,
        }
        assert report["documents"] == {
            "referenced": 1,
            "verified": 1,
            "unreferenced": 0,
            "by_status": {"ok": 1},
        }
        assert report["review_events"] == 3

    def test_multiple_review_events_for_one_cell(self, tmp_path: Path):
        sources = tmp_path / "sources"
        digest = _store(sources, _pdf(pages=1))
        cells = _write(tmp_path / "cells.csv", CELL_HEADER, [_cell(digest)])
        review = _write(
            tmp_path / "review.csv",
            list(REVIEW_COLS),
            [
                _review(digest, extraction_method="ocr"),
                _review(
                    digest,
                    reviewer="a.dvorak",
                    reviewed_at="2026-02-01T10:00:00+01:00",
                    extraction_method="manual",
                ),
            ],
        )
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_OK

        report = _report(out)
        assert report["review_events"] == 2
        assert report["cells"]["reviewed"] == 1
        assert report["cells"]["verified"] == 1

    def test_unreadable_pdf_is_rejected(self, tmp_path: Path):
        sources = tmp_path / "sources"
        digest = _store(sources, _pdf(pages=None))
        cells = _write(tmp_path / "cells.csv", CELL_HEADER, [_cell(digest, page="9")])
        review = _write(
            tmp_path / "review.csv", list(REVIEW_COLS), [_review(digest, page="9")]
        )
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_VALIDATION

    def test_unreferenced_document_counted(self, tmp_path: Path):
        sources = tmp_path / "sources"
        digest = _store(sources, _pdf(pages=1))
        _store(sources, _pdf(pages=2))
        cells = _write(tmp_path / "cells.csv", CELL_HEADER, [_cell(digest)])
        review = _write(tmp_path / "review.csv", list(REVIEW_COLS), [_review(digest)])
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_OK
        assert _report(out)["documents"]["unreferenced"] == 1


class TestDocumentRejections:
    def test_missing_document(self, tmp_path: Path):
        sources = tmp_path / "sources"
        sources.mkdir()
        digest = "a" * 64
        cells = _write(tmp_path / "cells.csv", CELL_HEADER, [_cell(digest)])
        review = _write(tmp_path / "review.csv", list(REVIEW_COLS), [_review(digest)])
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_VALIDATION

        report = _report(out)
        assert report["complete"] is False
        assert _counts(report)["missing_document"] == 1
        assert report["findings"]["locations"]["missing_document"] == ["cells:2"]
        assert report["cells"]["verified"] == 0
        assert report["documents"]["by_status"] == {"missing": 1}

    def test_changed_document(self, tmp_path: Path):
        sources = tmp_path / "sources"
        digest = _store(sources, _pdf(pages=3))
        (sources / f"{digest}.pdf").write_bytes(b"tampered bytes")
        cells = _write(tmp_path / "cells.csv", CELL_HEADER, [_cell(digest)])
        review = _write(tmp_path / "review.csv", list(REVIEW_COLS), [_review(digest)])
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_VALIDATION
        assert _counts(_report(out))["changed_document"] == 1

    def test_not_a_pdf(self, tmp_path: Path):
        sources = tmp_path / "sources"
        sources.mkdir()
        data = b"scan placeholder\n"
        digest = hashlib.sha256(data).hexdigest()
        (sources / f"{digest}.pdf").write_bytes(data)
        cells = _write(tmp_path / "cells.csv", CELL_HEADER, [_cell(digest)])
        review = _write(tmp_path / "review.csv", list(REVIEW_COLS), [_review(digest)])
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_VALIDATION
        assert _counts(_report(out))["not_a_pdf"] == 1

    def test_bad_hash_shape(self, tmp_path: Path):
        sources = tmp_path / "sources"
        sources.mkdir()
        cells = _write(
            tmp_path / "cells.csv", CELL_HEADER, [_cell("not-a-digest", page="1")]
        )
        out = tmp_path / "out"
        assert verify(cells, sources, out.parent / "none.csv", out) == EXIT_RUNTIME

        review = _write(
            tmp_path / "review.csv", list(REVIEW_COLS), [_review("not-a-digest")]
        )
        assert verify(cells, sources, review, out) == EXIT_VALIDATION
        assert _counts(_report(out))["bad_hash"] == 1

    def test_hash_length_short(self, tmp_path: Path):
        sources = tmp_path / "sources"
        sources.mkdir()
        cells = _write(tmp_path / "cells.csv", CELL_HEADER, [_cell("a" * 63)])
        review = _write(tmp_path / "review.csv", list(REVIEW_COLS), [_review("a" * 63)])
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_VALIDATION
        assert _counts(_report(out))["bad_hash"] == 1

    def test_page_beyond_declared_count(self, tmp_path: Path):
        sources = tmp_path / "sources"
        digest = _store(sources, _pdf(pages=2))
        cells = _write(tmp_path / "cells.csv", CELL_HEADER, [_cell(digest, page="3")])
        review = _write(
            tmp_path / "review.csv", list(REVIEW_COLS), [_review(digest, page="3")]
        )
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_VALIDATION

        report = _report(out)
        assert _counts(report)["invalid_page"] == 1
        assert report["findings"]["locations"]["invalid_page"] == ["cells:2"]

    def test_invalid_page_formats(self, tmp_path: Path):
        sources = tmp_path / "sources"
        digest = _store(sources, _pdf(pages=5))
        cells = _write(
            tmp_path / "cells.csv",
            CELL_HEADER,
            [
                _cell(digest, page="0"),
                _cell(digest, row_code="E", page="01"),
                _cell(digest, statement="income_statement", row_code="G", page="abc"),
            ],
        )
        review = _write(
            tmp_path / "review.csv",
            list(REVIEW_COLS),
            [_review(digest, row_code="E"), _review(digest)],
        )
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_VALIDATION

        report = _report(out)
        assert _counts(report)["invalid_page"] == 3
        assert len(report["findings"]["locations"]["invalid_page"]) == 3

    def test_invalid_cell_link_field(self, tmp_path: Path):
        sources = tmp_path / "sources"
        digest = _store(sources, _pdf(pages=1))
        cells = _write(
            tmp_path / "cells.csv",
            CELL_HEADER,
            [
                _cell(digest, ico="12345"),
                _cell(digest, statement="cash_flow", row_code="A"),
                _cell(digest, row_code="G"),
                _cell(digest, column_role="gross"),
            ],
        )
        out = tmp_path / "out"
        assert verify(cells, sources, out.parent / "none.csv", out) == EXIT_RUNTIME

        review = _write(tmp_path / "review.csv", list(REVIEW_COLS), [])
        assert verify(cells, sources, review, out) == EXIT_VALIDATION
        assert _counts(_report(out))["invalid_cell"] == 4

    def test_duplicate_cell(self, tmp_path: Path):
        sources = tmp_path / "sources"
        digest = _store(sources, _pdf(pages=1))
        cells = _write(
            tmp_path / "cells.csv", CELL_HEADER, [_cell(digest), _cell(digest)]
        )
        review = _write(tmp_path / "review.csv", list(REVIEW_COLS), [_review(digest)])
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_VALIDATION

        report = _report(out)
        assert _counts(report)["duplicate_cell"] == 1
        assert report["cells"]["verified"] == 0

    def test_empty_cell_file(self, tmp_path: Path):
        sources = tmp_path / "sources"
        sources.mkdir()
        cells = _write(tmp_path / "cells.csv", CELL_HEADER, [])
        review = _write(tmp_path / "review.csv", list(REVIEW_COLS), [])
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_VALIDATION
        assert _counts(_report(out))["no_cells"] == 1


class TestReviewRejections:
    def _paired(self, tmp_path: Path, cell=None, review=None):
        sources = tmp_path / "sources"
        digest = _store(sources, _pdf(pages=2))
        cells = _write(tmp_path / "cells.csv", CELL_HEADER, [cell or _cell(digest)])
        review_path = _write(
            tmp_path / "review.csv",
            list(REVIEW_COLS),
            [review or _review(digest)],
        )
        return cells, sources, review_path, digest

    def test_missing_reviewer(self, tmp_path: Path):
        cells, sources, review, _ = self._paired(
            tmp_path, review=_review("a" * 64, reviewer="")
        )
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_VALIDATION
        assert _counts(_report(out))["missing_reviewer"] == 1

    def test_unknown_extraction_method(self, tmp_path: Path):
        cells, sources, review, _ = self._paired(
            tmp_path,
            review=_review(
                hashlib.sha256(_pdf(2)).hexdigest(), extraction_method="guess"
            ),
        )
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_VALIDATION
        assert _counts(_report(out))["unknown_extraction_method"] == 1

    def test_missing_extraction_history(self, tmp_path: Path):
        cells, sources, review, _ = self._paired(
            tmp_path,
            review=_review(hashlib.sha256(_pdf(2)).hexdigest(), extracted_at=""),
        )
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_VALIDATION
        assert _counts(_report(out))["invalid_review_stamp"] == 1

    def test_naive_review_timestamp(self, tmp_path: Path):
        cells, sources, review, _ = self._paired(
            tmp_path,
            review=_review(
                hashlib.sha256(_pdf(2)).hexdigest(), reviewed_at="2026-01-05T09:00:00"
            ),
        )
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_VALIDATION
        assert _counts(_report(out))["invalid_review_stamp"] == 1

    def test_orphan_review(self, tmp_path: Path):
        cells, sources, review, _ = self._paired(
            tmp_path,
            review=_review(hashlib.sha256(_pdf(2)).hexdigest(), filing_id="F-other"),
        )
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_VALIDATION

        report = _report(out)
        assert _counts(report)["orphan_review"] == 1
        assert _counts(report)["unreviewed_cell"] == 1
        assert report["cells"]["verified"] == 0

    def test_unreviewed_cell(self, tmp_path: Path):
        cells, sources, review, _ = self._paired(tmp_path)
        review.write_text(",".join(REVIEW_COLS) + "\n", encoding="utf-8")
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_VALIDATION

        report = _report(out)
        assert _counts(report)["unreviewed_cell"] == 1
        assert report["findings"]["locations"] == {}
        assert report["cells"]["reviewed"] == 0

    def test_duplicate_review(self, tmp_path: Path):
        cells, sources, review, digest = self._paired(tmp_path)
        _write(
            review,
            list(REVIEW_COLS),
            [_review(digest), _review(digest)],
        )
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_VALIDATION

        report = _report(out)
        assert _counts(report)["duplicate_review"] == 1
        assert report["cells"]["verified"] == 1

    def test_incomplete_review_does_not_cover_cell(self, tmp_path: Path):
        cells, sources, review, _ = self._paired(
            tmp_path, review=_review(hashlib.sha256(_pdf(2)).hexdigest(), reviewer="")
        )
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_VALIDATION
        assert _report(out)["cells"]["verified"] == 0


class TestContractAndErrors:
    def test_review_csv_missing_columns(self, tmp_path: Path):
        sources = tmp_path / "sources"
        digest = _store(sources, _pdf(pages=1))
        cells = _write(tmp_path / "cells.csv", CELL_HEADER, [_cell(digest)])
        review = _write(
            tmp_path / "review.csv",
            ["ico", "reviewer"],
            [{"ico": ICO, "reviewer": "j.novak"}],
        )
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_VALIDATION
        assert not (out / REPORT_NAME).exists()

    def test_cell_csv_missing_columns(self, tmp_path: Path):
        sources = tmp_path / "sources"
        sources.mkdir()
        cells = _write(tmp_path / "cells.csv", ["ico"], [{"ico": ICO}])
        review = _write(tmp_path / "review.csv", list(REVIEW_COLS), [])
        assert verify(cells, sources, review, tmp_path / "out") == EXIT_VALIDATION

    def test_cell_csv_without_header(self, tmp_path: Path):
        sources = tmp_path / "sources"
        sources.mkdir()
        cells = tmp_path / "cells.csv"
        cells.write_text("", encoding="utf-8")
        review = _write(tmp_path / "review.csv", list(REVIEW_COLS), [])
        assert verify(cells, sources, review, tmp_path / "out") == EXIT_VALIDATION

    def test_missing_input_file(self, tmp_path: Path):
        sources = tmp_path / "sources"
        sources.mkdir()
        review = _write(tmp_path / "review.csv", list(REVIEW_COLS), [])
        assert (
            verify(tmp_path / "absent.csv", sources, review, tmp_path / "out")
            == EXIT_RUNTIME
        )

    def test_missing_review_file(self, tmp_path: Path):
        sources = tmp_path / "sources"
        sources.mkdir()
        cells = _write(tmp_path / "cells.csv", CELL_HEADER, [])
        assert (
            verify(cells, sources, tmp_path / "absent.csv", tmp_path / "out")
            == EXIT_RUNTIME
        )

    def test_checked_in_fixture_header_is_the_contract(self, tmp_path: Path):
        fixture = Path(__file__).parent / "fixtures/cz/cells.csv"
        with open(fixture, newline="", encoding="utf-8") as fh:
            assert csv.DictReader(fh).fieldnames == CELL_HEADER

    def test_checked_in_fixture_rejected_without_sources(self, tmp_path: Path):
        fixture = Path(__file__).parent / "fixtures/cz/cells.csv"
        sources = tmp_path / "empty-sources"
        sources.mkdir()
        with open(fixture, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        review = _write(
            tmp_path / "review.csv",
            list(REVIEW_COLS),
            [_review(row["document_sha256"]) | row for row in rows],
        )
        out = tmp_path / "out"
        assert verify(fixture, sources, review, out) == EXIT_VALIDATION

        report = _report(out)
        assert report["cells"]["rows"] == len(rows)
        assert _counts(report)["missing_document"] == len(rows)
        assert report["cells"]["verified"] == 0


class TestReportHygiene:
    def test_report_has_no_identifiers(self, tmp_path: Path):
        sources = tmp_path / "sources"
        digest = _store(sources, _pdf(pages=2))
        cells = _write(
            tmp_path / "cells.csv",
            CELL_HEADER,
            [_cell(digest, ico="22223333", filing_id="SECRET-FILING")],
        )
        review = _write(
            tmp_path / "review.csv",
            list(REVIEW_COLS),
            [_review(digest, ico="22223333", filing_id="SECRET-FILING")],
        )
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_OK

        text = (out / REPORT_NAME).read_text(encoding="utf-8")
        assert "22223333" not in text
        assert "SECRET-FILING" not in text
        assert digest not in text
        assert ICO not in text

    def test_report_has_no_identifiers_on_failure(self, tmp_path: Path):
        sources = tmp_path / "sources"
        sources.mkdir()
        digest = "b" * 64
        cells = _write(
            tmp_path / "cells.csv",
            CELL_HEADER,
            [_cell(digest, ico="44445555", filing_id="SECRET-FILING")],
        )
        review = _write(
            tmp_path / "review.csv",
            list(REVIEW_COLS),
            [_review(digest, ico="44445555", filing_id="SECRET-FILING")],
        )
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_VALIDATION

        text = (out / REPORT_NAME).read_text(encoding="utf-8")
        assert "44445555" not in text
        assert "SECRET-FILING" not in text
        assert digest not in text
        assert "b" * 64 not in text


class TestModuleCli:
    def test_main_returns_verify_exit_code(self, tmp_path: Path):
        sources = tmp_path / "sources"
        digest = _store(sources, _pdf(pages=1))
        cells = _write(tmp_path / "cells.csv", CELL_HEADER, [_cell(digest)])
        review = _write(tmp_path / "review.csv", list(REVIEW_COLS), [_review(digest)])
        out = tmp_path / "out"
        rc = main(
            [
                "--input",
                str(cells),
                "--sources",
                str(sources),
                "--review",
                str(review),
                "--out",
                str(out),
            ]
        )
        assert rc == EXIT_OK
        assert _report(out)["complete"] is True

    def test_main_rejects_missing_input_file(self, tmp_path: Path):
        sources = tmp_path / "sources"
        sources.mkdir()
        digest = _store(sources, _pdf(pages=1))
        _write(tmp_path / "cells.csv", CELL_HEADER, [_cell(digest)])
        review = _write(tmp_path / "review.csv", list(REVIEW_COLS), [_review(digest)])
        rc = main(
            [
                "--input",
                str(tmp_path / "absent.csv"),
                "--sources",
                str(sources),
                "--review",
                str(review),
                "--out",
                str(tmp_path / "out"),
            ]
        )
        assert rc == EXIT_RUNTIME


def test_changed_cell_and_impossible_review_date(tmp_path):
    sources = tmp_path / "sources"
    digest = _store(sources, _pdf())
    cells = _write(tmp_path / "cells.csv", CELL_HEADER, [_cell(digest)])
    for changes, reason in [
        ({"raw_value": "2501"}, "changed_cell"),
        ({"reviewed_at": "2025-01-05T00:00:00Z"}, "review_before_extraction"),
    ]:
        review = _write(
            tmp_path / "review.csv", list(REVIEW_COLS), [_review(digest, **changes)]
        )
        out = tmp_path / "out"
        assert verify(cells, sources, review, out) == EXIT_VALIDATION
        assert _counts(_report(out))[reason] == 1
        assert _report(out)["cells"]["verified"] == 0
