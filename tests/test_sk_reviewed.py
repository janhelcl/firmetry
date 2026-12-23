import csv

import pytest
from tools.build_sk_reviewed import QUEUE_FIELDS, build_reviewed


def _queue_row(**overrides) -> dict:
    row = {
        "shard": "init_2026-12-05_001.json.gz",
        "line": "2",
        "ico": "00123456",
        "industry": "trade",
        "entry_date": "1995-04-01",
        "nace": "4663",
        "esa": "11002",
        "inconsistency": "False",
        "stakeholders": "3",
        "standalone": "yes",
        "evidence": "yes",
    }
    return row | overrides


def _write_queue(path, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=QUEUE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _read_reviewed(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_maps_queue_rows_onto_the_frame_schema(tmp_path):
    queue = tmp_path / "queue.csv"
    _write_queue(
        queue,
        [
            _queue_row(),
            _queue_row(
                ico="00654321",
                industry="manufacturing",
                standalone="no",
                entry_date="2001-09-09",
            ),
            _queue_row(ico="00999999", standalone="unknown"),
        ],
    )
    out = tmp_path / "reviewed.csv"
    summary = build_reviewed(queue, out)
    assert summary["rows"] == 3
    assert summary["standalone"] == {"no": 1, "unknown": 1, "yes": 1}
    rows = _read_reviewed(out)
    assert rows[0] == {
        "ico": "00123456",
        "industry": "trade",
        "employees": "",
        "private": "yes",
        "standalone": "yes",
        "nonfinancial": "yes",
        "entry_date": "1995-04-01",
        "exit_date": "",
        "evidence": "yes",
    }
    assert [row["standalone"] for row in rows] == ["yes", "no", "unknown"]


def test_evidence_no_is_kept_for_the_frame_to_exclude(tmp_path):
    queue = tmp_path / "queue.csv"
    _write_queue(queue, [_queue_row(evidence="no")])
    build_reviewed(queue, tmp_path / "reviewed.csv")
    (row,) = _read_reviewed(tmp_path / "reviewed.csv")
    assert row["evidence"] == "no"


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"esa": "11003"}, "esa"),
        ({"industry": "agriculture"}, "industry"),
        ({"standalone": "maybe"}, "standalone"),
        ({"ico": "12345"}, "ico"),
        ({"entry_date": "not-a-date"}, "isoformat"),
    ],
)
def test_rejects_bad_queue_rows(tmp_path, overrides, message):
    queue = tmp_path / "queue.csv"
    _write_queue(queue, [_queue_row(**overrides)])
    with pytest.raises(ValueError, match=message):
        build_reviewed(queue, tmp_path / "reviewed.csv")


def test_rejects_wrong_header_duplicates_and_empty(tmp_path):
    queue = tmp_path / "queue.csv"
    queue.write_text("ico,industry\n00123456,trade\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected"):
        build_reviewed(queue, tmp_path / "reviewed.csv")
    _write_queue(queue, [_queue_row(), _queue_row()])
    with pytest.raises(ValueError, match="duplicate"):
        build_reviewed(queue, tmp_path / "reviewed.csv")
    _write_queue(queue, [])
    with pytest.raises(ValueError, match="empty"):
        build_reviewed(queue, tmp_path / "reviewed.csv")
