import csv
import gzip
import json

import pytest
from tools.prepare_sk_review import prepare


def _record(**overrides) -> dict:
    record = {
        "identifiers": [{"value": "00123456"}],
        "establishment": "2021-06-01",
        "statisticalCodes": {
            "esa2010": {"codelistCode": "CL010010", "code": "11002"},
            "mainActivity": {"codelistCode": "CL010579", "code": "4610"},
        },
        "stakeholders": [{"personName": "Synthetic"}],
    }
    return record | overrides


def _form(code: str, valid_from: str = "2001-06-04", valid_to: str | None = None):
    form = {
        "value": {"codelistCode": "CL000056", "code": code},
        "validFrom": valid_from,
    }
    if valid_to:
        form["validTo"] = valid_to
    return form


def _shard(path, rows, export_date="2024-01-01") -> None:
    payload = f'{{"exportDate":"{export_date}","results":[\n' + "\n,".join(
        map(json.dumps, rows)
    )
    path.write_bytes(gzip.compress((payload + "\n]}").encode()))


def _queue(out):
    with (out / "queue.csv").open() as stream:
        return list(csv.DictReader(stream))


def test_unreviewed_rpo_shard(tmp_path):
    rows = [
        _record(),
        _record(termination="2023-01-01"),
        _record(statisticalCodes={}),
    ]
    source = tmp_path / "test.gz"
    _shard(source, rows)
    out = tmp_path / "queue"
    manifest = prepare(source, out)
    assert not manifest["reviewed"]
    assert manifest["counts"] == {
        "review": 1,
        "termination_recorded": 1,
        "other_or_unknown_sector": 1,
    }
    assert manifest["version"] == "rpo-review-v3"
    assert manifest["files"][0]["name"] == "test.gz"
    assert len(manifest["files"][0]["sha256"]) == 64
    (row,) = _queue(out)
    assert row["ico"] == "00123456" and row["industry"] == "trade"
    assert row["shard"] == "test.gz" and row["line"] == "2"
    assert row["standalone"] == "unknown"  # no legal form on the record
    assert row["evidence"] == "yes"  # the shard/line locator is the evidence
    assert "Synthetic" not in str(row)
    truncated = '{"exportDate":"2024-01-01","results":[\n' + json.dumps(rows[0])
    source.write_bytes(gzip.compress(truncated.encode()))
    with pytest.raises(ValueError, match="Incomplete"):
        prepare(source, tmp_path / "bad")


def test_standalone_follows_the_current_legal_form(tmp_path):
    rows = [
        _record(identifiers=[{"value": "00111111"}], legalForms=[_form("112")]),
        _record(identifiers=[{"value": "00222222"}], legalForms=[_form("501")]),
        # expired branch form, then a current s.r.o. form: standalone again
        _record(
            identifiers=[{"value": "00333333"}],
            legalForms=[
                _form("501", "2001-01-01", "2010-12-31"),
                _form("112", "2011-01-01"),
            ],
        ),
        # a unit form effective after the vintage does not count
        _record(
            identifiers=[{"value": "00444444"}],
            legalForms=[_form("112"), _form("002", "2030-01-01")],
        ),
    ]
    source = tmp_path / "test.gz"
    _shard(source, rows, export_date="2024-01-01")
    prepare(source, tmp_path / "queue")
    standalone = {row["ico"]: row["standalone"] for row in _queue(tmp_path / "queue")}
    assert standalone == {
        "00111111": "yes",
        "00222222": "no",
        "00333333": "yes",
        "00444444": "yes",
    }


def test_directory_of_shards_merges_and_deduplicates(tmp_path):
    rows_a = [_record(), _record(identifiers=[{"value": "00777777"}])]
    rows_b = [
        _record(),  # identical duplicate of a row in shard A
        _record(identifiers=[{"value": "00123456"}], establishment="2022-02-02"),
    ]  # conflicting duplicate: different establishment date
    directory = tmp_path / "shards"
    directory.mkdir()
    _shard(directory / "init_2024-01-01_001.json.gz", rows_a)
    _shard(directory / "init_2024-01-01_002.json.gz", rows_b)
    manifest = prepare(directory, tmp_path / "queue")
    assert manifest["export_date"] == "2024-01-01"
    assert [f["name"] for f in manifest["files"]] == [
        "init_2024-01-01_001.json.gz",
        "init_2024-01-01_002.json.gz",
    ]
    assert manifest["deduplication"] == {
        "identical_copies": 1,
        "conflicting_copies_dropped": 1,
    }
    icos = [row["ico"] for row in _queue(tmp_path / "queue")]
    assert icos == ["00777777"]  # the conflicted IČO is dropped entirely


def test_directory_rejects_mixed_vintages(tmp_path):
    directory = tmp_path / "shards"
    directory.mkdir()
    _shard(directory / "init_2024-01-01_001.json.gz", [_record()])
    _shard(
        directory / "init_2024-02-01_002.json.gz",
        [_record(identifiers=[{"value": "00777777"}])],
        export_date="2024-02-01",
    )
    with pytest.raises(ValueError, match="multiple export dates"):
        prepare(directory, tmp_path / "queue")


def test_directory_without_shards_fails(tmp_path):
    directory = tmp_path / "empty"
    directory.mkdir()
    with pytest.raises(ValueError, match="No RPO shards"):
        prepare(directory, tmp_path / "queue")
