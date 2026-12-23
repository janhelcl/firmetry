import csv
import gzip
import json

import pytest
from tools.prepare_sk_review import prepare


def test_unreviewed_rpo_shard(tmp_path):
    record = {
        "identifiers": [{"value": "00123456"}],
        "establishment": "2021-06-01",
        "statisticalCodes": {
            "esa2010": {"codelistCode": "CL010010", "code": "11002"},
            "mainActivity": {"codelistCode": "CL010579", "code": "4610"},
        },
        "stakeholders": [{"personName": "Synthetic"}],
    }
    source = tmp_path / "test.gz"
    rows = [
        record,
        record | {"termination": "2023-01-01"},
        record | {"statisticalCodes": {}},
    ]
    payload = '{"exportDate":"2024-01-01","results":[\n' + "\n,".join(
        map(json.dumps, rows)
    )
    source.write_bytes(gzip.compress((payload + "\n]}").encode()))
    out = tmp_path / "queue"
    manifest = prepare(source, out)
    assert not manifest["reviewed"]
    assert manifest["counts"] == {
        "review": 1,
        "termination_recorded": 1,
        "other_or_unknown_sector": 1,
    }
    with (out / "queue.csv").open() as stream:
        (row,) = csv.DictReader(stream)
    assert row["ico"] == "00123456" and row["industry"] == "trade"
    assert row["standalone"] == row["evidence"] == "unknown"
    assert "Synthetic" not in str(row)
    source.write_bytes(gzip.compress(payload.encode()))
    with pytest.raises(ValueError, match="Incomplete"):
        prepare(source, tmp_path / "bad")
