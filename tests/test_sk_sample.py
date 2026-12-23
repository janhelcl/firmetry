import json
from hashlib import sha256

import pytest

from firmetry.sk_sample import read_sample, sample


def test_freeze(tmp_path):
    header = "ico,industry,employees\n"
    firms = [
        f"{i:08},services,{n}\n"
        for i, n in enumerate([0, 9, 10, 49, 50, 249, "", 3, 6, 7])
    ]
    frame = tmp_path / "frame.csv"
    a, b = tmp_path / "a", tmp_path / "b"
    for dest, rows in [(a, firms), (b, reversed(firms))]:
        frame.write_text(header + "".join(rows))
        assert sample(frame, dest, seed=2, per_stratum=2) == 0
        data = (dest / "sample.csv").read_bytes()
        manifest = (dest / "manifest.json").read_text()
        assert json.loads(manifest)["sample_sha256"] == sha256(data).hexdigest()
        assert "00000002" not in manifest
        selected = read_sample(data)
        assert len(selected) == 7
        for i, band in enumerate(["small", "small", "medium", "medium", "unknown"], 2):
            assert selected[f"{i:08}"] == ("services", band)
        assert sum(band == "micro" for _, band in selected.values()) == 2
        with pytest.raises((ValueError, FileExistsError)):
            sample(frame, dest, seed=4, per_stratum=1)
        assert (dest / "sample.csv").read_bytes() == data
    assert (a / "sample.csv").read_bytes() == (b / "sample.csv").read_bytes()


@pytest.mark.parametrize(
    "bad",
    [
        "00000001,trade,10",
        "00000002,trade,250",
        "00000002,trade,-1",
        "00000002,finance,2",
        "0000000２,trade,2",
        "00000002,trade",
        "00000002,trade,1,",
    ],
)
def test_bad_row(tmp_path, bad):
    frame = tmp_path / "input"
    frame.write_text("ico,industry,employees\n00000001,trade,10\n" + bad + "\n")
    with pytest.raises(ValueError, match="row 3") as exc:
        sample(frame, tmp_path / "out", seed=3, per_stratum=1)
    assert bad.split(",")[0] not in str(exc.value)
    assert not (tmp_path / "out").exists()
