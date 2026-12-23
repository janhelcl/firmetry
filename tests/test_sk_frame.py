"""D01 frame preparation tests on synthetic reviewed firms, fully offline."""

import json
from hashlib import sha256

import pytest

from firmetry.sk_frame import build, main
from firmetry.sk_sample import sample

FRAME_DATE = "2026-11-30"
VINTAGE = "2026-06-30"
CROSSWALK = {
    "SK-NACE C": "manufacturing",
    "SK-NACE G": "trade",
    "SK-NACE S": "services",
}
HEADER = (
    "ico,industry,employees,private,standalone,nonfinancial,"
    "entry_date,exit_date,evidence"
)
# One reviewed firm per exclusion reason, plus five keepers.
ROWS = [
    "00000001,SK-NACE C,5,yes,yes,yes,2001-03-01,,yes",
    "00000002,SK-NACE G,20,yes,yes,yes,2005-01-01,,yes",
    "00000003,SK-NACE S,100,yes,yes,yes,1999-12-31,,yes",
    "00000004,SK-NACE S,,yes,yes,yes,2010-05-01,,yes",
    "00000005,SK-NACE G,30,yes,yes,yes,2020-01-01,2026-02-01,yes",
    "00000006,SK-NACE C,15,yes,yes,yes,2027-01-01,,yes",
    "00000007,SK-NACE S,12,no,yes,yes,2000-01-01,,yes",
    "00000008,SK-NACE S,12,yes,unknown,yes,2000-01-01,,yes",
    "00000009,SK-NACE C,500,yes,yes,yes,2000-01-01,,yes",
    "00000010,SK-NACE S,12,yes,yes,yes,2000-01-01,,unknown",
    "00000011,SK-NACE C,12,yes,yes,yes,2000-01-01,,no",
    "00000012,SK-NACE S,12,yes,yes,yes,,,yes",
    "00000013,SK-NACE G,12,yes,yes,yes,2000-01-01,unknown,yes",
    "00000014,SK-NACE S,12,yes,yes,yes,2000-01-01,2030-01-01,yes",
]


def _evidence(tmp_path, rows=ROWS):
    path = tmp_path / "reviewed.csv"
    path.write_text("\n".join([HEADER, *rows]) + "\n", encoding="utf-8")
    return path


def _metadata(tmp_path, **overrides):
    meta = {
        "source": "synthetic offline registry export",
        "permitted_use": "public aggregate research only",
        "industry_crosswalk": CROSSWALK,
        "frame_date": FRAME_DATE,
        "employee_vintage": VINTAGE,
    }
    meta.update(overrides)
    path = tmp_path / "frame_metadata.json"
    path.write_text(json.dumps(meta), encoding="utf-8")
    return path


def _run(tmp_path, evidence, metadata, out):
    assert build(evidence, metadata, out) == 0
    return json.loads((out / "frame.json").read_text(encoding="utf-8"))


def test_frame_selection_and_counts(tmp_path):
    out = tmp_path / "frame"
    report = _run(tmp_path, _evidence(tmp_path), _metadata(tmp_path), out)
    rows = (out / "frame.csv").read_text(encoding="utf-8").splitlines()
    # Leading zeros, canonical industries and the sampler's columns survive.
    assert rows == [
        "ico,industry,employees",
        "00000001,manufacturing,5",
        "00000002,trade,20",
        "00000003,services,100",
        "00000004,services,",
        "00000014,services,12",
    ]
    assert report["reviewed"] == 14
    assert report["included"] == 5
    assert report["excluded"] == 9
    assert report["exclusions"] == {
        "ceased": 1,
        "entry_after_frame_date": 1,
        "entry_unknown": 1,
        "evidence_missing": 1,
        "exit_unknown": 1,
        "not_private": 1,
        "size_above_band": 1,
        "unknown_evidence": 1,
        "unknown_standalone": 1,
    }
    assert report["unknowns"] == {
        "evidence": 1,
        "employees": 1,
        "entry_date": 1,
        "exit_date": 1,
        "standalone": 1,
    }
    # A blank exit date records no cessation, so it is not an unknown.
    assert report["activity"]["exits"]["none_recorded"] == 11
    assert report["activity"]["exits"]["by_frame_date"] == 1
    assert report["activity"]["exits"]["after_frame_date"] == 1
    assert report["activity"]["entries"]["by_frame_date"] == 12
    assert report["activity"]["entries"]["after_frame_date"] == 1
    assert report["activity"]["entries"]["earliest"] == "1999-12-31"
    assert report["activity"]["entries"]["latest"] == "2027-01-01"
    # Every stratum is reported, including empty ones, for quota shortfalls.
    assert report["strata"] == [
        {"industry": "manufacturing", "size_band": "micro", "firms": 1},
        {"industry": "manufacturing", "size_band": "small", "firms": 0},
        {"industry": "manufacturing", "size_band": "medium", "firms": 0},
        {"industry": "manufacturing", "size_band": "unknown", "firms": 0},
        {"industry": "trade", "size_band": "micro", "firms": 0},
        {"industry": "trade", "size_band": "small", "firms": 1},
        {"industry": "trade", "size_band": "medium", "firms": 0},
        {"industry": "trade", "size_band": "unknown", "firms": 0},
        {"industry": "services", "size_band": "micro", "firms": 0},
        {"industry": "services", "size_band": "small", "firms": 1},
        {"industry": "services", "size_band": "medium", "firms": 1},
        {"industry": "services", "size_band": "unknown", "firms": 1},
    ]
    assert "Survivorship: 1 of 14 reviewed firms" in report["limitations"][0]
    assert report["employee_vintage"] == VINTAGE


def test_provenance_and_determinism(tmp_path):
    evidence, metadata = _evidence(tmp_path), _metadata(tmp_path)
    first, second = tmp_path / "a", tmp_path / "b"
    _run(tmp_path, evidence, metadata, first)
    _run(tmp_path, evidence, metadata, second)
    payload = (first / "frame.csv").read_bytes()
    assert (second / "frame.csv").read_bytes() == payload
    assert (second / "frame.json").read_bytes() == (first / "frame.json").read_bytes()
    report = json.loads((first / "frame.json").read_text(encoding="utf-8"))
    assert report["provenance"] == {
        "evidence_sha256": sha256(evidence.read_bytes()).hexdigest(),
        "metadata_sha256": sha256(metadata.read_bytes()).hexdigest(),
        "frame_sha256": sha256(payload).hexdigest(),
    }
    assert report["permitted_use"] == "public aggregate research only"
    assert report["industry_crosswalk"] == CROSSWALK
    # Rebuilding never overwrites an already frozen frame.
    with pytest.raises(FileExistsError):
        _run(tmp_path, evidence, metadata, first)


def test_frame_feeds_the_sampler(tmp_path):
    out = tmp_path / "frame"
    _run(tmp_path, _evidence(tmp_path), _metadata(tmp_path), out)
    draw = tmp_path / "draw"
    assert sample(out / "frame.csv", draw, seed=17, per_stratum=250) == 0
    manifest = json.loads((draw / "manifest.json").read_text(encoding="utf-8"))
    frame_hash = sha256((out / "frame.csv").read_bytes()).hexdigest()
    assert manifest["frame_sha256"] == frame_hash
    assert manifest["frame_date"] == FRAME_DATE
    assert sum(row["shortfall"] for row in manifest["strata"]) == 2995
    with (out / "frame.csv").open("a") as stream:
        stream.write("00000099,trade,10\n")
    with pytest.raises(ValueError, match="Frame differs"):
        sample(out / "frame.csv", tmp_path / "changed", seed=17, per_stratum=250)
    assert sum(row["selected"] for row in manifest["strata"]) == 5


@pytest.mark.parametrize(
    "broken",
    ["header", "column", "ico", "duplicate", "flag", "employees", "date", "industry"],
)
def test_evidence_validation(tmp_path, broken):
    evidence = _evidence(tmp_path)
    text = evidence.read_text(encoding="utf-8")
    if broken == "header":
        text = text.replace("evidence", "reviewed")
    elif broken == "column":
        text = text.replace("00000001,SK-NACE C,5", "00000001,SK-NACE C,5,yes")
    elif broken == "ico":
        text = text.replace("00000002", "1234567")
    elif broken == "duplicate":
        text += ROWS[0] + "\n"
    elif broken == "flag":
        text = text.replace(",yes,yes,yes,", ",yes,maybe,yes,")
    elif broken == "employees":
        text = text.replace("SK-NACE G,20,", "SK-NACE G,twenty,")
    elif broken == "date":
        text = text.replace("2001-03-01", "01.03.2001")
    else:
        text = text.replace("SK-NACE G", "SK-NACE X")
    evidence.write_text(text, encoding="utf-8")
    out = tmp_path / "frame"
    with pytest.raises(ValueError):
        build(evidence, _metadata(tmp_path), out)
    assert not out.exists()


@pytest.mark.parametrize(
    "broken",
    ["source", "permitted_use", "industry_crosswalk", "frame_date", "employee_vintage"],
)
def test_metadata_validation(tmp_path, broken):
    meta = {
        "source": "synthetic",
        "permitted_use": "research",
        "industry_crosswalk": CROSSWALK,
        "frame_date": FRAME_DATE,
        "employee_vintage": VINTAGE,
    }
    if broken == "industry_crosswalk":
        meta["industry_crosswalk"] = {"SK-NACE C": "production"}
    else:
        del meta[broken]
    metadata = tmp_path / "meta.json"
    metadata.write_text(json.dumps(meta), encoding="utf-8")
    out = tmp_path / "frame"
    with pytest.raises(ValueError, match=r"requires|must map"):
        build(_evidence(tmp_path), metadata, out)
    assert not out.exists()


def _argv(evidence: str, metadata: str, out: str) -> list[str]:
    return ["--evidence", evidence, "--metadata", metadata, "--out", out]


def test_cli(tmp_path):
    evidence = str(_evidence(tmp_path))
    out = str(tmp_path / "cli")
    meta = {
        "source": "synthetic",
        "permitted_use": "research",
        "industry_crosswalk": CROSSWALK,
        "frame_date": FRAME_DATE,
        "employee_vintage": VINTAGE,
    }
    metadata = tmp_path / "meta.json"
    metadata.write_text(json.dumps(meta), encoding="utf-8")
    assert main(_argv(evidence, str(metadata), out)) == 0
    report = json.loads((tmp_path / "cli" / "frame.json").read_text(encoding="utf-8"))
    assert report["included"] == 5

    meta["employee_vintage"] = "2027-01-01"
    metadata.write_text(json.dumps(meta), encoding="utf-8")
    assert main(_argv(evidence, str(metadata), str(tmp_path / "late"))) == 2

    meta["employee_vintage"] = VINTAGE
    meta["frame_date"] = "not-a-date"
    metadata.write_text(json.dumps(meta), encoding="utf-8")
    assert main(_argv(evidence, str(metadata), str(tmp_path / "bad"))) == 2
    assert not (tmp_path / "bad").exists()


def test_bad_chronology_and_large_employer(tmp_path):
    meta = _metadata(tmp_path)
    out = tmp_path / "frame"
    bad = _evidence(tmp_path, [ROWS[0].replace(",,yes", ",1990-01-01,yes")])
    with pytest.raises(ValueError, match="Exit before"):
        build(bad, meta, out)
    evidence = _evidence(tmp_path, [ROWS[0], ROWS[1].replace(",20,", ",2000,")])
    assert _run(tmp_path, evidence, meta, out)["exclusions"] == {"size_above_band": 1}
