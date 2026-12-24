"""D01 targeted collection acceptance tests, fully offline with a fake transport."""

import json
from hashlib import sha256
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from firmetry.cli import main
from firmetry.registry import current_objects, fetch
from firmetry.sk_collect import collect
from firmetry.sk_sample import read_frozen_sample, sample

FIXTURES = Path(__file__).parent / "fixtures" / "sk699"
ENDPOINTS = {
    "uctovna-jednotka": "entity",
    "uctovna-zavierka": "filing",
    "uctovny-vykaz": "report",
    "sablona": "template",
}
ICOS = [f"0000000{i}" for i in range(1, 9)]


def _fixture(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text())


def _world() -> dict:
    """A tiny registry covering every D01 outcome, keyed by (endpoint, id)."""
    report = _fixture("report")
    world: dict = {("sablona", "699"): _fixture("template")}
    entities = {
        "101": {"id": 101, "ico": "00000001", "idUctovnychZavierok": [201, 202]},
        "102": {"id": 102, "ico": "00000002", "idUctovnychZavierok": []},
        "106": {"id": 106, "ico": "99999999", "idUctovnychZavierok": [250]},
        "107": {"id": 107, "ico": "00000006", "stav": "ZMAZANÉ"},
        "109": {"id": 109, "ico": "00000008", "idUctovnychZavierok": [203]},
    }
    filings = {
        "201": _filing(201, 101, "2023-01", "2023-12", "2024-04-02", [301]),
        "202": _filing(202, 101, "2018-01", "2018-12", "2019-03-31", [302]),
        "203": _filing(203, 999, "2023-01", "2023-12", "2024-04-02", [303]),
        "250": _filing(250, 106, "2023-01", "2023-12", "2024-04-02", [350]),
    }
    reports = {
        "301": {**report, "id": 301, "idUctovnejZavierky": 201},
        "302": {**report, "id": 302, "idUctovnejZavierky": 202},
        "303": {**report, "id": 303, "idUctovnejZavierky": 203},
        "350": {**report, "id": 350, "idUctovnejZavierky": 250},
    }
    for eid, obj in entities.items():
        world[("uctovna-jednotka", eid)] = obj
    for fid, obj in filings.items():
        world[("uctovna-zavierka", fid)] = obj
    for rid, obj in reports.items():
        world[("uctovny-vykaz", rid)] = obj
    return world


def _filing(fid, iuj, start, end, filed, reports) -> dict:
    return {
        "id": fid,
        "idUJ": iuj,
        "obdobieOd": start,
        "obdobieDo": end,
        "datumPodania": filed,
        "typ": "Riadna",
        "konsolidovana": False,
        "idUctovnychVykazov": reports,
    }


def _transport(world, calls=None, fails=None):
    def transport(url: str) -> tuple[int, bytes, dict]:
        parts = urlparse(url)
        endpoint = parts.path.rstrip("/").split("/")[-1]
        oid = parse_qs(parts.query).get("id", [""])[0]
        key = (endpoint, oid)
        if calls is not None:
            calls.append(key)
        if fails and fails.get(key):
            fails[key] -= 1
            return 429, b"", {}
        obj = world.get(key)
        if obj is None:
            return 404, b"", {}
        return 200, json.dumps(obj).encode(), {}

    return transport


def _write_sidecar(
    index: Path,
    *,
    source: str = "synthetic offline export",
    vintage: str = "2026-12-01",
    frame_date: str = "2026-11-30",
    digest: str | None = None,
) -> None:
    meta = {
        "source": source,
        "vintage": vintage,
        "frame_date": frame_date,
        "sha256": digest or sha256(index.read_bytes()).hexdigest(),
    }
    index.with_name(index.name + ".json").write_text(json.dumps(meta))


def _setup(tmp_path: Path) -> tuple[Path, Path]:
    frame = tmp_path / "frame.csv"
    rows = "".join(f"{ico},services,{i + 1}\n" for i, ico in enumerate(ICOS))
    frame.write_text("ico,industry,employees\n" + rows)
    sample_dir = tmp_path / "draw"
    assert sample(frame, sample_dir, seed=17, per_stratum=10) == 0
    index = tmp_path / "entities.csv"
    index.write_text(
        "ico,entity_id\n"
        "00000001,101\n"
        "00000002,102\n"
        "00000004,104\n"
        "00000004,105\n"
        "00000005,106\n"
        "00000006,107\n"
        "00000007,108\n"
        "00000008,109\n"
    )
    _write_sidecar(index)
    return sample_dir, index


def _noop(_: float) -> None:
    """No-op sleep so tests skip rate-limit and backoff waits."""


def _run(tmp_path: Path, out: Path, budget: int, **kwargs) -> dict:
    sample_dir, index = kwargs.pop("setup")
    rc = collect(sample_dir, index, 2019, 2025, budget, out, sleep=_noop, **kwargs)
    assert rc == 0
    return json.loads((out / "collection.json").read_text())


def test_collect_outcomes(tmp_path):
    sample_dir, index = _setup(tmp_path)
    out = tmp_path / "collection"
    calls: list = []
    transport = _transport(_world(), calls)
    report = _run(tmp_path, out, 100, setup=(sample_dir, index), transport=transport)
    assert report["complete"] is True
    statuses = {row["ico"]: row["status"] for row in report["results"]}
    assert statuses == {
        "00000001": "collected",
        "00000002": "no_filings",
        "00000003": "no_index_entry",
        "00000004": "ambiguous_index",
        "00000005": "identity_mismatch",
        "00000006": "tombstone",
        "00000007": "not_found",
        "00000008": "incomplete",
    }
    assert report["outcomes"] == {
        "ambiguous_index": 1,
        "collected": 1,
        "identity_mismatch": 1,
        "no_filings": 1,
        "incomplete": 1,
        "no_index_entry": 1,
        "not_found": 1,
        "tombstone": 1,
    }
    # The 404 firm never stalls the rest of the queue.
    assert ("uctovna-jednotka", "108") in calls
    # Ambiguous and mismatched entities are never descended into.
    assert ("uctovna-jednotka", "104") not in calls
    assert ("uctovna-jednotka", "105") not in calls
    assert ("uctovna-zavierka", "250") not in calls
    # Out-of-range filings skip reports; broken filing links block expansion.
    assert ("uctovny-vykaz", "302") not in calls
    assert ("uctovny-vykaz", "303") not in calls
    assert ("uctovny-vykaz", "301") in calls

    rows = {row["ico"]: row for row in report["results"]}
    first = rows["00000001"]
    assert first["years"] == {"2023": 1}
    filings = [
        (f["period_end"], f["in_range"], f["reports_cached"]) for f in first["filings"]
    ]
    assert filings == [
        ("2018-12", False, None),
        ("2023-12", True, 1),
    ]
    assert rows["00000004"]["entity_ids"] == ["104", "105"]
    assert rows["00000008"]["errors"] == ["filing_link_mismatch:203"]
    assert report["index"]["vintage"] == "2026-12-01"
    assert report["years"] == list(range(2019, 2026))

    # The collection cache feeds current_objects and sk coverage unchanged.
    objs = current_objects(out)
    assert objs["entity"][101]["ico"] == "00000001"
    assert 107 not in objs["entity"]
    cov = tmp_path / "coverage"
    argv = [
        "sk",
        "coverage",
        "--input",
        str(out),
        "--sample",
        str(sample_dir),
        "--year",
        "2023",
        "--out",
        str(cov),
    ]
    assert main(argv) == 0
    data = json.loads((cov / "coverage.json").read_text())
    assert data["cache_complete"] is True
    assert data["firms"] == 8
    (row,) = data["rows"]
    assert row["sampled"] == 8
    assert row["outcomes"] == {"absent_entity": 5, "no_report": 2, "positive_sales": 1}


def test_restart_equivalence(tmp_path):
    sample_dir, index = _setup(tmp_path)
    capped = tmp_path / "capped"
    first = _run(
        tmp_path, capped, 1, setup=(sample_dir, index), transport=_transport(_world())
    )
    assert first["complete"] is False
    # Only index-derived outcomes are final; every fetch-dependent firm is provisional.
    final = {
        "collected",
        "no_filings",
        "not_found",
        "fetch_error",
        "tombstone",
        "identity_mismatch",
    }
    assert not final & {row["status"] for row in first["results"]}
    resumed = _run(
        tmp_path, capped, 100, setup=(sample_dir, index), transport=_transport(_world())
    )
    assert resumed["complete"] is True
    single = tmp_path / "single"
    uninterrupted = _run(
        tmp_path, single, 100, setup=(sample_dir, index), transport=_transport(_world())
    )
    assert uninterrupted["complete"] is True
    capped_text = (capped / "collection.json").read_text()
    single_text = (single / "collection.json").read_text()
    assert capped_text == single_text
    # Resuming re-derives every firm; nothing is fetched twice.
    manifest = json.loads((capped / "manifest.json").read_text())
    entity_keys = [
        e["task_key"] for e in manifest["log"] if e["task_key"].startswith("entity:")
    ]
    assert len(entity_keys) == len(set(entity_keys))


def test_retries_counted_and_capped(tmp_path):
    sample_dir, index = _setup(tmp_path)
    out = tmp_path / "retry"
    fails = {("uctovna-jednotka", "101"): 2}
    transport = _transport(_world(), fails=fails)
    report = _run(tmp_path, out, 100, setup=(sample_dir, index), transport=transport)
    manifest = json.loads((out / "manifest.json").read_text())
    attempts = [e["status"] for e in manifest["log"] if e["task_key"] == "entity:101"]
    assert attempts == [429, 429, 200]
    assert manifest["requests_used"] >= 3
    statuses = {row["ico"]: row["status"] for row in report["results"]}
    assert statuses["00000001"] == "collected"

    # A retry-storm cap stays provisional and resumable.
    capped = tmp_path / "storm"
    fails = {("uctovna-jednotka", "101"): 99}
    transport = _transport(_world(), fails=fails)
    partial = _run(tmp_path, capped, 3, setup=(sample_dir, index), transport=transport)
    assert partial["complete"] is False
    statuses = {row["ico"]: row["status"] for row in partial["results"]}
    assert statuses["00000001"] == "provisional"
    healthy = _transport(_world())
    healed = _run(tmp_path, capped, 100, setup=(sample_dir, index), transport=healthy)
    assert healed["complete"] is True
    statuses = {row["ico"]: row["status"] for row in healed["results"]}
    assert statuses["00000001"] == "collected"


def test_resume_refuses_changed_inputs(tmp_path):
    sample_dir, index = _setup(tmp_path)
    out = tmp_path / "collection"
    _run(tmp_path, out, 1, setup=(sample_dir, index), transport=_transport(_world()))
    with pytest.raises(ValueError, match="changing inputs or years"):
        collect(
            sample_dir,
            index,
            2020,
            2025,
            100,
            out,
            transport=_transport(_world()),
            sleep=_noop,
        )
    other = tmp_path / "other.csv"
    other.write_text(index.read_text().replace("00000001,101", "00000001,199"))
    _write_sidecar(other)
    with pytest.raises(ValueError, match="changing inputs or years"):
        collect(
            sample_dir,
            other,
            2019,
            2025,
            100,
            out,
            transport=_transport(_world()),
            sleep=_noop,
        )
    with (sample_dir / "sample.csv").open("a") as stream:
        stream.write("00000009,services,1\n")
    with pytest.raises(ValueError, match="Sample digest"):
        collect(
            sample_dir,
            index,
            2019,
            2025,
            100,
            out,
            transport=_transport(_world()),
            sleep=_noop,
        )


@pytest.mark.parametrize(
    "broken",
    [
        "sidecar",
        "digest",
        "vintage",
        "source",
        "header",
        "duplicate",
        "ico",
        "entity_id",
    ],
)
def test_index_validation(tmp_path, broken):
    sample_dir, index = _setup(tmp_path)
    sidecar = index.with_name(index.name + ".json")
    if broken == "sidecar":
        sidecar.unlink()
    elif broken == "digest":
        _write_sidecar(index, digest="0" * 64)
    elif broken == "vintage":
        _write_sidecar(index, vintage="2026-11-01")
    elif broken == "source":
        meta = json.loads(sidecar.read_text())
        meta["source"] = ""
        sidecar.write_text(json.dumps(meta))
    else:
        text = index.read_text()
        if broken == "header":
            text = text.replace("ico,entity_id", "ico,eid")
        elif broken == "duplicate":
            text += "00000001,101\n"
        elif broken == "ico":
            text = text.replace("00000002,102", "1234567,102")
        elif broken == "entity_id":
            text = text.replace("00000002,102", "00000002,0102")
        index.write_text(text)
        _write_sidecar(index)
    out = tmp_path / "collection"
    with pytest.raises(ValueError):
        collect(
            sample_dir,
            index,
            2019,
            2025,
            10,
            out,
            transport=_transport(_world()),
            sleep=_noop,
        )
    assert not out.exists()


def test_cannot_mix_feed_and_collection(tmp_path):
    sample_dir, index = _setup(tmp_path)
    page_world = {("uctovne-jednotky", ""): {"id[]": [], "existujeDalsieId": False}}
    coll = tmp_path / "coll"
    _run(tmp_path, coll, 1, setup=(sample_dir, index), transport=_transport(_world()))
    with pytest.raises(ValueError, match="cannot mix"):
        fetch(
            coll,
            "2024-01-01",
            1,
            10,
            transport=_transport(page_world),
            sleep=_noop,
        )
    feed = tmp_path / "feed"
    fetch(
        feed,
        "2024-01-01",
        1,
        10,
        transport=_transport(page_world),
        sleep=_noop,
    )
    with pytest.raises(ValueError, match="cannot mix"):
        collect(
            sample_dir,
            index,
            2019,
            2025,
            10,
            feed,
            transport=_transport(_world()),
            sleep=_noop,
        )


def test_corrupt_cache_stops_run(tmp_path):
    sample_dir, index = _setup(tmp_path)
    out = tmp_path / "collection"
    _run(tmp_path, out, 100, setup=(sample_dir, index), transport=_transport(_world()))
    manifest = json.loads((out / "manifest.json").read_text())
    digest = manifest["hash_index"]["entity"]["101"]["sha256"]
    (out / "raw" / digest).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="corrupt cache"):
        collect(
            sample_dir,
            index,
            2019,
            2025,
            100,
            out,
            transport=_transport(_world()),
            sleep=_noop,
        )


def test_cli_collect(tmp_path, monkeypatch):
    sample_dir, index = _setup(tmp_path)
    out = tmp_path / "collection"
    captured: dict = {}

    def fake_collect(
        sample,
        idx,
        from_year,
        to_year,
        max_requests,
        dest,
        *,
        rps=1.0,
        previous_sample=None,
        previous_index=None,
    ):
        captured.update(
            sample=sample,
            index=idx,
            from_year=from_year,
            to_year=to_year,
            max_requests=max_requests,
            out=dest,
            rps=rps,
            previous_sample=previous_sample,
            previous_index=previous_index,
        )
        return 0

    monkeypatch.setattr("firmetry.sk_collect.collect", fake_collect)
    args = [
        "sk",
        "collect",
        "--sample",
        str(sample_dir),
        "--index",
        str(index),
        "--from-year",
        "2019",
        "--to-year",
        "2025",
        "--max-requests",
        "500",
        "--out",
        str(out),
    ]
    assert main(args) == 0
    assert captured == {
        "sample": sample_dir,
        "index": index,
        "from_year": 2019,
        "to_year": 2025,
        "max_requests": 500,
        "out": out,
        "rps": 1.0,
        "previous_sample": None,
        "previous_index": None,
    }
    assert main(args + ["--rps", "2"]) == 0
    assert captured["rps"] == 2.0
    prev_draw, prev_index = tmp_path / "prev-draw", tmp_path / "prev-index.csv"
    args += [
        "--rps",
        "2",
        "--previous-sample",
        str(prev_draw),
        "--previous-index",
        str(prev_index),
    ]
    assert main(args) == 0
    assert captured["previous_sample"] == prev_draw
    assert captured["previous_index"] == prev_index
    # A missing sidecar fails validation before any network access.
    monkeypatch.undo()
    index.with_name(index.name + ".json").unlink()
    assert main(args) == 2


def test_retry_limit_across_batches(tmp_path):
    setup = _setup(tmp_path)
    calls = []
    key = ("uctovna-jednotka", "101")
    transport = _transport(_world(), calls, {key: 100})
    for budget in (1, 1, 1, 100):
        report = _run(
            tmp_path, tmp_path / "cache", budget, setup=setup, transport=transport
        )
    assert calls.count(key) == 4
    assert report["results"][0]["status"] == "fetch_error"
    assert report["results"][1]["status"] == "no_filings"


@pytest.mark.parametrize(
    "missing",
    [("uctovna-zavierka", "201"), ("uctovny-vykaz", "301"), ("sablona", "699")],
)
def test_missing_descendants(tmp_path, missing):
    world = _world()
    del world[missing]
    row = _run(
        tmp_path,
        tmp_path / "cache",
        100,
        setup=_setup(tmp_path),
        transport=_transport(world),
    )["results"][0]
    assert row["status"] == "incomplete"
    assert row["errors"]


def test_wrong_report_parent(tmp_path):
    world = _world()
    world["uctovny-vykaz", "301"]["idUctovnejZavierky"] = 999
    calls = []
    row = _run(
        tmp_path,
        tmp_path / "cache",
        100,
        setup=_setup(tmp_path),
        transport=_transport(world, calls),
    )["results"][0]
    assert row["errors"] == ["report_link_mismatch:301"]
    assert ("sablona", "699") not in calls


def test_changed_provenance(tmp_path):
    draw, index = _setup(tmp_path)
    out = tmp_path / "cache"
    _run(tmp_path, out, 1, setup=(draw, index), transport=_transport(_world()))
    _write_sidecar(index, source="changed")
    with pytest.raises(ValueError, match="changing inputs"):
        collect(draw, index, 2019, 2025, 1, out, transport=_transport({}), sleep=_noop)
    _write_sidecar(index)
    manifest = draw / "manifest.json"
    manifest.write_text(
        json.dumps({**json.loads(manifest.read_text()), "frame_date": "2025-01-01"})
    )
    with pytest.raises(ValueError, match="frame dates"):
        collect(draw, index, 2019, 2025, 1, out, transport=_transport({}), sleep=_noop)


def test_conflicting_index_id(tmp_path):
    draw, index = _setup(tmp_path)
    with index.open("a") as stream:
        stream.write("00000003,101\n")
    _write_sidecar(index)
    with pytest.raises(ValueError, match="Conflicting"):
        collect(
            draw,
            index,
            2019,
            2025,
            1,
            tmp_path / "cache",
            transport=_transport({}),
            sleep=_noop,
        )


_EXT_ICOS = ["11111111", "22222222", "33333333", "44444444"]
_EXT_EIDS = {ico: str(101 + i) for i, ico in enumerate(_EXT_ICOS)}


def _ext_write_frame(path: Path, icos: list[str]) -> Path:
    path.write_text(
        "ico,industry,employees\n"
        + "".join(f"{ico},services,{i + 1}\n" for i, ico in enumerate(icos))
    )
    return path


def _ext_write_index(path: Path, rows: list[tuple[str, str]]) -> Path:
    path.write_text("ico,entity_id\n" + "".join(f"{ico},{eid}\n" for ico, eid in rows))
    _write_sidecar(path)
    return path


def _ext_world() -> dict:
    """Every extension-test firm has one in-window filing with a report."""
    report = _fixture("report")
    world: dict = {("sablona", "699"): _fixture("template")}
    for ico in _EXT_ICOS:
        eid = int(_EXT_EIDS[ico])
        fid, rid = eid + 100, eid + 200
        world[("uctovna-jednotka", str(eid))] = {
            "id": eid,
            "ico": ico,
            "idUctovnychZavierok": [fid],
        }
        world[("uctovna-zavierka", str(fid))] = _filing(
            fid, eid, "2023-01", "2023-12", "2024-04-02", [rid]
        )
        world[("uctovny-vykaz", str(rid))] = {
            **report,
            "id": rid,
            "idUctovnejZavierky": fid,
        }
    return world


def _ext_env(tmp_path: Path) -> dict:
    """A frozen 2-firm draw and its 4-firm superset with matching indexes."""
    frame = _ext_write_frame(tmp_path / "frame.csv", _EXT_ICOS)
    draw_small = tmp_path / "draw-small"
    draw_big = tmp_path / "draw-big"
    assert sample(frame, draw_small, seed=17, per_stratum=2) == 0
    assert sample(frame, draw_big, seed=17, per_stratum=4) == 0
    small_icos = list(read_frozen_sample(draw_small)[0])
    return {
        "frame": frame,
        "draw_small": draw_small,
        "draw_big": draw_big,
        "index_small": _ext_write_index(
            tmp_path / "entities-small.csv",
            [(ico, _EXT_EIDS[ico]) for ico in small_icos],
        ),
        "index_big": _ext_write_index(
            tmp_path / "entities-big.csv",
            [(ico, _EXT_EIDS[ico]) for ico in _EXT_ICOS],
        ),
        "small_icos": small_icos,
        "out": tmp_path / "cache",
    }


def test_extend_cache_superset(tmp_path):
    env = _ext_env(tmp_path)
    calls: list = []
    first = _run(
        tmp_path,
        env["out"],
        100,
        setup=(env["draw_small"], env["index_small"]),
        transport=_transport(_ext_world(), calls),
    )
    assert first["complete"] is True
    assert [row["status"] for row in first["results"]] == ["collected"] * 2
    calls.clear()
    rc = collect(
        env["draw_big"],
        env["index_big"],
        2019,
        2025,
        100,
        env["out"],
        transport=_transport(_ext_world(), calls),
        sleep=_noop,
        previous_sample=env["draw_small"],
        previous_index=env["index_small"],
    )
    assert rc == 0
    report = json.loads((env["out"] / "collection.json").read_text())
    assert report["complete"] is True
    assert report["firms"] == 4
    assert {row["ico"]: row["status"] for row in report["results"]} == {
        ico: "collected" for ico in _EXT_ICOS
    }
    manifest = json.loads((env["out"] / "manifest.json").read_text())
    assert manifest["config"]["firms"] == 4
    assert len(manifest["extensions"]) == 1
    entry = manifest["extensions"][0]
    assert entry["firms"] == 2
    assert entry["added_tasks"] == 2
    assert entry["sample_sha256"] == read_frozen_sample(env["draw_small"])[1]
    new_icos = set(_EXT_ICOS) - set(env["small_icos"])
    entity_calls = {oid for kind, oid in calls if kind == "uctovna-jednotka"}
    assert entity_calls == {_EXT_EIDS[ico] for ico in new_icos}


def test_extend_requires_previous_flags(tmp_path):
    env = _ext_env(tmp_path)
    _run(
        tmp_path,
        env["out"],
        100,
        setup=(env["draw_small"], env["index_small"]),
        transport=_transport(_ext_world()),
    )
    with pytest.raises(ValueError, match="extend it with"):
        collect(
            env["draw_big"],
            env["index_big"],
            2019,
            2025,
            100,
            env["out"],
            transport=_transport({}),
            sleep=_noop,
        )
    manifest = json.loads((env["out"] / "manifest.json").read_text())
    assert manifest["config"]["firms"] == 2
    assert "extensions" not in manifest


def test_extend_rejects_missing_previous_firm(tmp_path):
    env = _ext_env(tmp_path)
    dropped = env["small_icos"][0]
    frame_drop = _ext_write_frame(
        tmp_path / "frame-drop.csv", [ico for ico in _EXT_ICOS if ico != dropped]
    )
    draw_drop = tmp_path / "draw-drop"
    assert sample(frame_drop, draw_drop, seed=17, per_stratum=4) == 0
    _run(
        tmp_path,
        env["out"],
        100,
        setup=(env["draw_small"], env["index_small"]),
        transport=_transport(_ext_world()),
    )
    with pytest.raises(ValueError, match="every previous firm"):
        collect(
            draw_drop,
            env["index_big"],
            2019,
            2025,
            100,
            env["out"],
            transport=_transport({}),
            sleep=_noop,
            previous_sample=env["draw_small"],
            previous_index=env["index_small"],
        )


def test_extend_rejects_changed_index_row(tmp_path):
    env = _ext_env(tmp_path)
    changed = env["small_icos"][0]
    index_changed = _ext_write_index(
        tmp_path / "entities-changed.csv",
        [(ico, "999" if ico == changed else _EXT_EIDS[ico]) for ico in _EXT_ICOS],
    )
    _run(
        tmp_path,
        env["out"],
        100,
        setup=(env["draw_small"], env["index_small"]),
        transport=_transport(_ext_world()),
    )
    with pytest.raises(ValueError, match="Index row changed"):
        collect(
            env["draw_big"],
            index_changed,
            2019,
            2025,
            100,
            env["out"],
            transport=_transport({}),
            sleep=_noop,
            previous_sample=env["draw_small"],
            previous_index=env["index_small"],
        )


def test_extend_rejects_year_change(tmp_path):
    env = _ext_env(tmp_path)
    _run(
        tmp_path,
        env["out"],
        100,
        setup=(env["draw_small"], env["index_small"]),
        transport=_transport(_ext_world()),
    )
    with pytest.raises(ValueError, match="year range"):
        collect(
            env["draw_big"],
            env["index_big"],
            2020,
            2025,
            100,
            env["out"],
            transport=_transport({}),
            sleep=_noop,
            previous_sample=env["draw_small"],
            previous_index=env["index_small"],
        )
