"""D01 resolver acceptance tests, fully offline with a fake transport."""

import json
from datetime import UTC, datetime
from hashlib import sha256
from urllib.parse import parse_qs, urlparse

import pytest

from firmetry.sk_collect import read_index
from firmetry.sk_resolve import resolve
from firmetry.sk_sample import sample

FIXED = datetime(2026, 12, 23, tzinfo=UTC).timestamp()
FRAME_DATE = "2026-11-30"
VINTAGE = "2026-12-23"
ICOS = ["00000001", "00000002", "00000003"]


def _sample_dir(tmp_path, *, with_sidecar: bool = True):
    frame = tmp_path / "frame.csv"
    frame.write_text(
        "ico,industry,employees\n" + "".join(f"{ico},services,5\n" for ico in ICOS)
    )
    if with_sidecar:
        (tmp_path / "frame.json").write_text(
            json.dumps(
                {
                    "algorithm": "sk-frame-v1",
                    "frame_date": FRAME_DATE,
                    "provenance": {
                        "frame_sha256": sha256(frame.read_bytes()).hexdigest()
                    },
                }
            )
        )
    draw = tmp_path / "draw"
    assert sample(frame, draw, seed=17, per_stratum=10) == 0
    return draw


def _transport(pages: dict, entities: dict, calls: list | None = None):
    """Pages keyed ico -> {cursor: response}; entities keyed id string."""

    def transport(url: str) -> tuple[int, bytes, dict]:
        endpoint = urlparse(url).path.rstrip("/").split("/")[-1]
        qs = parse_qs(urlparse(url).query)
        if calls is not None:
            calls.append(endpoint)
        if endpoint == "uctovne-jednotky":
            ico = qs["ico"][0]
            responses = pages.get(ico)
            if responses is None:
                return 200, b"{}", {}  # empty result: the IČO is not registered
            cursor = qs.get("pokracovat-za-id", [""])[0]
            if cursor not in responses:
                return 404, b"", {}  # a cursor the world does not know
            return 200, json.dumps(responses[cursor]).encode(), {}
        if endpoint == "uctovna-jednotka":
            obj = entities.get(qs["id"][0])
            if obj is None:
                return 404, b"", {}
            return 200, json.dumps(obj).encode(), {}
        return 404, b"", {}

    return transport


def _entities(*pairs: tuple[str, str]) -> dict:
    return {eid: {"id": int(eid), "ico": ico} for eid, ico in pairs}


def test_resolve_writes_a_collectable_index(tmp_path):
    pages = {
        "00000001": {"": {"id": [101], "existujeDalsieId": False}},
        "00000002": {"": {"id": [102, 103], "existujeDalsieId": False}},
        "00000003": {"": {}},  # not found: the response omits id
    }
    entities = _entities(("101", "00000001"), ("102", "00000002"), ("103", "00000002"))
    calls: list[str] = []
    index = tmp_path / "entities.csv"
    assert (
        resolve(
            _sample_dir(tmp_path),
            tmp_path / "cache",
            index,
            100,
            transport=_transport(pages, entities, calls),
            clock=lambda: FIXED,
            sleep=lambda _: None,
        )
        == 0
    )
    assert (
        index.read_text() == "ico,entity_id\n00000001,101\n00000002,102\n00000002,103\n"
    )
    sidecar = json.loads(index.with_name(index.name + ".json").read_text())
    assert sidecar["complete"] is True
    assert (
        sidecar["firms"],
        sidecar["resolved"],
        sidecar["ambiguous"],
        sidecar["not_found"],
    ) == (3, 2, 1, 1)
    assert sidecar["frame_date"] == FRAME_DATE and sidecar["vintage"] == VINTAGE
    read_index(index)  # the sidecar and digest survive the collect reader
    assert set(calls) == {"uctovne-jednotky", "uctovna-jednotka"}  # never descends


def test_pagination_unions_continuation_pages(tmp_path):
    pages = {
        "00000001": {
            "": {"id": [101], "existujeDalsieId": True},
            "101": {"id": [102], "existujeDalsieId": False},
        }
    }
    entities = _entities(("101", "00000001"), ("102", "00000001"))
    index = tmp_path / "entities.csv"
    resolve(
        _sample_dir(tmp_path),
        tmp_path / "cache",
        index,
        100,
        transport=_transport(pages, entities),
        clock=lambda: FIXED,
        sleep=lambda _: None,
    )
    assert index.read_text() == "ico,entity_id\n00000001,101\n00000001,102\n"


def test_conflicting_entity_id_raises(tmp_path):
    pages = {
        "00000001": {"": {"id": [101], "existujeDalsieId": False}},
        "00000002": {"": {"id": [101], "existujeDalsieId": False}},
    }
    entities = _entities(("101", "00000001"))
    with pytest.raises(ValueError, match="both ico"):
        resolve(
            _sample_dir(tmp_path),
            tmp_path / "cache",
            tmp_path / "entities.csv",
            100,
            transport=_transport(pages, entities),
            clock=lambda: FIXED,
            sleep=lambda _: None,
        )


def test_partial_run_resumes_only_with_the_same_config(tmp_path):
    pages = {
        ico: {"": {"id": [100 + i], "existujeDalsieId": False}}
        for i, ico in enumerate(ICOS)
    }
    entities = _entities(*[(str(100 + i), ico) for i, ico in enumerate(ICOS)])
    draw = _sample_dir(tmp_path)
    cache = tmp_path / "cache"
    index = tmp_path / "entities.csv"
    transport = _transport(pages, entities)
    resolve(
        draw,
        cache,
        index,
        1,
        transport=transport,
        clock=lambda: FIXED,
        sleep=lambda _: None,
    )
    sidecar = json.loads(index.with_name(index.name + ".json").read_text())
    assert sidecar["complete"] is False
    with pytest.raises(ValueError, match="changing inputs"):
        resolve(
            draw,
            cache,
            index,
            100,
            since="2001-01-01",
            transport=transport,
            clock=lambda: FIXED,
            sleep=lambda _: None,
        )
    resolve(
        draw,
        cache,
        index,
        100,
        transport=transport,
        clock=lambda: FIXED,
        sleep=lambda _: None,
    )
    sidecar = json.loads(index.with_name(index.name + ".json").read_text())
    assert sidecar["complete"] is True and sidecar["resolved"] == 3


def test_sample_without_frame_date_is_rejected(tmp_path):
    draw = _sample_dir(tmp_path, with_sidecar=False)
    with pytest.raises(ValueError, match="no frame_date"):
        resolve(
            draw,
            tmp_path / "cache",
            tmp_path / "entities.csv",
            100,
            transport=_transport({}, {}),
            clock=lambda: FIXED,
            sleep=lambda _: None,
        )
