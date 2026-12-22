"""Tests for firmetry.registry – F02 Slovak RÚZ adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from firmetry.registry import current_objects, fetch

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ok(body: dict | list | bytes) -> tuple[int, bytes, dict]:
    if isinstance(body, bytes):
        return 200, body, {}
    return 200, json.dumps(body).encode(), {}


def _err(status: int, body: bytes = b"") -> tuple[int, bytes, dict]:
    return status, body, {}


def _make_transport(responses: dict[str, tuple[int, bytes, dict]]):
    """Return a transport callable that looks up by URL substring."""

    def transport(url: str) -> tuple[int, bytes, dict]:
        for key, resp in responses.items():
            if key in url:
                if key == "uctovna-jednotka" and resp[0] == 200:
                    return _ok(json.loads(resp[1]) | {"id": url.split("id=")[1]})
                return resp
        return _err(404)

    return transport


def _entity_page(ids: list[str], has_more: bool = False) -> dict:
    return {"id[]": ids, "existujeDalsieId": has_more}


def _entity_detail(eid: str, filings: list[str] | None = None) -> dict:
    obj: dict[str, Any] = {"id": eid, "ico": "12345678", "stav": "AKTIVNÁ"}
    if filings is not None:
        obj["idUctovnychZavierok"] = filings
    return obj


def _filing_detail(
    fid: str, reports: list[str] | None = None, template: str | None = None
) -> dict:
    obj: dict[str, Any] = {"id": fid, "idUctovnejZavierky": "e1", "stav": "AKTIVNÁ"}
    if reports is not None:
        obj["idUctovnychVykazov"] = reports
    if template is not None:
        obj["idSablony"] = template
    return obj


def _report_detail(rid: str, template: str | None = None) -> dict:
    obj: dict[str, Any] = {"id": rid, "idUctovnejZavierky": "f1", "stav": "AKTIVNÁ"}
    if template is not None:
        obj["idSablony"] = template
    return obj


def _template_detail(tid: str) -> dict:
    return {"id": tid, "nazov": "Test", "stav": "AKTIVNÁ"}


def _tombstone(oid: str) -> dict:
    return {"id": oid, "stav": "ZMAZANÉ"}


def _noop_sleep(_: float) -> None:
    pass


def _fixed_clock(start: float = 1735689600.0):
    t = [start]

    def clock() -> float:
        val = t[0]
        t[0] += 0.001
        return val

    return clock


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def out_dir(tmp_path: Path) -> Path:
    return tmp_path / "sk_cache"


# ---------------------------------------------------------------------------
# 1. Basic traversal – single entity, one filing, one report, one template
# ---------------------------------------------------------------------------


class TestBasicTraversal:
    def test_single_entity_completes(self, out_dir: Path) -> None:
        responses = {
            "uctovne-jednotky": _ok(_entity_page(["1"])),
            "uctovna-jednotka": _ok(_entity_detail("1", ["1"])),
            "uctovna-zavierka": _ok(_filing_detail("1", ["1"], "1")),
            "uctovny-vykaz": _ok(_report_detail("1", "1")),
            "sablona": _ok(_template_detail("1")),
        }
        result = fetch(
            out_dir,
            since="2024-01-01",
            max_entities=10,
            max_requests=50,
            transport=_make_transport(responses),
            clock=_fixed_clock(),
            sleep=_noop_sleep,
        )
        assert result["complete"] is True
        assert result["requests_used"] <= 50

        objs = current_objects(out_dir)
        assert 1 in objs["entity"]
        assert 1 in objs["filing"]
        assert 1 in objs["report"]
        assert 1 in objs["template"]

    def test_raw_cache_files_exist(self, out_dir: Path) -> None:
        responses = {
            "uctovne-jednotky": _ok(_entity_page(["1"])),
            "uctovna-jednotka": _ok(_entity_detail("1", [])),
        }
        fetch(
            out_dir,
            since="2024-01-01",
            max_entities=10,
            max_requests=20,
            transport=_make_transport(responses),
            clock=_fixed_clock(),
            sleep=_noop_sleep,
        )
        meta = json.loads((out_dir / "manifest.json").read_text())["log"][-1]
        assert (out_dir / "raw" / meta["sha256"]).read_bytes() == responses[
            "uctovna-jednotka"
        ][1]
        assert "sha256" in meta
        assert len(meta["sha256"]) == 64

    def test_manifest_written(self, out_dir: Path) -> None:
        responses = {
            "uctovne-jednotky": _ok(_entity_page(["1"])),
            "uctovna-jednotka": _ok(_entity_detail("1", [])),
        }
        fetch(
            out_dir,
            since="2024-01-01",
            max_entities=10,
            max_requests=20,
            transport=_make_transport(responses),
            clock=_fixed_clock(),
            sleep=_noop_sleep,
        )
        mf = json.loads((out_dir / "manifest.json").read_text())
        assert mf["complete"] is True
        assert mf["watermarks"]["entity"] == "2025-01-01"


# ---------------------------------------------------------------------------
# 2. Pagination
# ---------------------------------------------------------------------------


class TestPagination:
    def test_two_pages_of_entities(self, out_dir: Path) -> None:
        page1 = _entity_page(["1", "2"], has_more=True)
        page2 = _entity_page(["3"])
        {
            "uctovne-jednotky": _ok(page1),
            "uctovna-jednotka": _ok(_entity_detail("1", [])),
        }
        call_count = [0]

        def transport(url: str) -> tuple[int, bytes, dict]:
            if "uctovne-jednotky" in url:
                call_count[0] += 1
                if call_count[0] == 1:
                    return _ok(page1)
                return _ok(page2)
            if "uctovna-jednotka" in url:
                return _ok(_entity_detail(url.split("id=")[1], []))
            return _err(404)

        result = fetch(
            out_dir,
            since="2024-01-01",
            max_entities=10,
            max_requests=50,
            transport=transport,
            clock=_fixed_clock(),
            sleep=_noop_sleep,
        )
        assert result["complete"] is True
        objs = current_objects(out_dir)
        assert 1 in objs["entity"]
        assert 2 in objs["entity"]
        assert 3 in objs["entity"]

    def test_empty_page_with_more_flag_raises(self, out_dir: Path) -> None:
        bad_page = {"id[]": [], "existujeDalsieId": True}
        responses = {"uctovne-jednotky": _ok(bad_page)}
        with pytest.raises(ValueError, match="empty or repeated cursor"):
            fetch(
                out_dir,
                since="2024-01-01",
                max_entities=10,
                max_requests=20,
                transport=_make_transport(responses),
                clock=_fixed_clock(),
                sleep=_noop_sleep,
            )


# ---------------------------------------------------------------------------
# 3. Request budget exhaustion → incomplete, resumable
# ---------------------------------------------------------------------------


class TestBudgetExhaustion:
    def test_budget_cap_marks_incomplete(self, out_dir: Path) -> None:
        responses = {
            "uctovne-jednotky": _ok(_entity_page(["1", "2", "3"])),
            "uctovna-jednotka": _ok(_entity_detail("1", [])),
        }
        result = fetch(
            out_dir,
            since="2024-01-01",
            max_entities=10,
            max_requests=2,
            transport=_make_transport(responses),
            clock=_fixed_clock(),
            sleep=_noop_sleep,
        )
        assert result["complete"] is False
        mf = json.loads((out_dir / "manifest.json").read_text())
        assert mf["complete"] is False
        assert mf["requests_used"] <= 2

    def test_max_entities_cap(self, out_dir: Path) -> None:
        responses = {
            "uctovne-jednotky": _ok(_entity_page(["1", "2", "3"])),
            "uctovna-jednotka": _ok(_entity_detail("1", [])),
        }
        result = fetch(
            out_dir,
            since="2024-01-01",
            max_entities=1,
            max_requests=100,
            transport=_make_transport(responses),
            clock=_fixed_clock(),
            sleep=_noop_sleep,
        )
        assert result["complete"] is False

    def test_resume_after_budget_exhaustion(self, out_dir: Path) -> None:
        responses = {
            "uctovne-jednotky": _ok(_entity_page(["1", "2"])),
            "uctovna-jednotka": _ok(_entity_detail("1", [])),
        }
        r1 = fetch(
            out_dir,
            since="2024-01-01",
            max_entities=10,
            max_requests=1,
            transport=_make_transport(responses),
            clock=_fixed_clock(),
            sleep=_noop_sleep,
        )
        assert r1["complete"] is False

        r2 = fetch(
            out_dir,
            since="2024-01-01",
            max_entities=10,
            max_requests=100,
            transport=_make_transport(responses),
            clock=_fixed_clock(),
            sleep=_noop_sleep,
        )
        assert r2["complete"] is True
        objs = current_objects(out_dir)
        assert 1 in objs["entity"]


# ---------------------------------------------------------------------------
# 4. Retries with backoff
# ---------------------------------------------------------------------------


class TestRetries:
    def test_retries_on_429_then_succeeds(self, out_dir: Path) -> None:
        call_log: list[int] = []

        def transport(url: str) -> tuple[int, bytes, dict]:
            if "uctovne-jednotky" in url:
                call_log.append(1)
                if len(call_log) == 1:
                    return _err(429)
                return _ok(_entity_page(["1"]))
            if "uctovna-jednotka" in url:
                return _ok(_entity_detail("1", []))
            return _err(404)

        result = fetch(
            out_dir,
            since="2024-01-01",
            max_entities=10,
            max_requests=20,
            transport=transport,
            clock=_fixed_clock(),
            sleep=_noop_sleep,
        )
        assert result["complete"] is True
        assert len(call_log) == 2

    def test_retries_on_500(self, out_dir: Path) -> None:
        attempts = [0]

        def transport(url: str) -> tuple[int, bytes, dict]:
            if "uctovne-jednotky" in url:
                attempts[0] += 1
                if attempts[0] <= 2:
                    return _err(500)
                return _ok(_entity_page(["1"]))
            if "uctovna-jednotka" in url:
                return _ok(_entity_detail("1", []))
            return _err(404)

        result = fetch(
            out_dir,
            since="2024-01-01",
            max_entities=10,
            max_requests=30,
            transport=transport,
            clock=_fixed_clock(),
            sleep=_noop_sleep,
        )
        assert result["complete"] is True

    def test_exhausted_retries_marks_incomplete(self, out_dir: Path) -> None:
        def transport(url: str) -> tuple[int, bytes, dict]:
            if "uctovne-jednotky" in url:
                return _err(503)
            return _err(404)

        result = fetch(
            out_dir,
            since="2024-01-01",
            max_entities=10,
            max_requests=50,
            transport=transport,
            clock=_fixed_clock(),
            sleep=_noop_sleep,
        )
        assert result["complete"] is False

    def test_retry_after_header_respected(self, out_dir: Path) -> None:
        slept: list[float] = []
        attempts = [0]

        def transport(url: str) -> tuple[int, bytes, dict]:
            if "uctovne-jednotky" in url:
                attempts[0] += 1
                if attempts[0] == 1:
                    return 429, b"", {"Retry-After": "5"}
                return _ok(_entity_page(["1"]))
            if "uctovna-jednotka" in url:
                return _ok(_entity_detail("1", []))
            return _err(404)

        fetch(
            out_dir,
            since="2024-01-01",
            max_entities=10,
            max_requests=20,
            transport=transport,
            clock=_fixed_clock(),
            sleep=lambda s: slept.append(s),
        )
        assert 5.0 in slept


# ---------------------------------------------------------------------------
# 5. Tombstones
# ---------------------------------------------------------------------------


class TestTombstones:
    def test_tombstone_excluded_from_current(self, out_dir: Path) -> None:
        responses = {
            "uctovne-jednotky": _ok(_entity_page(["1"])),
            "uctovna-jednotka": _ok(_tombstone("1")),
        }
        fetch(
            out_dir,
            since="2024-01-01",
            max_entities=10,
            max_requests=20,
            transport=_make_transport(responses),
            clock=_fixed_clock(),
            sleep=_noop_sleep,
        )
        objs = current_objects(out_dir)
        assert 1 not in objs["entity"]

    def test_tombstone_raw_still_cached(self, out_dir: Path) -> None:
        responses = {
            "uctovne-jednotky": _ok(_entity_page(["1"])),
            "uctovna-jednotka": _ok(_tombstone("1")),
        }
        fetch(
            out_dir,
            since="2024-01-01",
            max_entities=10,
            max_requests=20,
            transport=_make_transport(responses),
            clock=_fixed_clock(),
            sleep=_noop_sleep,
        )
        mf = json.loads((out_dir / "manifest.json").read_text())
        hi = mf["hash_index"]["entity"]["1"]
        assert hi["tombstone"] is True


# ---------------------------------------------------------------------------
# 6. Missing optional keys
# ---------------------------------------------------------------------------


class TestMissingKeys:
    def test_entity_without_filings(self, out_dir: Path) -> None:
        responses = {
            "uctovne-jednotky": _ok(_entity_page(["1"])),
            "uctovna-jednotka": _ok({"id": "1", "ico": "11111111"}),
        }
        result = fetch(
            out_dir,
            since="2024-01-01",
            max_entities=10,
            max_requests=20,
            transport=_make_transport(responses),
            clock=_fixed_clock(),
            sleep=_noop_sleep,
        )
        assert result["complete"] is True

    def test_filing_without_reports(self, out_dir: Path) -> None:
        responses = {
            "uctovne-jednotky": _ok(_entity_page(["1"])),
            "uctovna-jednotka": _ok(_entity_detail("1", ["1"])),
            "uctovna-zavierka": _ok({"id": "1", "idUctovnejZavierky": "1"}),
        }
        result = fetch(
            out_dir,
            since="2024-01-01",
            max_entities=10,
            max_requests=20,
            transport=_make_transport(responses),
            clock=_fixed_clock(),
            sleep=_noop_sleep,
        )
        assert result["complete"] is True
        objs = current_objects(out_dir)
        assert 1 in objs["filing"]
        assert len(objs["report"]) == 0


# ---------------------------------------------------------------------------
# 7. Deep traversal – entity → filing → report → template
# ---------------------------------------------------------------------------


class TestDeepTraversal:
    def test_full_chain(self, out_dir: Path) -> None:
        responses = {
            "uctovne-jednotky": _ok(_entity_page(["1"])),
            "uctovna-jednotka": _ok(_entity_detail("1", ["1"])),
            "uctovna-zavierka": _ok(_filing_detail("1", ["1"], "1")),
            "uctovny-vykaz": _ok(_report_detail("1", "1")),
            "sablona": _ok(_template_detail("1")),
        }
        result = fetch(
            out_dir,
            since="2024-01-01",
            max_entities=10,
            max_requests=50,
            transport=_make_transport(responses),
            clock=_fixed_clock(),
            sleep=_noop_sleep,
        )
        assert result["complete"] is True
        objs = current_objects(out_dir)
        assert set(objs.keys()) == {"entity", "filing", "report", "template"}
        assert 1 in objs["entity"]
        assert 1 in objs["filing"]
        assert 1 in objs["report"]
        assert 1 in objs["template"]


# ---------------------------------------------------------------------------
# 8. Idempotency / deduplication
# ---------------------------------------------------------------------------


class TestIdempotency:
    def test_double_fetch_no_duplicates(self, out_dir: Path) -> None:
        responses = {
            "uctovne-jednotky": _ok(_entity_page(["1"])),
            "uctovna-jednotka": _ok(_entity_detail("1", [])),
        }
        fetch(
            out_dir,
            since="2024-01-01",
            max_entities=10,
            max_requests=20,
            transport=_make_transport(responses),
            clock=_fixed_clock(),
            sleep=_noop_sleep,
        )
        fetch(
            out_dir,
            since="2024-01-01",
            max_entities=10,
            max_requests=20,
            transport=_make_transport(responses),
            clock=_fixed_clock(),
            sleep=_noop_sleep,
        )
        mf = json.loads((out_dir / "manifest.json").read_text())
        visited = mf["visited"]
        assert len(visited) == len(set(visited))


# ---------------------------------------------------------------------------


def test_version_and_deletion(out_dir):
    versions = []
    for obj in [
        {"id": 1, "ico": "00000001"},
        {"id": 1, "ico": "00000002"},
        {"id": 1, "stav": "ZMAZANÉ"},
    ]:
        state = fetch(
            out_dir,
            "2024-01-01",
            1,
            2,
            transport=_make_transport(
                {"uctovne-jednotky": _ok({"id": [1]}), "uctovna-jednotka": _ok(obj)}
            ),
            sleep=_noop_sleep,
        )
        versions.append(state["hash_index"]["entity"]["1"]["sha256"])
    assert len(set(versions)) == 3
    assert all((out_dir / "raw" / v).is_file() for v in versions)
    assert not current_objects(out_dir)["entity"]


def test_budget_includes_retries(out_dir):
    calls = []

    def transient(url):
        calls.append(url)
        raise TimeoutError

    state = fetch(out_dir, "2024-01-01", 1, 2, transport=transient, sleep=_noop_sleep)
    assert not state["complete"] and state["queue"]
    assert state["requests_used"] == len(calls) == 2
