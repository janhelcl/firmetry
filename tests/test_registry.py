"""Tests for firmetry.registry – F02 Slovak RÚZ adapter."""

from __future__ import annotations

import json
import urllib.parse
from pathlib import Path
from typing import Any

import pytest

from firmetry.registry import current_objects, fetch, fetch_tasks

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
# 2b. IČO-scoped page tasks
# ---------------------------------------------------------------------------


class TestIcoScopedPageTasks:
    def test_two_ico_searches_keep_distinct_task_keys(self, out_dir: Path) -> None:
        seen: list[str] = []

        def transport(url: str) -> tuple[int, bytes, dict]:
            seen.append(url)
            if "uctovne-jednotky" in url:
                ico = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["ico"][0]
                entity_id = "11" if ico == "11111111" else "22"
                return _ok({"id": [entity_id], "existujeDalsieId": False})
            if "uctovna-jednotka" in url:
                eid = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["id"][0]
                return _ok({"id": eid, "ico": "00000000", "stav": "AKTIVNÁ"})
            return _err(404)

        tasks = [
            {"kind": "entity", "page": True, "ico": "11111111", "since": "1990-01-01"},
            {"kind": "entity", "page": True, "ico": "22222222", "since": "1990-01-01"},
        ]
        result = fetch_tasks(
            out_dir,
            tasks,
            config={"purpose": "test-ico-pages"},
            max_requests=20,
            transport=transport,
            clock=_fixed_clock(),
            sleep=_noop_sleep,
        )
        assert result["complete"] is True
        icos = [
            urllib.parse.parse_qs(urllib.parse.urlparse(u).query).get("ico", [None])[0]
            for u in seen
            if "uctovne-jednotky" in u
        ]
        assert icos == ["11111111", "22222222"]
        assert "page:entity:1990-01-01:|11111111" in result["visited"]
        assert "page:entity:1990-01-01:|22222222" in result["visited"]
        assert set(current_objects(out_dir)["entity"]) == {11, 22}

    def test_ico_pagination_continuation_keeps_ico(self, out_dir: Path) -> None:
        pages = [
            {"id": ["1", "2"], "existujeDalsieId": True},
            {"id": ["3"], "existujeDalsieId": False},
        ]

        def transport(url: str) -> tuple[int, bytes, dict]:
            if "uctovne-jednotky" in url:
                query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
                assert query["ico"] == ["12345678"]
                return _ok(pages.pop(0))
            if "uctovna-jednotka" in url:
                eid = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["id"][0]
                return _ok({"id": eid, "stav": "AKTIVNÁ"})
            return _err(404)

        result = fetch_tasks(
            out_dir,
            [
                {
                    "kind": "entity",
                    "page": True,
                    "ico": "12345678",
                    "since": "1990-01-01",
                }
            ],
            config={"purpose": "test-ico-pagination"},
            max_requests=20,
            transport=transport,
            clock=_fixed_clock(),
            sleep=_noop_sleep,
        )
        assert result["complete"] is True
        assert set(current_objects(out_dir)["entity"]) == {1, 2, 3}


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


# ---------------------------------------------------------------------------
# 9. Cache integrity: digest verification, index validation, snapshots
# ---------------------------------------------------------------------------


def _fetch_single_entity(out_dir: Path, body: dict) -> dict:
    responses = {
        "uctovne-jednotky": _ok(_entity_page(["1"])),
        "uctovna-jednotka": _ok(body),
    }
    return fetch(
        out_dir,
        since="2024-01-01",
        max_entities=10,
        max_requests=20,
        transport=_make_transport(responses),
        clock=_fixed_clock(),
        sleep=_noop_sleep,
    )


def _entity_raw_path(out_dir: Path, obj_id: str = "1") -> Path:
    mf = json.loads((out_dir / "manifest.json").read_text())
    return out_dir / "raw" / mf["hash_index"]["entity"][obj_id]["sha256"]


class TestCacheIntegrity:
    def test_missing_manifest_file_fails(self, tmp_path: Path) -> None:
        empty = tmp_path / "no_cache"
        empty.mkdir()
        with pytest.raises(FileNotFoundError):
            current_objects(empty)

    def test_corrupt_raw_rejected_before_decode(self, out_dir: Path) -> None:
        _fetch_single_entity(out_dir, _entity_detail("1", []))
        _entity_raw_path(out_dir).write_bytes(b"{not json at all")
        # Invalid JSON would be a JSONDecodeError if decoded before hashing;
        # the digest check must fire first.
        with pytest.raises(ValueError, match="sha256 mismatch"):
            current_objects(out_dir)

    def test_missing_raw_file_fails(self, out_dir: Path) -> None:
        _fetch_single_entity(out_dir, _entity_detail("1", []))
        _entity_raw_path(out_dir).unlink()
        with pytest.raises(FileNotFoundError):
            current_objects(out_dir)

    @pytest.mark.parametrize(
        "bad_digest",
        ["../escape", "not-a-digest", "A" * 64, "0" * 63, "", None, 123],
    )
    def test_malformed_digest_rejected_before_path_lookup(
        self, out_dir: Path, bad_digest: object
    ) -> None:
        _fetch_single_entity(out_dir, _entity_detail("1", []))
        # Reachable through raw/../escape if a lookup happened despite the
        # malformed digest.
        (out_dir / "escape").write_bytes(b"attacker controlled")
        mf = json.loads((out_dir / "manifest.json").read_text())
        mf["hash_index"]["entity"]["1"]["sha256"] = bad_digest
        with pytest.raises(ValueError, match="invalid sha256 digest"):
            current_objects(out_dir, manifest=mf)

    def test_swapped_valid_digest_raises_object_id_mismatch(
        self, out_dir: Path
    ) -> None:
        responses = {
            "uctovne-jednotky": _ok(_entity_page(["1", "2"])),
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
        hi = mf["hash_index"]["entity"]
        # Both digests stay valid and resolve to existing raw files, so only
        # the object-ID check can catch the swap.
        hi["1"]["sha256"], hi["2"]["sha256"] = hi["2"]["sha256"], hi["1"]["sha256"]
        with pytest.raises(ValueError, match="object ID mismatch"):
            current_objects(out_dir, manifest=mf)

    def test_old_snapshot_after_update(self, out_dir: Path) -> None:
        _fetch_single_entity(out_dir, {"id": "1", "ico": "00000001"})
        snapshot = json.loads((out_dir / "manifest.json").read_text())
        _fetch_single_entity(out_dir, {"id": "1", "ico": "00000002"})
        # The snapshot keeps serving the old, still-cached version.
        objs = current_objects(out_dir, manifest=snapshot)
        assert objs["entity"][1]["ico"] == "00000001"
        # A fresh read sees the updated manifest and the new version.
        objs = current_objects(out_dir)
        assert objs["entity"][1]["ico"] == "00000002"

    @pytest.mark.parametrize(
        "bad_manifest",
        [
            ["not", "a", "dict"],
            {},
            {"hash_index": []},
            {"hash_index": {"entity": ["1"]}},
            {"hash_index": {"entity": {"1": "not-a-dict"}}},
            {"hash_index": {"entity": {"1": {"tombstone": False}}}},
            {"hash_index": {"entity": {"abc": {"sha256": "0" * 64}}}},
        ],
    )
    def test_malformed_index_entries_rejected(
        self, out_dir: Path, bad_manifest: object
    ) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with pytest.raises(ValueError):
            current_objects(out_dir, manifest=bad_manifest)

    def test_tombstone_with_corrupt_raw_still_excluded(self, out_dir: Path) -> None:
        _fetch_single_entity(out_dir, _tombstone("1"))
        _entity_raw_path(out_dir).write_bytes(b"junk")
        assert current_objects(out_dir)["entity"] == {}

    def test_partial_traversal_still_readable(self, out_dir: Path) -> None:
        responses = {
            "uctovne-jednotky": _ok(_entity_page(["1", "2"])),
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
        objs = current_objects(out_dir)
        assert 1 in objs["entity"]
        assert 2 not in objs["entity"]


def test_manifest_cannot_reactivate_deleted_entity(out_dir):
    snapshot = _fetch_single_entity(out_dir, _tombstone("1"))
    snapshot["hash_index"]["entity"]["1"]["tombstone"] = False
    with pytest.raises(ValueError, match="unmarked tombstone"):
        current_objects(out_dir, manifest=snapshot)
