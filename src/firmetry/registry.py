"""Slovak RÚZ registry adapter with persistent queue, atomic manifest and raw cache."""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Callable
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path

API_BASE = "https://www.registeruz.sk/cruz-public/api/"
KINDS = ("entity", "filing", "report", "template")
MANIFEST_NAME = "manifest.json"
MAX_RETRIES = 3
BACKOFF_BASE = 1.0
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _load_manifest(out: Path) -> dict:
    mf_path = out / MANIFEST_NAME
    if mf_path.exists():
        return json.loads(mf_path.read_text(encoding="utf-8"))
    return {
        "queue": [],
        "visited": [],
        "hash_index": {},
        "log": [],
        "run_start": None,
        "watermarks": {},
        "complete": False,
        "requests_used": 0,
    }


def _save_manifest(out: Path, manifest: dict) -> None:
    _atomic_write(
        out / MANIFEST_NAME,
        json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"),
    )


def _task_key(task: dict) -> str:
    if "id" in task:
        return f"{task['kind']}:{task['id']}"
    if task.get("page"):
        key = f"page:{task['kind']}:{task.get('since', '')}:{task.get('cursor', '')}"
        # IČO-scoped searches keep distinct task keys for distinct identifiers.
        return key + f"|{task['ico']}" if task.get("ico") else key
    return f"{task['kind']}:feed:{task.get('since', '')}"


def _build_url(kind: str, task: dict) -> tuple[str, dict]:
    if task.get("page"):
        params: dict = {"max-zaznamov": str(task.get("page_size", 100))}
        if task.get("ico"):
            params["ico"] = task["ico"]
        if task.get("since"):
            params["zmenene-od"] = task["since"]
        if task.get("cursor"):
            params["pokracovat-za-id"] = task["cursor"]
        endpoint = {
            "entity": "uctovne-jednotky",
            "filing": "uctovne-zavierky",
            "report": "uctovne-vykazy",
        }.get(kind, kind)
        return API_BASE + endpoint, params
    if kind == "entity":
        return API_BASE + "uctovna-jednotka", {"id": task["id"]}
    if kind == "filing":
        return API_BASE + "uctovna-zavierka", {"id": task["id"]}
    if kind == "report":
        return API_BASE + "uctovny-vykaz", {"id": task["id"]}
    if kind == "template":
        return API_BASE + "sablona", {"id": task["id"]}
    raise ValueError(f"Unknown kind: {kind}")


def http_transport(url: str) -> tuple[int, bytes, dict[str, str]]:
    """Real HTTP GET via urllib. Returns (status, body, headers)."""
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, resp.read(), dict(resp.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), dict(exc.headers)


def _extract_children(kind: str, obj: dict) -> list[dict]:
    children: list[dict] = []
    if kind == "entity":
        for fid in obj.get("idUctovnychZavierok", []):
            children.append({"kind": "filing", "id": str(fid)})
    elif kind == "filing":
        for rid in obj.get("idUctovnychVykazov", []):
            children.append({"kind": "report", "id": str(rid)})
        tid = obj.get("idSablony")
        if tid:
            children.append({"kind": "template", "id": str(tid)})
    elif kind == "report":
        tid = obj.get("idSablony")
        if tid:
            children.append({"kind": "template", "id": str(tid)})
    return children


def _is_tombstone(obj: dict) -> bool:
    return obj.get("stav") == "ZMAZANÉ"


def _drain(
    out: Path,
    manifest: dict,
    queue: deque,
    visited_set: set[str],
    max_requests: int,
    transport: Callable,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    rps: float,
    *,
    max_entities: int | None = None,
    children_of: Callable[[str, dict, dict], list[dict]] | None = None,
    skip_failed: bool = False,
) -> None:
    """Run the persistent queue until empty, capped or a hard error."""
    entity_count = 0
    next_delay = None
    while queue:
        task = queue[0]
        tkey = _task_key(task)
        if tkey in visited_set:
            queue.popleft()
            continue
        if manifest["requests_used"] >= max_requests or (
            max_entities is not None
            and task["kind"] == "entity"
            and entity_count >= max_entities
        ):
            break
        kind = task["kind"]
        url, params = _build_url(kind, task)
        retries = task.get("retries", 0)
        if retries:
            sleep(
                next_delay
                if next_delay is not None
                else max(0, task["retry_at"] - clock())
            )
            next_delay = None
        ts = clock()

        try:
            status, body, headers = transport(
                url + "?" + urllib.parse.urlencode(params)
            )
        except OSError:
            status, body, headers = 0, b"", {}
        manifest["requests_used"] += 1
        digest = _sha256(body)
        raw = out / "raw" / digest
        raw.parent.mkdir(exist_ok=True)
        _atomic_write(raw, body)
        api_version = headers.get("X-API-Version") or headers.get("x-api-version")
        log_entry = {
            "url": url,
            "params": params,
            "status": status,
            "timestamp": ts,
            "task_key": tkey,
            "api_version": api_version,
        }
        log_entry["sha256"] = digest
        if task.get("ico"):
            log_entry["ico"] = task["ico"]
        manifest["log"].append(log_entry)
        if status != 200:
            transient = status in (0, 429) or status >= 500
            if transient and retries < MAX_RETRIES:
                after = headers.get("Retry-After", headers.get("retry-after", "0"))
                try:
                    delay = float(after)
                except ValueError:
                    try:
                        delay = parsedate_to_datetime(after).timestamp() - clock()
                    except (ValueError, TypeError, OverflowError):
                        delay = 0
                next_delay = max(delay, 2**retries + random.random())
                task.update(retries=retries + 1, retry_at=clock() + next_delay)
            elif skip_failed:
                queue.popleft()
                visited_set.add(tkey)
                manifest["visited"] = list(visited_set)
            else:
                task.pop("retries", None)
                task.pop("retry_at", None)
                _save_manifest(out, manifest)
                break
            manifest["queue"] = list(queue)
            _save_manifest(out, manifest)
            sleep(1 / rps)
            continue
        _save_manifest(out, manifest)
        sleep(1 / rps)
        obj = json.loads(body)
        task.pop("retries", None)
        task.pop("retry_at", None)
        queue.popleft()
        visited_set.add(tkey)
        if task.get("page"):
            ids = obj.get("id", obj.get("id[]", []))
            if obj.get("existujeDalsieId"):
                if not ids or int(ids[-1]) <= int(task.get("cursor", 0)):
                    raise ValueError("empty or repeated cursor")
                queue.append({**task, "cursor": str(ids[-1])})
            queue.extendleft({"kind": kind, "id": str(i)} for i in reversed(ids))
        else:
            obj_id = task["id"]
            if str(obj.get("id")) != obj_id:
                raise ValueError("response ID mismatch")
            hi = manifest["hash_index"].setdefault(kind, {})
            hi[obj_id] = {"sha256": digest, "ts": ts, "tombstone": _is_tombstone(obj)}
            entity_count += int(kind == "entity")
            if not _is_tombstone(obj):
                kids = (
                    children_of(kind, obj, task)
                    if children_of is not None
                    else _extract_children(kind, obj)
                )
                queue.extendleft(reversed(kids))
        manifest["visited"] = list(visited_set)
        manifest["queue"] = list(queue)
        _save_manifest(out, manifest)


def fetch(
    out: Path,
    since: str,
    max_entities: int,
    max_requests: int,
    *,
    transport: Callable | None = None,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    rps: float = 1.0,
    feed: str = "entity",
) -> dict:
    """Fetch objects from RÚZ API with persistent queue and atomic manifest."""
    transport = transport or http_transport
    date.fromisoformat(since)
    if feed not in KINDS[:3] or min(max_entities, max_requests, rps) <= 0:
        raise ValueError("invalid feed or budget")
    out.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest(out)
    if manifest.get("config") is not None:
        raise ValueError("cannot mix targeted collection and feed traversal")
    if not manifest["queue"]:
        manifest.update(
            run_start=clock(),
            since=since,
            feed=feed,
            visited=[],
            queue=[{"kind": feed, "page": True, "since": since}],
        )
    elif (manifest["since"], manifest["feed"]) != (since, feed):
        raise ValueError("resume the pending traversal before changing feed or date")
    manifest.update(complete=False, requests_used=0)
    visited_set = set(manifest["visited"])
    queue = deque(manifest["queue"])
    _save_manifest(out, manifest)
    _drain(
        out,
        manifest,
        queue,
        visited_set,
        max_requests,
        transport,
        clock,
        sleep,
        rps,
        max_entities=max_entities,
    )
    manifest["queue"] = list(queue)
    if not queue:
        manifest["watermarks"][feed] = (
            datetime.fromtimestamp(manifest["run_start"], UTC).date().isoformat()
        )
        manifest["complete"] = True
    _save_manifest(out, manifest)
    return manifest


def fetch_tasks(
    out: Path,
    tasks: list[dict],
    config: dict,
    max_requests: int,
    *,
    transport: Callable | None = None,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    rps: float = 1.0,
    children_of: Callable[[str, dict, dict], list[dict]] | None = None,
) -> dict:
    """Fetch targeted objects with the same persistent queue and cache contract.

    ``tasks`` seed the queue on the first run with ``{"kind", "id"}`` entries.
    ``config`` is stored in the manifest and must match byte-for-byte on every
    resume; a changed config raises instead of resuming. Terminal failures
    (non-retryable statuses) pop the task and are recorded in the log, so one
    missing object never stalls the remaining queue.
    """
    transport = transport or http_transport
    if min(max_requests, rps) <= 0:
        raise ValueError("invalid budget")
    out.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest(out)
    if manifest.get("feed") is not None:
        raise ValueError("cannot mix targeted collection and feed traversal")
    if manifest.get("config") is None:
        manifest.update(run_start=clock(), config=config, visited=[], queue=list(tasks))
    elif manifest["config"] != config:
        raise ValueError(
            "resume the pending collection before changing inputs or years"
        )
    manifest.update(complete=False, requests_used=0)
    visited_set = set(manifest["visited"])
    queue = deque(manifest["queue"])
    _save_manifest(out, manifest)
    _drain(
        out,
        manifest,
        queue,
        visited_set,
        max_requests,
        transport,
        clock,
        sleep,
        rps,
        children_of=children_of,
        skip_failed=True,
    )
    manifest["queue"] = list(queue)
    manifest["complete"] = not queue
    _save_manifest(out, manifest)
    return manifest


class InvalidCache(ValueError):
    """The registry cache and its manifest cannot form a consistent snapshot."""


def current_objects(
    out: Path, *, manifest: dict | None = None
) -> dict[str, dict[int, dict]]:
    """Return current non-tombstone objects by kind and id using hash index.

    Each cached raw object is verified against its manifest SHA-256 before
    decoding; malformed index entries, invalid digests and object-ID
    mismatches raise ``ValueError``. Pass ``manifest`` to supply a single
    snapshot of the index and log; by default the on-disk manifest is read
    and a missing manifest file fails. Tombstoned objects stay excluded and
    partial traversals remain readable.
    """
    if manifest is None:
        manifest = json.loads((out / MANIFEST_NAME).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise InvalidCache("manifest must be a dict")
    hash_index = manifest.get("hash_index")
    if not isinstance(hash_index, dict):
        raise InvalidCache("manifest hash_index must be an object")
    result: dict[str, dict[int, dict]] = {k: {} for k in KINDS}
    for kind in KINDS:
        hi = hash_index.get(kind, {})
        if not isinstance(hi, dict):
            raise InvalidCache(f"hash_index[{kind!r}] must be an object")
        for obj_id, info in hi.items():
            if not isinstance(info, dict):
                raise InvalidCache(f"invalid hash_index entry for {kind} {obj_id!r}")
            digest = info.get("sha256")
            if not isinstance(digest, str) or _SHA256_RE.fullmatch(digest) is None:
                raise InvalidCache(
                    f"invalid sha256 digest for {kind} {obj_id!r}: {digest!r}"
                )
            try:
                oid = int(obj_id)
            except (TypeError, ValueError):
                raise InvalidCache(
                    f"invalid object id {obj_id!r} in hash_index[{kind!r}]"
                ) from None
            if str(oid) != obj_id or oid <= 0:
                raise InvalidCache(
                    f"invalid object id {obj_id!r} in hash_index[{kind!r}]"
                )
            if not isinstance(info.get("tombstone", False), bool):
                raise InvalidCache(f"invalid tombstone flag for {kind} {obj_id!r}")
            if info.get("tombstone"):
                continue
            try:
                data = (out / "raw" / digest).read_bytes()
            except FileNotFoundError:
                raise FileNotFoundError(
                    f"missing cached object for {kind} {obj_id!r}: {digest}"
                ) from None
            if _sha256(data) != digest:
                raise InvalidCache(
                    f"corrupt cache for {kind} {obj_id!r}: sha256 mismatch"
                )
            obj = json.loads(data)
            if not isinstance(obj, dict) or str(obj.get("id")) != str(obj_id):
                raise InvalidCache(f"object ID mismatch for {kind} {obj_id!r}")
            if _is_tombstone(obj):
                raise InvalidCache(f"unmarked tombstone for {kind} {obj_id!r}")
            result[kind][oid] = obj
    return result
