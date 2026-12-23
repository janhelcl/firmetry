"""Resolve the drawn IČOs into RÚZ accounting-unit entity IDs (D01).

The frame is built from the RPO export, which carries no RÚZ entity IDs, so
a frozen draw must be resolved before filings can be collected. One
IČO-scoped search per sampled firm keeps the queue targeted; the resolver
never descends into filings, reports or templates — ``sk collect`` does
that from the resulting index. The index CSV and its sidecar follow the
contract :func:`firmetry.sk_collect.read_index` verifies, and the resolver
checks its own output against that reader before returning.
"""

from __future__ import annotations

import csv
import io
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from .registry import fetch_tasks
from .sk_collect import ENTITY_ID_RE, read_index
from .sk_sample import read_frozen_sample

SOURCE = "RÚZ registeruz.sk uctovne-jednotky IČO search (CC0)"


def _no_children(kind: str, obj: dict, task: dict) -> list[dict]:
    return []  # resolution stops at entity objects; collect fetches filings


def _page_ids(cache: Path, entry: dict) -> list[str]:
    obj = json.loads((cache / "raw" / entry["sha256"]).read_bytes())
    return [str(eid) for eid in obj.get("id", obj.get("id[]", []))]


def _index_from_log(cache: Path, state: dict) -> dict[str, list[str]]:
    """Rebuild the IČO-to-entity-ID mapping from the cached page responses."""
    mapping: dict[str, list[str]] = {}
    for entry in state["log"]:
        ico = entry.get("ico")
        if not ico or entry["status"] != 200:
            continue
        if not entry["task_key"].startswith("page:entity:"):
            continue
        for eid in _page_ids(cache, entry):
            ids = mapping.setdefault(ico, [])
            if eid not in ids:
                ids.append(eid)
    return mapping


def _check_owners(mapping: dict[str, list[str]]) -> None:
    owners: dict[str, str] = {}
    for ico, ids in mapping.items():
        for eid in ids:
            if not ENTITY_ID_RE.fullmatch(eid):
                raise ValueError(f"Invalid entity ID {eid!r} for ico {ico}")
            prior = owners.get(eid)
            if prior is not None and prior != ico:
                raise ValueError(
                    f"Entity ID {eid} returned for both ico {prior} and {ico}"
                )
            owners[eid] = ico


def _render(index_map: dict[str, list[str]]) -> bytes:
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["ico", "entity_id"])
    for ico in sorted(index_map):
        for eid in sorted(index_map[ico], key=int):
            writer.writerow([ico, eid])
    return stream.getvalue().encode()


def resolve(
    sample: Path,
    cache: Path,
    index: Path,
    max_requests: int,
    *,
    since: str = "2000-01-01",
    transport: Callable | None = None,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    rps: float = 1.0,
) -> int:
    """Resolve a frozen draw into a collectable ``ico,entity_id`` index."""
    manifest_bytes = (sample / "manifest.json").read_bytes()
    firms, sample_hash = read_frozen_sample(sample)
    frame_date = json.loads(manifest_bytes).get("frame_date")
    if not frame_date:
        raise ValueError(
            "Sample manifest has no frame_date; freeze the draw from a dated frame"
        )
    config = {
        "sample_manifest_sha256": sha256(manifest_bytes).hexdigest(),
        "sample_sha256": sample_hash,
        "since": since,
        "firms": len(firms),
    }
    tasks = [
        {"kind": "entity", "page": True, "since": since, "ico": ico}
        for ico in sorted(firms)
    ]
    state = fetch_tasks(
        cache,
        tasks,
        config,
        max_requests,
        transport=transport,
        clock=clock,
        sleep=sleep,
        rps=rps,
        children_of=_no_children,
    )
    index_map = _index_from_log(cache, state)
    _check_owners(index_map)
    vintage = datetime.fromtimestamp(clock(), UTC).date().isoformat()
    if vintage < frame_date:
        raise ValueError("Resolution predates the frame date")
    payload = _render(index_map)
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_bytes(payload)
    sidecar = {
        "source": SOURCE,
        "vintage": vintage,
        "frame_date": frame_date,
        "sha256": sha256(payload).hexdigest(),
        "complete": state["complete"],
        "firms": len(firms),
        "resolved": len(index_map),
        "ambiguous": sum(1 for ids in index_map.values() if len(ids) > 1),
        "not_found": len(firms) - len(index_map),
    }
    index.with_name(index.name + ".json").write_text(
        json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    read_index(index)  # the resolver never hands collect a broken index
    print(
        f"firms={len(firms)} resolved={len(index_map)} "
        f"ambiguous={sidecar['ambiguous']} not_found={sidecar['not_found']} "
        f"complete={state['complete']} out={index}"
    )
    return 0
