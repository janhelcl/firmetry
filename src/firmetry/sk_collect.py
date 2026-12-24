"""Targeted collection of a frozen draw from the RÚZ registry (D01).

Resolve each sampled IČO through a local, versioned ``ico,entity_id`` index,
collect the linked filings, reports and templates for the requested fiscal
years and derive one outcome per firm. The output cache follows the same
manifest and raw-object contract as :func:`firmetry.registry.fetch`, so
``current_objects``, ``sk audit``, ``sk coverage`` and ``normalize`` consume
it unchanged. Capped runs stay provisional and resumable; a resumed run
reproduces the logical output of an uninterrupted one because every firm
result is derived from the cached snapshot, not from call order.
"""

from __future__ import annotations

import csv
import io
import json
import re
import time
from collections import Counter
from collections.abc import Callable
from datetime import date
from hashlib import sha256
from pathlib import Path

from .registry import (
    MANIFEST_NAME,
    _extract_children,
    _load_manifest,
    _save_manifest,
    current_objects,
    fetch_tasks,
)
from .sk_sample import read_frozen_sample

ICO_RE = re.compile(r"[0-9]{8}")
ENTITY_ID_RE = re.compile(r"[1-9][0-9]*")
DIGEST_RE = re.compile(r"[0-9a-f]{64}")
PERIOD_RE = re.compile(r"[0-9]{4}-(0[1-9]|1[0-2])")
SIDECAR_KEYS = ("source", "vintage", "frame_date", "sha256")


def read_index(index: Path) -> tuple[dict[str, list[str]], dict]:
    """Load and verify the local IČO-to-entity index and its metadata sidecar.

    The sidecar sits next to the CSV as ``<index>.json`` and must carry the
    index ``source``, its ``vintage`` date, the frame ``frame_date`` the index
    covers and the ``sha256`` of the CSV bytes. The vintage must be at least
    the frame date so the snapshot covers every firm known to the frame.
    Returns the IČO-to-entity-ID mapping and the verified sidecar fields.
    """
    data = index.read_bytes()
    sidecar_path = index.with_name(index.name + ".json")
    if not sidecar_path.exists():
        raise ValueError(f"Index metadata sidecar missing: {sidecar_path.name}")
    meta = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        # ValueError, not TypeError: the CLI maps validation errors to exit code 2.
        raise ValueError("Index sidecar must be a JSON object")  # noqa: TRY004
    for key in SIDECAR_KEYS:
        value = meta.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Index sidecar requires non-empty {key!r}")
    for key in ("vintage", "frame_date"):
        try:
            meta[key] = date.fromisoformat(meta[key]).isoformat()
        except ValueError:
            raise ValueError(f"Index sidecar {key} must be an ISO date") from None
    if not DIGEST_RE.fullmatch(meta["sha256"]):
        raise ValueError("Index sidecar sha256 must be 64 lowercase hex characters")
    if sha256(data).hexdigest() != meta["sha256"]:
        raise ValueError("Index digest differs from the sidecar")
    if meta["vintage"] < meta["frame_date"]:
        raise ValueError("Index vintage does not cover the frame date")
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, None) != ["ico", "entity_id"]:
        raise ValueError("Expected ico,entity_id at row 1")
    mapping: dict[str, list[str]] = {}
    owners: dict[str, str] = {}
    for row in reader:
        n = reader.line_num
        if len(row) != 2:
            raise ValueError(f"Wrong column count at row {n}")
        ico, entity_id = row
        if not ICO_RE.fullmatch(ico):
            raise ValueError(f"Invalid ico at row {n}")
        if not ENTITY_ID_RE.fullmatch(entity_id):
            raise ValueError(f"Invalid entity_id at row {n}")
        if entity_id in owners:
            if owners[entity_id] != ico:
                raise ValueError(f"Conflicting entity ID at row {n}")
            raise ValueError(f"Duplicate index row at row {n}")
        owners[entity_id] = ico
        mapping.setdefault(ico, []).append(entity_id)
    if not mapping:
        raise ValueError("Index has no entries")
    return mapping, {key: meta[key] for key in SIDECAR_KEYS}


def _filing_year(filing: dict) -> int | None:
    value = str(filing.get("obdobieDo", ""))
    return int(value[:4]) if PERIOD_RE.fullmatch(value) else None


def _children_factory(from_year: int, to_year: int) -> Callable:
    """Build the child-expansion hook for one targeted collection run."""

    def children(kind: str, obj: dict, task: dict) -> list[dict]:
        entity_id = task.get("entity_id")
        if kind == "entity" and str(obj.get("ico")) != task["ico"]:
            return []  # identity mismatch: never descend into another firm
        if kind == "filing" and str(obj.get("idUJ")) != str(entity_id):
            return []  # broken link: never expand a filing of another entity
        if kind == "report" and str(obj.get("idUctovnejZavierky")) != task["parent"]:
            return []
        kids = []
        for child in _extract_children(kind, obj):
            if kind == "filing" and child["kind"] == "report":
                year = _filing_year(obj)
                if year is not None and not from_year <= year <= to_year:
                    continue  # a change-feed date cannot select a fiscal year
            kids.append(
                {
                    **child,
                    "parent": task["id"],
                    "ico": task.get("ico"),
                    "entity_id": entity_id,
                }
            )
        return kids

    return children


def _firm_row(
    ico: str,
    stratum: tuple[str, str],
    ids: list[str],
    state: dict,
    objects: dict,
    pending: set,
    from_year: int,
    to_year: int,
) -> dict:
    """Derive one firm's outcome from the cached snapshot and pending queue."""
    industry, size_band = stratum
    row: dict = {
        "ico": ico,
        "industry": industry,
        "size_band": size_band,
        "entity_ids": sorted(ids),
        "status": "provisional",
        "errors": [],
        "filings": [],
        "years": {},
    }
    if not ids:
        row["status"] = "no_index_entry"
        return row
    if len(ids) > 1:
        row["status"] = "ambiguous_index"
        return row
    eid = int(ids[0])
    entry = state["hash_index"].get("entity", {}).get(str(eid))
    if entry is None:
        if ico in pending:
            return row
        tkey = f"entity:{eid}"
        if tkey in set(state["visited"]):
            statuses = {
                log["status"] for log in state["log"] if log.get("task_key") == tkey
            }
            row["status"] = "not_found" if 404 in statuses else "fetch_error"
        else:
            row["status"] = "provisional"
        return row
    if entry.get("tombstone"):
        row["status"] = "tombstone"
        return row
    if str(objects["entity"][eid].get("ico")) != ico:
        row["status"] = "identity_mismatch"
        return row
    if ico in pending:
        return row  # descendants still queued: the run stayed provisional
    entity = objects["entity"][eid]
    for raw_fid in entity.get("idUctovnychZavierok") or []:
        fid = str(raw_fid)
        filing = objects["filing"].get(int(fid)) if fid.isdigit() else None
        if filing is None:
            row["errors"].append(f"filing_not_cached:{fid}")
            continue
        if str(filing.get("idUJ")) != str(eid):
            row["errors"].append(f"filing_link_mismatch:{fid}")
            continue
        year = _filing_year(filing)
        in_range = year is not None and from_year <= year <= to_year
        report_ids = filing.get("idUctovnychVykazov") or []
        fentry: dict = {
            "filing_id": filing["id"],
            "period_end": filing.get("obdobieDo"),
            "year": year,
            "in_range": in_range,
            "reports_expected": len(report_ids),
            "reports_cached": None,
        }
        if year is None:
            row["errors"].append(f"period_unknown:{fid}")
        if year is None or in_range:
            cached = 0
            for raw_rid in report_ids:
                rid = str(raw_rid)
                report = objects["report"].get(int(rid)) if rid.isdigit() else None
                if report is None:
                    row["errors"].append(f"report_not_cached:{rid}")
                elif str(report.get("idUctovnejZavierky")) != fid:
                    row["errors"].append(f"report_link_mismatch:{rid}")
                else:
                    cached += 1
                    tid = report.get("idSablony")
                    if tid is not None and (
                        not str(tid).isdigit() or int(tid) not in objects["template"]
                    ):
                        row["errors"].append(f"template_not_cached:{tid}")
            fentry["reports_cached"] = cached
        row["filings"].append(fentry)
        if in_range:
            row["years"][str(year)] = row["years"].get(str(year), 0) + 1
    row["filings"].sort(key=lambda f: (str(f["period_end"]), str(f["filing_id"])))
    row["status"] = "collected" if row["years"] else "no_filings"
    if row["errors"]:
        row["status"] = "incomplete"
    return row


def _derive(
    firms: dict[str, tuple[str, str]],
    index_map: dict[str, list[str]],
    from_year: int,
    to_year: int,
    config: dict,
    index_meta: dict,
    sample_hash: str,
    out: Path,
    state: dict,
) -> dict:
    objects = current_objects(out, manifest=state)
    pending = {task.get("ico") for task in state["queue"]}
    results = [
        _firm_row(
            ico,
            firms[ico],
            index_map.get(ico, []),
            state,
            objects,
            pending,
            from_year,
            to_year,
        )
        for ico in sorted(firms)
    ]
    return {
        "attempts": len(state["log"]),
        "failed_attempts": sum(item["status"] != 200 for item in state["log"]),
        "schema_version": "1",
        "complete": state["complete"],
        "config": config,
        "index": index_meta,
        "sample_sha256": sample_hash,
        "years": list(range(from_year, to_year + 1)),
        "firms": len(firms),
        "outcomes": dict(sorted(Counter(row["status"] for row in results).items())),
        "results": results,
    }


def _extend_cache(
    out: Path,
    manifest: dict,
    config: dict,
    tasks: list[dict],
    firms: dict[str, tuple[str, str]],
    index_map: dict[str, list[str]],
    from_year: int,
    to_year: int,
    previous_sample: Path | None,
    previous_index: Path | None,
) -> None:
    """Adopt a superset draw into an existing collection cache.

    The previous sample and index must verify against the stored config and
    every previous IČO and index row must carry over unchanged, so the cache
    never silently drops or reinterprets an earlier firm. Only the new IČOs
    are seeded; visited tasks skip for free during the drain.
    """
    old = manifest["config"]
    if previous_sample is None or previous_index is None:
        raise ValueError(
            "Extending a cache requires --previous-sample and --previous-index"
        )
    prev_firms, prev_hash = read_frozen_sample(previous_sample)
    prev_draw = (previous_sample / MANIFEST_NAME).read_bytes()
    if prev_hash != old["sample_sha256"] or (
        sha256(prev_draw).hexdigest() != old["sample_manifest_sha256"]
    ):
        raise ValueError("Previous sample does not match the cached config")
    if not set(prev_firms) <= set(firms):
        raise ValueError("The new draw must contain every previous firm")
    if (old["from_year"], old["to_year"]) != (from_year, to_year):
        raise ValueError("Extension cannot change the year range")
    prev_index_map, prev_meta = read_index(previous_index)
    if prev_meta["sha256"] != old["index_sha256"]:
        raise ValueError("Previous index does not match the cached config")
    for ico, ids in prev_index_map.items():
        if index_map.get(ico) != ids:
            raise ValueError(f"Index row changed for {ico}")
    new_icos = set(firms) - set(prev_firms)
    added = [task for task in tasks if task["ico"] in new_icos]
    manifest["config"] = config
    manifest.setdefault("extensions", []).append(
        {
            "sample_sha256": prev_hash,
            "sample_manifest_sha256": sha256(prev_draw).hexdigest(),
            "index_sha256": prev_meta["sha256"],
            "firms": len(prev_firms),
            "added_tasks": len(added),
        }
    )
    manifest["queue"] = list(manifest["queue"]) + added
    _save_manifest(out, manifest)


def collect(
    sample: Path,
    index: Path,
    from_year: int,
    to_year: int,
    max_requests: int,
    out: Path,
    *,
    transport: Callable | None = None,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    rps: float = 1.0,
    previous_sample: Path | None = None,
    previous_index: Path | None = None,
) -> int:
    """Collect the frozen draw's filings for the requested fiscal years."""
    if not 1000 <= from_year <= to_year <= 9999:
        raise ValueError("Invalid year range")
    firms, sample_hash = read_frozen_sample(sample)
    try:
        index_map, index_meta = read_index(index)
    except csv.Error as exc:
        raise ValueError("Invalid index CSV") from exc
    draw = (sample / MANIFEST_NAME).read_bytes()
    if (
        json.loads(draw).get("frame_date", index_meta["frame_date"])
        != index_meta["frame_date"]
    ):
        raise ValueError("Index and draw frame dates differ")
    config = {
        "sample_manifest_sha256": sha256(draw).hexdigest(),
        "index": index_meta,
        "sample_sha256": sample_hash,
        "index_sha256": index_meta["sha256"],
        "from_year": from_year,
        "to_year": to_year,
        "firms": len(firms),
    }
    matched = {
        ico: ids[0] for ico, ids in index_map.items() if ico in firms and len(ids) == 1
    }
    tasks = [
        {"kind": "entity", "id": eid, "ico": ico, "entity_id": eid}
        for ico, eid in sorted(matched.items())
    ]
    manifest = _load_manifest(out)
    cached = manifest.get("config")
    if cached is not None and cached["sample_sha256"] != config["sample_sha256"]:
        # A different frozen draw targets this cache; only verified superset
        # extensions are accepted. Same-draw input drift falls through to the
        # strict config match in fetch_tasks.
        if previous_sample is None and previous_index is None:
            raise ValueError(
                "The cache was frozen on another draw; extend it with "
                "--previous-sample and --previous-index"
            )
        _extend_cache(
            out,
            manifest,
            config,
            tasks,
            firms,
            index_map,
            from_year,
            to_year,
            previous_sample,
            previous_index,
        )
    state = fetch_tasks(
        out,
        tasks,
        config,
        max_requests,
        transport=transport,
        clock=clock,
        sleep=sleep,
        rps=rps,
        children_of=_children_factory(from_year, to_year),
    )
    report = _derive(
        firms,
        index_map,
        from_year,
        to_year,
        config,
        index_meta,
        sample_hash,
        out,
        state,
    )
    (out / "collection.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"firms={report['firms']} complete={report['complete']} "
        f"outcomes={report['outcomes']} out={out}"
    )
    return 0
