"""Dated frame of private, standalone, nonfinancial Slovak companies (D01).

Turn a reviewed firm table into the frame the sampler draws from, without
looking at any filing. A firm joins the frame only when the review records
private ownership, a standalone entity, a nonfinancial activity, supporting
evidence and an activity period covering the metadata ``frame_date``; every
other outcome is counted as an exclusion or an unknown rather than assumed
away. The output is the existing ``ico,industry,employees`` CSV plus a
manifest that freezes provenance, exclusion counts, entries and exits and the
survivorship bias of dropping ceased firms.

    python -m firmetry.sk_frame --evidence data/sk/reviewed.csv \
        --metadata data/sk/frame_metadata.json --out artifacts/frame
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from collections import Counter
from datetime import date
from hashlib import sha256
from pathlib import Path

from .sk_sample import BANDS, _band

EXIT_OK = 0
EXIT_RUNTIME = 1
EXIT_VALIDATION = 2

INDUSTRIES = ("manufacturing", "trade", "services")
FLAGS = ("private", "standalone", "nonfinancial", "evidence")
FLAG_VALUES = ("yes", "no", "unknown")
HEADER = [
    "ico",
    "industry",
    "employees",
    "private",
    "standalone",
    "nonfinancial",
    "entry_date",
    "exit_date",
    "evidence",
]
DATE_FIELDS = ("entry_date", "exit_date")
META_TEXT_KEYS = ("source", "permitted_use", "frame_date", "employee_vintage")
UNKNOWN = "unknown"
ICO_RE = re.compile(r"[0-9]{8}")
SIZE_RE = re.compile(r"[0-9]{1,9}")
# The sampler's largest band stops at 249, so a bigger count cannot be banded.
MAX_EMPLOYEES = 249


def _iso_date(value: str, label: str) -> str:
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError:
        raise ValueError(f"Invalid {label}: {value!r}") from None


def _read_metadata(path: Path) -> dict:
    data = path.read_bytes()
    meta = json.loads(data.decode("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("Metadata must be a JSON object")  # noqa: TRY004
    for key in META_TEXT_KEYS:
        value = meta.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Metadata requires non-empty {key!r}")
    crosswalk = meta.get("industry_crosswalk")
    if not isinstance(crosswalk, dict) or not crosswalk:
        raise ValueError("Metadata requires a non-empty industry_crosswalk")
    for label, industry in crosswalk.items():
        if not isinstance(label, str) or not label or industry not in INDUSTRIES:
            raise ValueError(f"industry_crosswalk {label!r} must map to {INDUSTRIES}")
    frame_date = _iso_date(meta["frame_date"], "metadata frame_date")
    vintage = _iso_date(meta["employee_vintage"], "metadata employee_vintage")
    if vintage > frame_date:
        raise ValueError("employee_vintage is later than frame_date")
    return {
        "source": meta["source"],
        "permitted_use": meta["permitted_use"],
        "industry_crosswalk": dict(crosswalk),
        "frame_date": frame_date,
        "employee_vintage": vintage,
        "sha256": sha256(data).hexdigest(),
    }


def _read_evidence(data: bytes, crosswalk: dict) -> list[dict]:
    """Validate the reviewed table and resolve every industry label."""
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    records: list[dict] = []
    seen: set[str] = set()
    try:
        if next(reader, None) != HEADER:
            raise ValueError(f"Expected {','.join(HEADER)} at row 1")
        for row in reader:
            n = reader.line_num
            if len(row) != len(HEADER):
                raise ValueError(f"Wrong column count at row {n}")
            record = dict(zip(HEADER, row, strict=True))
            ico = record["ico"]
            if not ICO_RE.fullmatch(ico) or ico in seen:
                raise ValueError(f"Invalid or duplicate identifier at row {n}")
            seen.add(ico)
            industry = crosswalk.get(record["industry"])
            if industry is None:
                raise ValueError(f"Industry at row {n} is missing from the crosswalk")
            for field in FLAGS:
                if record[field] not in FLAG_VALUES:
                    raise ValueError(f"Invalid {field} at row {n}")
            size = record["employees"]
            if size and not SIZE_RE.fullmatch(size):
                raise ValueError(f"Invalid employees at row {n}")
            for field in DATE_FIELDS:
                value = record[field]
                if value and value != UNKNOWN:
                    record[field] = _iso_date(value, f"{field} at row {n}")
            entry, exit_date = record["entry_date"], record["exit_date"]
            if (
                entry not in ("", UNKNOWN)
                and exit_date not in ("", UNKNOWN)
                and exit_date < entry
            ):
                raise ValueError(f"Exit before entry at row {n}")
            records.append(
                {
                    **record,
                    "row": n,
                    "employees": str(int(size)) if size else "",
                    "industry": industry,
                    "over_band": bool(size) and int(size) > MAX_EMPLOYEES,
                }
            )
    except csv.Error as exc:
        raise ValueError(f"Invalid CSV at row {reader.line_num}") from exc
    if not records:
        raise ValueError("No reviewed firms")
    return records


def _exclusion(record: dict, frame_date: str) -> str | None:
    """Return why a reviewed firm stays out of the frame, in a fixed order."""
    for flag in ("private", "standalone", "nonfinancial"):
        if record[flag] == "no":
            return f"not_{flag}"
        if record[flag] == UNKNOWN:
            return f"unknown_{flag}"
    if record["evidence"] == "no":
        return "evidence_missing"
    if record["evidence"] == UNKNOWN:
        return "unknown_evidence"
    if record["over_band"]:
        return "size_above_band"
    if record["entry_date"] in ("", UNKNOWN):
        return "entry_unknown"
    if record["entry_date"] > frame_date:
        return "entry_after_frame_date"
    if record["exit_date"] == UNKNOWN:
        return "exit_unknown"
    if record["exit_date"] and record["exit_date"] <= frame_date:
        return "ceased"
    return None


def _unknowns(records: list[dict]) -> Counter:
    unknowns: Counter = Counter()
    for record in records:
        for flag in FLAGS:
            if record[flag] == UNKNOWN:
                unknowns[flag] += 1
        if not record["employees"]:
            unknowns["employees"] += 1
        if record["entry_date"] in ("", UNKNOWN):
            unknowns["entry_date"] += 1
        if record["exit_date"] == UNKNOWN:
            unknowns["exit_date"] += 1
    return unknowns


def _known_dates(records: list[dict], field: str) -> list[str]:
    return sorted(r[field] for r in records if r[field] not in ("", UNKNOWN))


def _activity(records: list[dict], frame_date: str) -> dict:
    entries = _known_dates(records, "entry_date")
    exits = _known_dates(records, "exit_date")
    return {
        "entries": {
            "by_frame_date": sum(1 for d in entries if d <= frame_date),
            "after_frame_date": sum(1 for d in entries if d > frame_date),
            "unknown": sum(1 for r in records if r["entry_date"] in ("", UNKNOWN)),
            "earliest": entries[0] if entries else None,
            "latest": entries[-1] if entries else None,
        },
        "exits": {
            "by_frame_date": sum(1 for d in exits if d <= frame_date),
            "after_frame_date": sum(1 for d in exits if d > frame_date),
            "unknown": sum(1 for r in records if r["exit_date"] == UNKNOWN),
            "none_recorded": sum(1 for r in records if not r["exit_date"]),
            "earliest": exits[0] if exits else None,
            "latest": exits[-1] if exits else None,
        },
    }


def _frame_csv(records: list[dict]) -> bytes:
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["ico", "industry", "employees"])
    writer.writerows(
        (r["ico"], r["industry"], r["employees"])
        for r in sorted(records, key=lambda r: r["ico"])
    )
    return stream.getvalue().encode()


def build(evidence: Path, metadata: Path, out: Path) -> int:
    """Write ``frame.csv`` and ``frame.json`` from the reviewed table."""
    meta = _read_metadata(metadata)
    frame_date = meta["frame_date"]
    data = evidence.read_bytes()
    records = _read_evidence(data, meta["industry_crosswalk"])
    excluded: Counter = Counter()
    kept: list[dict] = []
    for record in records:
        reason = _exclusion(record, frame_date)
        if reason is None:
            kept.append(record)
        else:
            excluded[reason] += 1
    strata = Counter((r["industry"], _band(r["employees"], r["row"])) for r in kept)
    payload = _frame_csv(kept)
    frame_hash = sha256(payload).hexdigest()
    activity = _activity(records, frame_date)
    ceased = activity["exits"]["by_frame_date"]
    report = {
        "schema_version": "1",
        "algorithm": "sk-frame-v1",
        "source": meta["source"],
        "permitted_use": meta["permitted_use"],
        "industry_crosswalk": meta["industry_crosswalk"],
        "frame_date": frame_date,
        "employee_vintage": meta["employee_vintage"],
        "provenance": {
            "evidence_sha256": sha256(data).hexdigest(),
            "metadata_sha256": meta["sha256"],
            "frame_sha256": frame_hash,
        },
        "reviewed": len(records),
        "included": len(kept),
        "excluded": len(records) - len(kept),
        "exclusions": dict(sorted(excluded.items())),
        "unknowns": dict(sorted(_unknowns(records).items())),
        "activity": activity,
        "strata": [
            {"industry": industry, "size_band": band, "firms": strata[(industry, band)]}
            for industry in INDUSTRIES
            for band in BANDS
        ],
        "limitations": [
            (
                f"Survivorship: {ceased} of {len(records)} reviewed firms ceased on or"
                f" before {frame_date} and are absent, so the frame and any draw from"
                " it describe firms still trading at the frame date. It cannot measure"
                " closures, and firms that exited early are missing from every stratum."
            ),
            (
                f"Employee counts are dated {meta['employee_vintage']}. At"
                f" the {frame_date} frame date, size bands may be stale."
            ),
            (
                "Firms with unknown ownership, scope, evidence or entry date are"
                " excluded instead of assumed eligible, so the frame undercounts firms"
                " whose review was incomplete."
            ),
        ],
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "frame.csv").write_bytes(payload)
    (out / "frame.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"reviewed={len(records)} included={len(kept)} frame_sha256={frame_hash}")
    return EXIT_OK


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m firmetry.sk_frame",
        description="Build a dated frame of reviewed Slovak companies (D01).",
    )
    parser.add_argument(
        "--evidence", type=Path, required=True, help="Reviewed firm CSV."
    )
    parser.add_argument(
        "--metadata", type=Path, required=True, help="Frame metadata JSON."
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="Directory for the frame outputs."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        return build(args.evidence, args.metadata, args.out)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_VALIDATION
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME


if __name__ == "__main__":
    sys.exit(main())
