"""Reproducible stratified selection from reviewed eligible Slovak firms."""

import csv
import io
import json
import re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

BANDS = ("micro", "small", "medium", "unknown")


def _band(value: str, row: int) -> str:
    if not value:
        return "unknown"
    if not re.fullmatch("[0-9]{1,3}", value) or int(value) > 249:
        raise ValueError(f"Invalid employee count at row {row}")
    return BANDS[(int(value) >= 10) + (int(value) >= 50)]


def _parse(data: bytes, field: str) -> dict[str, tuple[str, str]]:
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    records = {}
    try:
        if next(reader, None) != ["ico", "industry", field]:
            raise ValueError(f"Expected ico,industry,{field} at row 1")
        for row in reader:
            n = reader.line_num
            if len(row) != 3:
                raise ValueError(f"Wrong column count at row {n}")
            ico, industry, value = row
            if not re.fullmatch("[0-9]{8}", ico) or ico in records:
                raise ValueError(f"Invalid or duplicate identifier at row {n}")
            band = _band(value, n) if field == "employees" else value
            if (
                industry not in ("manufacturing", "trade", "services")
                or band not in BANDS
            ):
                raise ValueError(f"Invalid stratum at row {n}")
            records[ico] = (industry, band)
    except csv.Error as exc:
        raise ValueError(f"Invalid CSV at row {reader.line_num}") from exc
    if not records:
        raise ValueError("No eligible firms")
    return records


def read_sample(data: bytes) -> dict[str, tuple[str, str]]:
    return _parse(data, "size_band")


def read_frozen_sample(directory: Path) -> tuple[dict[str, tuple[str, str]], str]:
    """Load a frozen sample directory, verifying its digest.

    Returns the firm-to-stratum mapping and the sample.csv SHA-256.
    """
    manifest = json.loads((directory / "manifest.json").read_bytes())
    payload = (directory / "sample.csv").read_bytes()
    sample_hash = sha256(payload).hexdigest()
    if not isinstance(manifest, dict) or sample_hash != manifest.get("sample_sha256"):
        raise ValueError("Sample digest differs from the frozen manifest")
    return read_sample(payload), sample_hash


def sample(frame: Path, out: Path, *, seed: int, per_stratum: int) -> int:
    if per_stratum < 1:
        raise ValueError("Quota must be positive")
    data = frame.read_bytes()
    groups = defaultdict(list)
    for industry in ("manufacturing", "trade", "services"):
        for band in BANDS:
            groups[industry, band] = []
    for ico, stratum in _parse(data, "employees").items():
        groups[stratum].append(ico)

    def rank(ico: str) -> tuple[bytes, str]:
        return sha256(f"sk-sample-v1|{seed}|{ico}".encode()).digest(), ico

    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["ico", "industry", "size_band"])
    counts = []
    for (industry, band), members in sorted(groups.items()):
        chosen = sorted(members, key=rank)[:per_stratum]
        writer.writerows((ico, industry, band) for ico in chosen)
        counts.append(
            {
                "industry": industry,
                "size_band": band,
                "eligible": len(members),
                "selected": len(chosen),
                "shortfall": per_stratum - len(chosen),
            }
        )
    payload = stream.getvalue().encode()
    manifest = {
        "schema_version": "1",
        "algorithm": "sk-sample-v1",
        "seed": seed,
        "per_stratum": per_stratum,
        "frame_sha256": sha256(data).hexdigest(),
        "sample_sha256": sha256(payload).hexdigest(),
        "strata": counts,
    }
    sidecar = frame.with_suffix(".json")
    if sidecar != frame and sidecar.is_file():
        provenance = sidecar.read_bytes()
        report = json.loads(provenance)
        if (
            report.get("algorithm") != "sk-frame-v1"
            or report.get("provenance", {}).get("frame_sha256")
            != manifest["frame_sha256"]
            or not report.get("frame_date")
        ):
            raise ValueError("Frame differs from the dated frame manifest")
        manifest.update(
            frame_date=report["frame_date"],
            frame_manifest_sha256=sha256(provenance).hexdigest(),
        )
    out.mkdir(parents=True, exist_ok=False)
    (out / "sample.csv").write_bytes(payload)
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0
