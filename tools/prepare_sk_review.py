"""Screen one dated RPO initial export shard for local D01 review."""

import argparse
import csv
import gzip
import json
import re
from collections import Counter
from datetime import date
from hashlib import file_digest
from pathlib import Path


def _industry(code: str) -> str | None:
    if not re.fullmatch("[0-9]{4}", code):
        return None
    division = int(code[:2])
    if 10 <= division <= 33:
        return "manufacturing"
    if division in (46, 47):
        return "trade"
    if (
        49 <= division <= 53
        or division in {55, 56, 69}
        or 58 <= division <= 63
        or 71 <= division <= 75
        or 77 <= division <= 82
    ):
        return "services"
    return None


def _screen(record: dict, vintage: str) -> tuple[str, dict]:
    codes = record.get("statisticalCodes") or {}
    esa = codes.get("esa2010") or {}
    activity = codes.get("mainActivity") or {}
    if record.get("termination"):
        return "termination_recorded", {}
    if esa.get("codelistCode") != "CL010010" or esa.get("code") != "11002":
        return "other_or_unknown_sector", {}
    if activity.get("codelistCode") != "CL010579" or not (
        industry := _industry(activity.get("code") or "")
    ):
        return "other_or_unknown_activity", {}
    entry = record.get("establishment")
    if not entry or date.fromisoformat(entry).isoformat() > vintage:
        return "entry_unknown_or_late", {}
    ids = {
        x["value"]
        for x in record.get("identifiers", [])
        if x.get("validFrom", "") <= vintage < (x.get("validTo") or "9999-12-31")
    }
    if len(ids) != 1 or not re.fullmatch("[0-9]{8}", next(iter(ids))):
        return "unresolved_identifier", {}
    return "review", {
        "ico": ids.pop(),
        "industry": industry,
        "entry_date": entry,
        "nace": activity["code"],
        "esa": esa["code"],
        "inconsistency": record.get("containsInconsistency"),
        "stakeholders": len(record.get("stakeholders", [])),
        "standalone": "unknown",
        "evidence": "unknown",
    }


def prepare(source: Path, out: Path) -> dict:
    """Keep row locators and evidence for review, excluding personal details."""
    with source.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    counts = Counter()
    out.mkdir(parents=True, exist_ok=False)
    with (
        gzip.open(source, "rt", encoding="utf-8") as stream,
        (out / "queue.csv").open("w", newline="", encoding="utf-8") as target,
    ):
        header = json.loads(next(stream, "").strip() + "]}")
        vintage = date.fromisoformat(header["exportDate"]).isoformat()
        writer = csv.DictWriter(
            target,
            fieldnames=[
                "line",
                "ico",
                "industry",
                "entry_date",
                "nace",
                "esa",
                "inconsistency",
                "stakeholders",
                "standalone",
                "evidence",
            ],
        )
        writer.writeheader()
        for line, raw in enumerate(stream, 2):
            if raw.strip() == "]}":
                if stream.read().strip():
                    raise ValueError("Unexpected trailing content")
                break
            if (line > 2) != raw.startswith(","):
                raise ValueError("Unexpected RPO row delimiter")
            reason, row = _screen(json.loads(raw.removeprefix(",")), vintage)
            counts[reason] += 1
            if row:
                writer.writerow(dict(line=line, **row))
        else:
            raise ValueError("Incomplete RPO export")
    manifest = {
        "version": "rpo-review-v1",
        "export_date": vintage,
        "file": source.name,
        "sha256": digest,
        "counts": counts,
        "reviewed": False,
        "source": "https://frkqbrydxwdp.compat.objectstorage.eu-frankfurt-1.oraclecloud.com/susr-rpo/batch-init/",
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.input, args.out)["counts"])
