"""Screen dated RPO initial export shards for local D01 review.

Accepts one shard or a directory of shards from a single export vintage,
screens every record and merges the review queues into one CSV. Duplicate
IČOs across shards collapse when their records agree and are dropped and
counted when they conflict. Row locators (shard, line) point back at the
source export; no personal data leaves the screen.

Review rules (approved rules-only gate, no per-record audit):

- ``standalone`` comes from the legal form valid at the export date: the
  branch/unit forms in ``BRANCH_UNIT_FORMS`` mark a record as not
  standalone, any other current form marks it standalone, and a record
  without a current form stays unknown.
- ``evidence`` is always "yes": every queued row carries a shard and line
  locator back into the source export.
"""

import argparse
import csv
import gzip
import json
import re
from collections import Counter
from datetime import date
from hashlib import file_digest
from pathlib import Path

QUEUE_FIELDS = [
    "shard",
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
]

# CL000056 legal forms that denote a branch or organizational unit rather
# than a standalone accounting entity (data/sk/codelists/pravne-formy.json):
# 002 organizačná zložka podniku, 005 org. zložka cudzej osoby,
# 332 org. zložka príspevkovej organizácie, 501 odštepný závod v OR,
# 514 oblastný závod poisťovne, 521 samostatná prevádzkareň OÚ.
BRANCH_UNIT_FORMS = frozenset({"002", "005", "332", "501", "514", "521"})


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


def _standalone(record: dict, vintage: str) -> str:
    """Classify a record from its legal form valid at the export date."""
    current = [
        (form.get("validFrom", ""), form["value"]["code"])
        for form in record.get("legalForms") or []
        if form.get("value", {}).get("codelistCode") == "CL000056"
        and form.get("validFrom", "") <= vintage < (form.get("validTo") or "9999-12-31")
    ]
    if not current:
        return "unknown"
    _, code = max(current)
    return "no" if code in BRANCH_UNIT_FORMS else "yes"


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
        "standalone": _standalone(record, vintage),
        "evidence": "yes",
    }


def _shard_sources(source: Path) -> list[Path]:
    if not source.is_dir():
        return [source]
    shards = sorted(source.glob("init_*.json.gz"))
    if not shards:
        raise ValueError(f"No RPO shards found in {source}")
    return shards


def _screen_shard(source: Path) -> tuple[str, str, Counter, list[tuple[str, dict]]]:
    """Screen one shard into (sha256, vintage, counts, [(ico, located row)])."""
    with source.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    counts: Counter = Counter()
    rows: list[tuple[str, dict]] = []
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        header = json.loads(next(stream, "").strip() + "]}")
        vintage = date.fromisoformat(header["exportDate"]).isoformat()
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
                rows.append((row["ico"], {"shard": source.name, "line": line, **row}))
        else:
            raise ValueError("Incomplete RPO export")
    return digest, vintage, counts, rows


def prepare(source: Path, out: Path) -> dict:
    """Screen one shard or a directory of same-vintage shards into a queue."""
    sources = _shard_sources(source)
    files: list[dict] = []
    counts: Counter = Counter()
    vintages: set[str] = set()
    merged: dict[str, dict] = {}
    dropped: set[str] = set()
    identical = 0
    conflicts = 0
    for shard in sources:
        digest, vintage, shard_counts, rows = _screen_shard(shard)
        vintages.add(vintage)
        counts.update(shard_counts)
        files.append(
            {
                "name": shard.name,
                "sha256": digest,
                "counts": dict(sorted(shard_counts.items())),
            }
        )
        for ico, row in rows:
            if ico in dropped:
                conflicts += 1
                continue
            if ico not in merged:
                merged[ico] = row
                continue
            prior = {k: v for k, v in merged[ico].items() if k not in ("shard", "line")}
            current = {k: v for k, v in row.items() if k not in ("shard", "line")}
            if prior == current:
                identical += 1
            else:
                del merged[ico]
                dropped.add(ico)
                conflicts += 1
    if len(vintages) > 1:
        raise ValueError("Shards span multiple export dates")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "queue.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=QUEUE_FIELDS)
        writer.writeheader()
        for ico in sorted(merged):
            writer.writerow(merged[ico])
    manifest = {
        "version": "rpo-review-v3",
        "export_date": next(iter(vintages)),
        "rules": {
            "gate": "rules-only review, no per-record audit (approved deviation)",
            "standalone": (
                "legal form valid at export date; branch/unit forms "
                f"{sorted(BRANCH_UNIT_FORMS)} -> no, other current form -> yes, "
                "no current form -> unknown"
            ),
            "evidence": "always yes; every row carries a shard and line locator",
        },
        "files": files,
        "counts": dict(sorted(counts.items())),
        "deduplication": {
            "identical_copies": identical,
            "conflicting_copies_dropped": conflicts,
        },
        "queued": len(merged),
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
