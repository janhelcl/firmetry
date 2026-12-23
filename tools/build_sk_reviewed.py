"""Map a screened RPO queue onto the reviewed firm table (D01).

Reads a ``queue.csv`` produced by ``tools/prepare_sk_review.py`` and writes
the reviewed table ``firmetry.sk_frame`` consumes. The approved rules-only
review gate means the queue rows are the evidence: the RPO record locator
backs every row, ``esa2010 == 11002`` (Národné súkromné nefinančné
korporácie) fixes ``private`` and ``nonfinancial`` to yes, and the legal-form
rule in the screener fixes ``standalone``. Employee counts are absent from
RPO, so ``employees`` stays blank and the sampler's size band is unknown;
size class is recovered from RÚZ after the draw instead.

    uv run python tools/build_sk_reviewed.py \
        --queue artifacts/rpo-screen-v3-2026-12-05/queue.csv \
        --out data/sk/reviewed.csv
"""

import argparse
import csv
from collections import Counter
from datetime import date
from pathlib import Path

from firmetry.sk_frame import HEADER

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
INDUSTRIES = ("manufacturing", "trade", "services")
FLAG_VALUES = ("yes", "no", "unknown")
# CL010010 code for domestic private nonfinancial corporations; the label
# itself records private ownership and a nonfinancial sector.
PRIVATE_NONFINANCIAL_ESA = "11002"


def build_reviewed(queue: Path, out: Path) -> dict:
    """Write the reviewed table and return a small summary of it."""
    with queue.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != QUEUE_FIELDS:
            raise ValueError(f"Expected {','.join(QUEUE_FIELDS)} at row 1")
        rows = list(reader)
    if not rows:
        raise ValueError("Queue is empty")
    reviewed: list[dict] = []
    seen: set[str] = set()
    standalone_counts: Counter = Counter()
    for line, row in enumerate(rows, 2):
        ico = row["ico"]
        if len(ico) != 8 or not ico.isdigit() or ico in seen:
            raise ValueError(f"Invalid or duplicate ico at row {line}")
        seen.add(ico)
        if row["esa"] != PRIVATE_NONFINANCIAL_ESA:
            raise ValueError(f"Unexpected esa {row['esa']!r} at row {line}")
        if row["industry"] not in INDUSTRIES:
            raise ValueError(f"Unexpected industry {row['industry']!r} at row {line}")
        if row["standalone"] not in FLAG_VALUES:
            raise ValueError(f"Invalid standalone at row {line}")
        if row["evidence"] not in FLAG_VALUES:
            raise ValueError(f"Invalid evidence at row {line}")
        date.fromisoformat(row["entry_date"])  # rejects malformed locators
        standalone_counts[row["standalone"]] += 1
        reviewed.append(
            {
                "ico": ico,
                "industry": row["industry"],
                "employees": "",
                "private": "yes",
                "standalone": row["standalone"],
                "nonfinancial": "yes",
                "entry_date": row["entry_date"],
                "exit_date": "",
                "evidence": row["evidence"],
            }
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=HEADER, lineterminator="\n")
        writer.writeheader()
        writer.writerows(reviewed)
    return {
        "rows": len(reviewed),
        "standalone": dict(sorted(standalone_counts.items())),
        "out": str(out),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True, help="Screened queue CSV.")
    parser.add_argument("--out", type=Path, required=True, help="Reviewed table CSV.")
    args = parser.parse_args()
    print(build_reviewed(args.queue, args.out))
