"""Freeze current-column evidence, masks and company splits for F04 experiment 2."""

import argparse
import json
import math
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import pyarrow.parquet as pq

from .dataset import SPLIT_VERSION, split_for
from .replay import _load_mapping, mapping_versions, revision
from .sk_experiment import digest, eligible, write_csv, write_json

ASSET_LINES = [
    "noncurrent_assets_sk",
    "current_assets_sk",
    "inventories",
    "short_term_receivables",
]
MASKS = {
    "equity": ASSET_LINES,
    "net_result_pl": [*ASSET_LINES, "equity"],
    "inventories": ["equity"],
    "short_term_receivables": ["equity"],
}
VIEWS = ["minimal", "snapshot", "history"]
MINIMUM = {"train": 300, "validation": 50, "test": 50}
PROTOCOL = {
    "version": "sk-reconstruction-v1",
    "split": SPLIT_VERSION,
    "train_through": 2022,
    "validation": 2023,
    "test": 2024,
    "minimum_firms": MINIMUM,
    "views": VIEWS,
    "snapshot_extra": MASKS,
    "anchor": "log current positive assets",
    "history_offsets": [-4, -3, -2, -1, 0],
    "transform": "asinh(amount/current assets), observed indicator",
    "targets": "observed current / assets, exclude conflicting result aliases",
    "seeds": [17, 42, 73],
    "methods": ["global", "ridge", "catboost", "mlp"],
    "ridge": "train standardized, L2=1, free intercept, train residual quantiles",
    "catboost": "200 CPU iterations per quantile, sort outputs",
    "mlp": "64 ReLU, free median and softplus gaps, full batch Adam 0.01 for 150 epochs",
    "selection": "minimum seed-mean validation pinball per target/view, fixed snapshot method for paired comparisons",
    "metric": "firm mean pinball q10/50/90",
    "cutoff": "retrospective D02 snapshot",
    "bootstrap": {"unit": "firm", "draws": 2000, "seed": 17},
}


def load_panel(base: Path, annuals: list[dict]) -> dict:
    selected = {
        (r["firm_id"], r["year"]): r for r in annuals if r["outcome"] == "usable"
    }
    concepts = {"assets", "net_result_bs", *MASKS, *ASSET_LINES}
    locators = {}
    for form in (687, 699):
        for table in _load_mapping(form)["tables"]:
            for number, concept in table["concept_by_row"].items():
                locators[form, concept] = (table["statement"], int(number))
    table = pq.read_table(
        base / "cells.parquet",
        filters=[
            ("selected", "=", True),
            ("column_role", "=", "current"),
            ("period_role", "=", "current"),
            ("concept", "in", sorted(concepts)),
        ],
        columns=[
            "firm_id",
            "year",
            "concept",
            "statement",
            "row",
            "cell_id",
            "template_id",
            "source_hash",
            "report_id",
            "currency",
            "multiplier",
            "status",
            "amount",
        ],
    )
    panel = defaultdict(dict)
    for c in table.to_pylist():
        key = c["firm_id"], c["year"]
        a = selected.get(key)
        name = c["concept"]
        if (
            not a
            or any(c[k] != a[k] for k in ("source_hash", "template_id", "report_id"))
            or (c["currency"], c["multiplier"]) != ("EUR", 1)
            or locators[c["template_id"], name] != (c["statement"], c["row"])
            or name in panel[key]
            or c["status"] not in ("observed", "blank")
            or (c["status"] == "observed") != (c["amount"] is not None)
        ):
            raise ValueError("Invalid selected evidence")
        panel[key][name] = c
    for key, a in selected.items():
        if (
            panel[key].keys() != concepts
            or panel[key]["assets"]["amount"] != a["assets"]
        ):
            raise ValueError("Incomplete panel or asset mismatch")
    return panel


def inputs(
    panel: dict, firm: str, year: int, target: str, view: str
) -> tuple[list[float], list[str]]:
    anchor = panel[firm, year]["assets"]
    scale = anchor["amount"]
    values = [math.log(float(scale))]
    sources = [anchor["cell_id"]]
    if view == "minimal":
        return values, sources
    for offset in PROTOCOL["history_offsets"] if view == "history" else [0]:
        cells = panel.get((firm, year + offset), {})
        names = MASKS[target] if offset == 0 else ["assets", *MASKS[target]]
        for name in names:
            cell = cells.get(name)
            if cell:
                sources.append(cell["cell_id"])
            amount = cell["amount"] if cell else None
            values.extend(
                [
                    math.asinh(float(amount / scale)) if amount is not None else 0.0,
                    float(amount is not None),
                ]
            )
    return values, sources


def exclusion(cells: dict, target: str) -> str | None:
    if cells[target]["amount"] is None:
        return "missing_target"
    if target == "net_result_pl":
        duplicate = cells["net_result_bs"]["amount"]
        if duplicate is not None and duplicate != cells[target]["amount"]:
            return "conflicting_result"
    return None


def build(annuals: list[dict], panel: dict, splits: dict) -> tuple[list, list]:
    examples, excluded = [], []
    for a in annuals:
        firm, year = a["firm_id"], a["year"]
        split = splits[firm]
        cells = panel.get((firm, year))
        for target in MASKS:
            item = {"firm_id": firm, "year": year, "split": split, "target": target}
            if not eligible(split, year):
                reason = "outside_split_years"
            elif not cells:
                reason = a["outcome"]
            elif (cells["assets"]["amount"] or 0) <= 0:
                reason = "no_anchor"
            else:
                reason = exclusion(cells, target)
            if reason:
                excluded.append(item | {"reason": reason})
                continue
            scale = cells["assets"]["amount"]
            label = cells[target]
            features, sources = {}, {}
            for view in VIEWS:
                features[view], sources[view] = inputs(panel, firm, year, target, view)
                if label["cell_id"] in sources[view]:
                    raise ValueError("Target leaked")
            examples.append(
                item
                | {
                    "example_id": sha256(
                        f"{PROTOCOL['version']}|{firm}|{year}|{target}".encode()
                    ).hexdigest(),
                    "target_id": label["cell_id"],
                    "amount": label["amount"],
                    "scale": scale,
                    "ratio": float(label["amount"] / scale),
                    "features": features,
                    "source_ids": sources,
                    "industry": a["industry"],
                    "form": a["template_id"],
                    "history": sum(
                        (firm, y) in panel for y in range(year - 4, year + 1)
                    ),
                }
            )
    return examples, excluded


def freeze(base: Path, out: Path) -> None:
    meta = json.loads((base / "manifest.json").read_text())
    if (
        meta["population"] != "frozen_sample"
        or not meta["cache_complete"]
        or meta["mapping_versions"] != mapping_versions()
        or meta["years"] != list(range(2019, 2026))
    ):
        raise ValueError("Expected complete D02 draw for 2019–2025")
    annuals = pq.read_table(base / "firm_years.parquet").to_pylist()
    splits = {a["firm_id"]: split_for(a["firm_id"]) for a in annuals}
    if (
        len(splits) != meta["firms"]
        or len(annuals) != len(splits) * 7
        or {(a["firm_id"], a["year"]) for a in annuals}
        != {(f, y) for f in splits for y in meta["years"]}
    ):
        raise ValueError("Invalid firm-year grid")
    examples, excluded = build(annuals, load_panel(base, annuals), splits)
    coverage = []
    for target in MASKS:
        for split in MINIMUM:
            rows = [
                r for r in examples if r["target"] == target and r["split"] == split
            ]
            coverage.append(
                {
                    "target": target,
                    "split": split,
                    "examples": len(rows),
                    "firms": len({r["firm_id"] for r in rows}),
                    "negative": sum(r["ratio"] < 0 for r in rows),
                    "zero": sum(r["ratio"] == 0 for r in rows),
                }
            )
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "protocol.json", PROTOCOL)
    write_json(out / "splits.json", splits)
    write_json(out / "examples.json", examples)
    write_json(out / "exclusions.json", excluded)
    write_csv(out / "coverage.csv", coverage)
    counts = Counter((r["target"], r["split"], r["reason"]) for r in excluded)
    write_csv(
        out / "attrition.csv",
        [
            {"target": t, "split": s, "reason": r, "count": n}
            for (t, s, r), n in sorted(counts.items())
        ],
    )
    write_json(
        out / "manifest.json",
        {
            "revision": revision(),
            "protocol": PROTOCOL,
            "inputs": {
                p: digest(base / p)
                for p in ["manifest.json", "firm_years.parquet", "cells.parquet"]
            },
            "outputs": {p.name: digest(p) for p in out.iterdir()},
            "viable": all(r["firms"] >= MINIMUM[r["split"]] for r in coverage),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.input, args.out)
