"""Freeze D03 label comparisons, review queue and D04 retrospective cohorts."""

import argparse
import csv
import json
from collections import defaultdict
from hashlib import file_digest, sha256
from pathlib import Path
from statistics import median

import pyarrow as pa
import pyarrow.parquet as pq

from .dataset import SPLIT_VERSION, split_for
from .replay import mapping_versions, revision
from .sk_labels import candidates

STRATEGIES = ("strict", "reconciled", "sensitivity", "turnover")
DIMS = ("year", "industry", "size_band", "template_id")
PROTOCOL = {
    "version": "sk-strict-R-v1",
    "split": SPLIT_VERSION,
    "mask": ["assets", "equity"],
    "offsets": list(range(-4, 1)),
    "train_through": 2022,
    "validation": 2023,
    "test": 2024,
    "minimum_firms": {"train": 300, "validation": 50, "test": 50},
    "seeds": [17, 42, 73],
    "methods": ["sector", "catboost"],
    "metric": "firm mean pinball q10/50/90",
    "cutoff": "retrospective D02 snapshot",
    "review_seed": 17,
}


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, default=str) + "\n")


def write_csv(path, rows, fields=None):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_cells(base):
    # Push the current-column allowlist down to Arrow before materializing rows.
    common = [
        ("selected", "=", True),
        ("column_role", "=", "current"),
        ("period_role", "=", "current"),
    ]
    rows = pq.read_table(
        base / "cells.parquet",
        filters=[
            common + [("statement", "=", "income"), ("row", "<=", 9)],
            common + [("concept", "in", ["net_result_pl", "assets", "equity"])],
        ],
        columns=[
            "source_hash",
            "firm_id",
            "year",
            "template_id",
            "statement",
            "row",
            "concept",
            "cell_id",
            "amount",
            "status",
            "currency",
            "multiplier",
            "report_id",
        ],
    )
    grouped = defaultdict(list)
    for r in rows.to_pylist():
        grouped[r["source_hash"]].append(r)
    return grouped


def classify(annual, labels):
    strict, exact, zero, turn = [labels[k]["amount"] for k in STRATEGIES]
    if strict is not None:
        if labels["strict"]["residual"]:
            return "conflict"
        if turn is not None and turn != strict:
            return "turnover_differs"
        return "control"
    if exact is not None:
        return "recovery_agrees" if exact == zero else "recovery_differs"
    if labels["sensitivity"]["all_blank"]:
        return "all_blank"
    missing = annual["missing_components"].split(",")
    if missing == ["goods_sales", "product_sales"]:
        return "service_only"
    if annual["template_id"] == 687 and missing == ["goods_sales"]:
        return "products_services_only"
    if "goods_sales" not in missing and len(missing) == (
        2 if annual["template_id"] == 699 else 1
    ):
        return "goods_only"
    return "underdetermined"


def review_queue(groups):
    def rank(r):
        return sha256(f"17|{r['source_hash']}".encode()).digest()

    queue = []
    used = set()
    for (form, kind), pool in sorted(groups.items()):
        if kind == "control":
            continue
        controls = sorted(
            (
                r
                for r in groups.get((form, "control"), [])
                if r["source_hash"] not in used
            ),
            key=rank,
        )
        chosen = []
        for _ in range(min(5, len(pool))):

            def priority(r, chosen=chosen):
                return (
                    any(c["industry"] == r["industry"] for c in chosen),
                    any(c["year"] == r["year"] for c in chosen),
                    rank(r),
                )

            case = min((r for r in pool if r not in chosen), key=priority)
            chosen.append(case)
            for role in ["case", "control"]:
                if role == "control" and not controls:
                    break
                r = case
                if role == "control":
                    r = min(
                        controls,
                        key=lambda x: (
                            x["industry"] != case["industry"],
                            abs(x["year"] - case["year"]),
                        ),
                    )
                    controls.remove(r)
                    used.add(r["source_hash"])
                queue.append(
                    dict(
                        kind=kind,
                        role=role,
                        pair=case["source_hash"],
                        **{k: r[k] for k in (*DIMS, "source_hash", "report_id")},
                        reviewer="",
                        date="",
                        locator="",
                        verdict="pending",
                        rationale="",
                    )
                )
    return queue


def comparison(rows):
    observed = [r for r in rows if r["amount"] is not None]
    diffs = [
        abs(r["amount"] - r["strict_sales"])
        for r in observed
        if r["strict_sales"] is not None and r["amount"] != r["strict_sales"]
    ]
    result = {
        "total": len(rows),
        "valid": sum(r["outcome"] == "usable" for r in rows),
        "positive_assets": sum(r["positive_assets"] for r in rows),
        "observed": len(observed),
        "with_anchor": sum(r["positive_assets"] for r in observed),
        "overlap": sum(r["strict_sales"] is not None for r in observed),
        "gained": sum(r["strict_sales"] is None for r in observed),
        "lost": sum(
            r["strict_sales"] is not None and r["amount"] is None for r in rows
        ),
        "zero": sum(r["amount"] == 0 for r in observed),
        "negative": sum(r["amount"] < 0 for r in observed),
        "disagreements": len(diffs),
        "max_difference": max(diffs, default=None),
        "failed": sum(bool(r["residual"]) for r in rows),
        "unavailable": sum(
            r["residual"] is None and r["outcome"] == "usable" for r in rows
        ),
    }
    for label, subset in [
        ("included", observed),
        ("excluded", [r for r in rows if r["amount"] is None]),
    ]:
        assets = [r["assets"] for r in subset if r["assets"] is not None]
        result[label + "_median_assets"] = median(assets) if assets else None
    return result


def compare(annuals, grouped):
    records = []
    groups = defaultdict(list)
    for a in annuals:
        cells = grouped.get(a["source_hash"], [])
        if bool(cells) != (a["outcome"] == "usable") or any(
            any(c[k] != a[k] for k in ("year", "report_id", "firm_id", "template_id"))
            or (c["currency"], c["multiplier"]) != ("EUR", 1)
            for c in cells
        ):
            raise ValueError("Inconsistent selected evidence")
        if cells:
            labels = {
                r["strategy"]: r
                for r in candidates(
                    a["template_id"], [c for c in cells if c["statement"] == "income"]
                )
            }
            if labels["strict"]["amount"] != a["strict_sales"]:
                raise ValueError("Strict reference mismatch")
            groups[a["template_id"], classify(a, labels)].append(a)
            a["disputed"] = bool(labels["strict"]["residual"])
            a["target_ids"] = labels["strict"]["evidence"]
        else:
            labels = {
                s: {
                    "strategy": s,
                    "amount": None,
                    "reason": a["outcome"],
                    "formula": None,
                    "residual": None,
                    "evidence": [],
                    "all_blank": False,
                }
                for s in STRATEGIES
            }
        for s in STRATEGIES:
            records.append(
                {
                    k: a[k]
                    for k in (
                        *DIMS,
                        "firm_id",
                        "report_id",
                        "source_hash",
                        "outcome",
                        "assets",
                        "positive_assets",
                        "strict_sales",
                    )
                }
                | labels[s]
                | {
                    "version": "D03-v1",
                    "review": "unreviewed" if cells else "ineligible",
                }
            )
    return records, groups


def eligible(split, year):
    return (
        year <= PROTOCOL["train_through"]
        if split == "train"
        else year == PROTOCOL[split]
    )


def reconstruct(a, history):
    from .dataset import _build_tokens, _make_example_id

    year = a["year"]
    scale = float(a["assets"])
    visible = [
        c
        for y in range(year - 4, year + 1)
        for c in history.get((a["firm_id"], y), [])
        if c["concept"] in PROTOCOL["mask"]
        and c["statement"] in ("assets", "funding")
        and c["year"] == y
        and c["firm_id"] == a["firm_id"]
    ]
    facts = [dict(c, period_end=f"{c['year']}-12-31") for c in visible]
    return {
        "example_id": _make_example_id(a["firm_id"], "R", year, "coarse"),
        "firm_id": a["firm_id"],
        "year": year,
        "task": "R",
        "mask": "coarse",
        "cutoff": PROTOCOL["cutoff"],
        "split": split_for(a["firm_id"]),
        "scale": scale,
        "target": float(a["strict_sales"] / a["assets"]),
        "tokens": _build_tokens(facts, "coarse", year, scale, "R"),
        "source_ids": [c["cell_id"] for c in visible],
        "target_ids": a["target_ids"],
        "history": len({c["year"] for c in visible if c["status"] == "observed"}),
        "audit_industry": a["industry"],
        "size_band": a["size_band"],
        "template_id": a["template_id"],
    }


TASKS = (
    "masked_equity",
    "representation",
    "profitability",
    "peer_pool",
    "R",
    "F",
    "next_assets",
)


def cohorts(annuals, grouped):
    history = {
        (a["firm_id"], a["year"]): grouped[a["source_hash"]]
        for a in annuals
        if a["source_hash"]
    }
    counts = defaultdict(list)
    examples = []
    exclusions = []
    for a in annuals:
        firm, year = a["firm_id"], a["year"]
        split = split_for(firm)
        amounts = {c["concept"]: c["amount"] for c in history.get((firm, year), [])}
        if amounts.get("assets") != a["assets"]:
            raise ValueError("Asset mismatch")
        if not eligible(split, year):
            reason = "outside split years"
        elif not a["positive_assets"]:
            reason = a["outcome"] if not a["source_hash"] else "no anchor"
        elif a["strict_sales"] is None:
            reason = "incomplete"
        elif a["strict_sales"] < 0:
            reason = "negative"
        elif a["disputed"]:
            reason = "conflict"
        else:
            reason = None
        if reason:
            exclusions.append(
                {"firm_id": firm, "year": year, "split": split, "reason": reason}
            )
        else:
            examples.append(reconstruct(a, history))
        if eligible(split, year) and a["positive_assets"]:
            for task, ok in {
                "masked_equity": amounts.get("equity") is not None,
                "representation": amounts.get("equity") is not None,
                "peer_pool": True,
                "profitability": amounts.get("net_result_pl") is not None,
                "R": not reason,
            }.items():
                if ok:
                    counts[task, split, *("all",) * 4].append(firm)
                    counts[task, split, *[a[k] for k in DIMS]].append(firm)
    coverage = []
    for task in TASKS:
        for split in PROTOCOL["minimum_firms"]:
            counts[task, split, *("all",) * 4]
    for (task, split, *dims), firms in sorted(
        counts.items(), key=lambda kv: str(kv[0])
    ):
        coverage.append(
            {"task": task, "split": split}
            | dict(zip(DIMS, dims, strict=True))
            | {"firms": len(set(firms)), "examples": len(firms)}
        )
    return examples, exclusions, coverage


def freeze(base: Path, out: Path):
    meta = json.loads((base / "manifest.json").read_text())
    if not meta["cache_complete"] or meta["population"] != "frozen_sample":
        raise ValueError("Need a completed frozen draw")
    if meta["mapping_versions"] != mapping_versions() or meta["years"] != list(
        range(2019, 2026)
    ):
        raise ValueError("Unexpected mappings or discovery years")
    out.mkdir(parents=True, exist_ok=False)
    annuals = pq.read_table(base / "firm_years.parquet").to_pylist()
    if len(annuals) != meta["firm_years"] or len(
        {(a["firm_id"], a["year"]) for a in annuals}
    ) != len(annuals):
        raise ValueError("Invalid firm-year grid")
    grouped = read_cells(base)
    records, groups = compare(annuals, grouped)
    logical = sha256()
    for record in records:
        logical.update(json.dumps(record, sort_keys=True, default=str).encode() + b"\n")
    pq.write_table(pa.Table.from_pylist(records), out / "label_candidates.parquet")
    review = review_queue(groups)
    write_csv(
        out / "reviews.csv",
        review,
        [
            "kind",
            "role",
            "pair",
            *DIMS,
            "source_hash",
            "report_id",
            "reviewer",
            "date",
            "locator",
            "verdict",
            "rationale",
        ],
    )
    strata = defaultdict(list)
    for r in records:
        for dims in [(), DIMS, ("industry",), ("template_id",)]:
            strata[
                r["strategy"], *tuple(r[k] if k in dims else "all" for k in DIMS)
            ].append(r)
    comparisons = [
        dict(strategy=s, **dict(zip(DIMS, dims, strict=True)), **comparison(rows))
        for (s, *dims), rows in strata.items()
    ]
    write_csv(out / "comparison.csv", comparisons)
    examples, exclusions, coverage = cohorts(annuals, grouped)
    write_csv(out / "task_coverage.csv", coverage)
    write_json(out / "examples.json", examples)
    write_json(out / "exclusions.json", exclusions)
    write_json(out / "protocol.json", PROTOCOL)
    write_json(
        out / "splits.json", {a["firm_id"]: split_for(a["firm_id"]) for a in annuals}
    )
    totals = [r for r in coverage if r["year"] == "all"]
    viable = all(
        r["firms"] >= PROTOCOL["minimum_firms"][r["split"]]
        for r in totals
        if r["task"] == "R"
    )
    lines = [
        "# Slovak discovery",
        "",
        "Unweighted firm-years from firm_years.parquet and cells.parquet. See comparison.csv and label_candidates.parquet.",
        "",
        "| Strategy | Draw | Valid | Amount | With anchor | Added | Lost | Negative | Zero |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in comparisons:
        if all(r[k] == "all" for k in DIMS):
            lines.append(
                "| {strategy} | {total} | {valid} | {observed} | {with_anchor} | {gained} | {lost} | {negative} | {zero} |".format(
                    **r
                )
            )
    lines += [
        "",
        "See task_coverage.csv for splits and strata. Only strict R is considered for scoring.",
        "",
        "| Task | Split | Firms | Examples |",
        "|---|---|---:|---:|",
    ]
    lines.extend(
        "| {task} | {split} | {firms} | {examples} |".format(**r) for r in totals
    )
    lines += [
        "",
        f"Strict R meets pilot counts: {viable}. Review queue entries: {len(review)} pending. No extensions accepted.",
        "F and next assets lack historical snapshots. Peer counts are a pool without judgments. See docs/sk-pilot.md for decisions.",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    write_json(
        out / "manifest.json",
        {
            "revision": revision(),
            "label_candidates_logical_sha256": logical.hexdigest(),
            "code": {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
            "protocol": PROTOCOL,
            "discovery": meta,
            "inputs": {
                p.name: digest(p)
                for p in base.iterdir()
                if p.suffix in {".parquet", ".json"}
            },
            "outputs": {p.name: digest(p) for p in out.iterdir()},
            "viable": viable,
            "review_counts": {
                f"{form}/{kind}": len(rows) for (form, kind), rows in groups.items()
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.input, args.out)
