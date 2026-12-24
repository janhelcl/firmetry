"""Export only reviewed aggregate tables for the F04 Slovak reconstruction pilot."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from firmetry.reconstruction import PROTOCOL
from firmetry.reconstruction_score import evaluate, verified
from firmetry.sk_experiment import digest, write_csv


def slices(rows: list, scores: Path, target: str, method: str) -> list:
    """Compare snapshot and history for the same validation-selected method."""
    groups = defaultdict(list)
    groups["all", "all"] = list(range(len(rows)))
    for i, e in enumerate(rows):
        for dim in ("industry", "form", "history"):
            groups[dim, e[dim]].append(i)
    output = []
    for view in ("snapshot", "history"):
        estimates = []
        for seed in PROTOCOL["seeds"]:
            with (scores / f"{target}-{view}-{method}-{seed}.csv").open() as f:
                records = [r for r in csv.DictReader(f) if r["split"] == "test"]
            if [r["example_id"] for r in records] != [e["example_id"] for e in rows]:
                raise ValueError("Unpaired predictions")
            estimates.append(
                np.array(
                    [[float(r[k]) for k in ("q10", "q50", "q90")] for r in records]
                )
            )
        for (dim, key), indices in sorted(groups.items()):
            if len(indices) < 2:
                continue
            subset = [rows[i] for i in indices]
            metrics, losses = zip(
                *(evaluate(subset, p[indices]) for p in estimates), strict=True
            )
            firm_losses = np.mean(losses, axis=0)
            output.append(
                {
                    "target": target,
                    "method": method,
                    "view": view,
                    "dimension": dim,
                    "group": key,
                    "firms": len(indices),
                    "median_firm_loss": np.median(firm_losses),
                    "largest_loss_share_pct": round(
                        100 * firm_losses.max() / firm_losses.sum(), 1
                    )
                    if dim == "all" and firm_losses.sum()
                    else "",
                    **{k: np.mean([m[k] for m in metrics]) for k in metrics[0]},
                }
            )
    return output


def report(base: Path, scores: Path, out: Path) -> None:
    groups = verified(base)
    manifest = json.loads((scores / "manifest.json").read_text())
    if manifest["freeze_sha256"] != digest(base / "manifest.json"):
        raise ValueError("Different frozen panel")
    for name, h in manifest["outputs"].items():
        if digest(scores / name) != h:
            raise ValueError(f"Changed {name}")
    breakdown = []
    with (scores / "paired.csv").open() as f:
        for comparison in csv.DictReader(f):
            target = comparison["target"]
            breakdown.extend(
                slices(groups[target, "test"], scores, target, comparison["snapshot"])
            )
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "slices.csv", breakdown)
    for src, names in (
        (base, ["coverage.csv", "attrition.csv", "protocol.json"]),
        (scores, ["scorecard.md", "metrics.csv", "per_seed.csv", "paired.csv"]),
    ):
        for name in names:
            (out / name).write_text((src / name).read_text())
    path = out / "slices.csv"
    path.write_text(path.read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report(args.input, args.scores, args.out)
