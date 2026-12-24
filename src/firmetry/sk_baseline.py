"""Score only the frozen, retrospective strict R pilot."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from .dataset import split_for
from .sk_experiment import PROTOCOL, digest, eligible, write_csv, write_json


def validate(examples):
    ids = set()
    parts = defaultdict(list)
    for e in examples:
        split = split_for(e["firm_id"])
        if (
            split != e["split"]
            or not eligible(split, e["year"])
            or e["example_id"] in ids
            or e["mask"] != "coarse"
            or e["task"] != "R"
            or not math.isfinite(e["target"])
            or not math.isfinite(e["scale"])
            or e["target"] < 0
            or e["scale"] <= 0
            or not e["target_ids"]
            or set(e["source_ids"]) & set(e["target_ids"])
            or any(
                t[0] not in PROTOCOL["mask"]
                or t[2] not in PROTOCOL["offsets"]
                or t[3] != "current"
                for t in e["tokens"]
            )
        ):
            raise ValueError("Invalid split, mask or target")
        ids.add(e["example_id"])
        parts[split].append(e)
    for split, n in PROTOCOL["minimum_firms"].items():
        if len({e["firm_id"] for e in parts[split]}) < n:
            raise ValueError("Below pilot minimum")
    return parts


def slices(rows):
    from .benchmark import metrics

    groups = defaultdict(list)
    for row in rows:
        groups["all", "all"].append(row)
        for k in (
            "audit_industry",
            "size_band",
            "year",
            "template_id",
            "history",
            "zero",
        ):
            groups[k, row[k]].append(row)
    for (dim, value), subset in groups.items():
        stats = metrics(subset)
        n, p, z = len(subset), stats["coverage_80"], 1.96
        center = p + z**2 / (2 * n)
        half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n * n))
        yield {
            "dimension": dim,
            "value": value,
            **stats,
            "coverage_low": (center - half) / (1 + z**2 / n),
            "coverage_high": (center + half) / (1 + z**2 / n),
        }


def paired_interval(test_predictions):
    """Average over seeds first, then resample the same held-out firms."""
    import numpy as np

    paired = defaultdict(list)
    for (method, seed), rows in test_predictions.items():
        by_firm = defaultdict(list)
        for r in rows:
            errors = [r["target"] - r[q] for q in ("q10", "q50", "q90")]
            by_firm[r["firm_id"]].append(
                sum(
                    max(q * u, (q - 1) * u)
                    for q, u in zip((0.1, 0.5, 0.9), errors, strict=True)
                )
                / 3
            )
        paired[method, seed] = {k: np.mean(v) for k, v in by_firm.items()}
    firms = list(next(iter(paired.values())))
    if any(set(loss) != set(firms) for loss in paired.values()):
        raise ValueError("Unpaired test firms")
    d = np.mean(
        [
            [paired["catboost", seed][f] - paired["sector", seed][f] for f in firms]
            for seed in PROTOCOL["seeds"]
        ],
        axis=0,
    )
    draws = np.random.default_rng(17).choice(d, size=(2000, len(d))).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return f"CatBoost minus global pinball loss averaged over seeds is {d.mean():.5f}. The paired 95% interval across 2,000 firm bootstraps is [{low:.5f}, {high:.5f}]."


def run(base: Path, out: Path):
    from .benchmark import _score, fit_baseline

    manifest = json.loads((base / "manifest.json").read_text())
    if not manifest["viable"] or manifest["protocol"] != PROTOCOL:
        raise ValueError("Ineligible discovery snapshot")
    for name in (
        "examples.json",
        "splits.json",
        "protocol.json",
        "exclusions.json",
        "task_coverage.csv",
    ):
        if digest(base / name) != manifest["outputs"][name]:
            raise ValueError(f"Changed {name}")
    parts = validate(json.loads((base / "examples.json").read_text()))
    out.mkdir(parents=True, exist_ok=False)
    excluded = Counter(
        e["reason"] for e in json.loads((base / "exclusions.json").read_text())
    )
    summary = []
    test_predictions = {}
    lines = [
        "# Strict sales R, retrospective Slovak pilot",
        "",
        "Exclusions by firm-year from exclusions.json",
        str(dict(excluded)),
        "",
        "| Method | Seed | Split | Firms | Missing | Pinball | MAE EUR | Median ratio error | Coverage | Width |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed in PROTOCOL["seeds"]:
        for method in PROTOCOL["methods"]:
            model = fit_baseline(method, parts["train"], parts["validation"], seed)
            for split in ("validation", "test"):
                rows = _score(model, parts[split])
                for e, row in zip(parts[split], rows, strict=True):
                    if row["example_id"] != e["example_id"] or not all(
                        math.isfinite(row[q]) for q in ["q10", "q50", "q90"]
                    ):
                        raise ValueError("Missing or invalid predictions")
                    row.update(
                        {
                            k: e[k]
                            for k in (
                                "audit_industry",
                                "size_band",
                                "year",
                                "template_id",
                                "history",
                            )
                        }
                    )
                    row["zero"] = e["target"] == 0
                write_json(out / f"{method}-{seed}-{split}.json", rows)
                if split == "test":
                    test_predictions[method, seed] = rows
                for stats in slices(rows):
                    summary.append(
                        {"method": method, "seed": seed, "split": split, **stats}
                    )
                    if stats["dimension"] == "all":
                        lines.append(
                            "| {method} | {seed} | {split} | {n_firms} | 0 | {mean_pinball:.6f} | {mae_local:.2f} | {median_ratio_error:.4f} | {coverage_80:.3f} | {mean_width:.4f} |".format(
                                **summary[-1]
                            )
                        )
    lines.extend(["", paired_interval(test_predictions)])
    write_csv(out / "slices.csv", summary)
    (out / "scorecard.md").write_text("\n".join(lines) + "\n")
    write_json(
        out / "manifest.json",
        {
            "freeze_sha256": digest(base / "manifest.json"),
            "protocol": PROTOCOL,
            "outputs": {p.name: digest(p) for p in out.iterdir()},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.input, args.out)
