"""Score a frozen F04 reconstruction panel with paired company comparisons."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .dataset import split_for
from .reconstruction import MASKS, MINIMUM, PROTOCOL, VIEWS
from .signed_models import predict
from .sk_experiment import digest, eligible, write_csv, write_json

QUANTILES = np.array([0.1, 0.5, 0.9])


def verified(base: Path) -> dict:
    manifest = json.loads((base / "manifest.json").read_text())
    if not manifest["viable"] or manifest["protocol"] != PROTOCOL:
        raise ValueError("Ineligible reconstruction protocol")
    for name in (
        "examples.json",
        "splits.json",
        "protocol.json",
        "coverage.csv",
        "exclusions.json",
        "attrition.csv",
    ):
        if digest(base / name) != manifest["outputs"][name]:
            raise ValueError(f"Changed {name}")
    splits = json.loads((base / "splits.json").read_text())
    groups = defaultdict(list)
    seen = set()
    for e in json.loads((base / "examples.json").read_text()):
        firm, year, split, target = (
            e[k] for k in ("firm_id", "year", "split", "target")
        )
        key = firm, year, target
        if (
            key in seen
            or split != split_for(firm)
            or splits[firm] != split
            or not eligible(split, year)
            or float(e["scale"]) <= 0
            or any(e["target_id"] in e["source_ids"][view] for view in VIEWS)
        ):
            raise ValueError("Duplicate or leaky example")
        seen.add(key)
        groups[target, split].append(e)
    for target in MASKS:
        for split, n in MINIMUM.items():
            if len({e["firm_id"] for e in groups[target, split]}) < n:
                raise ValueError("Insufficient independent firms")
    return groups


def evaluate(rows: list, estimates: np.ndarray) -> tuple[dict, np.ndarray]:
    """One fiscal year per evaluation split implies one observation per firm."""
    if len({e["firm_id"] for e in rows}) != len(rows):
        raise ValueError("Expected one evaluation year per firm")
    y = np.array([e["ratio"] for e in rows])
    scale = np.array([float(e["scale"]) for e in rows])
    delta = y[:, None] - estimates
    losses = np.maximum(QUANTILES * delta, (QUANTILES - 1) * delta).mean(axis=1)
    absolute = np.abs(delta[:, 1])
    return {
        "pinball": losses.mean(),
        "mae_eur": (scale * absolute).mean(),
        "median_error": np.median(absolute),
        "coverage": ((delta[:, 0] >= 0) & (delta[:, 2] <= 0)).mean(),
        "width": (estimates[:, 2] - estimates[:, 0]).mean(),
    }, losses


def interval(diff: np.ndarray) -> tuple[float, float]:
    config = PROTOCOL["bootstrap"]
    draws = np.random.default_rng(config["seed"]).choice(
        diff, (config["draws"], len(diff))
    )
    low, high = np.quantile(draws.mean(axis=1), [0.025, 0.975])
    return float(low), float(high)


def score_target(target: str, groups: dict, out: Path) -> tuple[list, list, dict]:
    train, validation, test = [
        groups[target, s] for s in ("train", "validation", "test")
    ]
    evaluation = validation + test
    y = np.array([e["ratio"] for e in train])
    results = []
    details = []
    losses = {}
    for view in VIEWS:
        x = np.array([e["features"][view] for e in train])
        features = np.array([e["features"][view] for e in evaluation])
        for method in PROTOCOL["methods"]:
            test_losses = []
            for seed in PROTOCOL["seeds"]:
                config = {
                    "target": target,
                    "view": view,
                    "method": method,
                    "seed": seed,
                }
                try:
                    predictions = predict(method, x, y, features, seed)
                    if (
                        predictions.shape != (len(evaluation), 3)
                        or not np.isfinite(predictions).all()
                    ):
                        raise ValueError("Invalid prediction array")
                except Exception as exc:
                    write_json(
                        out / "failed.json",
                        config | {"error": str(exc), "missing": len(evaluation)},
                    )
                    raise
                write_csv(
                    out / f"{target}-{view}-{method}-{seed}.csv",
                    [
                        {
                            "example_id": e["example_id"],
                            "split": e["split"],
                            "q10": lo,
                            "q50": med,
                            "q90": hi,
                        }
                        for e, (lo, med, hi) in zip(
                            evaluation, predictions, strict=True
                        )
                    ],
                )
                for split, rows, p in [
                    ("validation", validation, predictions[: len(validation)]),
                    ("test", test, predictions[len(validation) :]),
                ]:
                    metrics, loss = evaluate(rows, p)
                    details.append(
                        config
                        | {"split": split, "firms": len(rows), "missing": 0}
                        | metrics
                    )
                    if split == "test":
                        test_losses.append(loss)
            losses[view, method] = np.mean(test_losses, axis=0)
            for split in ("validation", "test"):
                records = [
                    r
                    for r in details
                    if r["view"] == view
                    and r["method"] == method
                    and r["split"] == split
                ]
                results.append(
                    {
                        "target": target,
                        "view": view,
                        "method": method,
                        "split": split,
                        "firms": records[0]["firms"],
                        "missing": 0,
                        **{k: np.mean([r[k] for r in records]) for k in metrics},
                    }
                )
    choices = {
        view: min(
            (r for r in results if r["view"] == view and r["split"] == "validation"),
            key=lambda r: r["pinball"],
        )["method"]
        for view in VIEWS
    }
    method = choices["snapshot"]
    comparisons = {"target": target, **choices}
    for name, delta in {
        "history_vs_snapshot": losses["history", method] - losses["snapshot", method],
        "snapshot_vs_minimal": losses["snapshot", method] - losses["minimal", method],
        "snapshot_vs_global": losses["snapshot", method] - losses["snapshot", "global"],
    }.items():
        comparisons[name] = delta.mean()
        comparisons[name + "_low"], comparisons[name + "_high"] = interval(delta)
    return results, details, comparisons


def run(base: Path, out: Path) -> None:
    groups = verified(base)
    out.mkdir(parents=True, exist_ok=False)
    results, details, paired = [], [], []
    for target in MASKS:
        summary, per_seed, comparison = score_target(target, groups, out)
        results.extend(summary)
        details.extend(per_seed)
        paired.append(comparison)
    write_csv(out / "metrics.csv", results)
    write_csv(out / "per_seed.csv", details)
    write_csv(out / "paired.csv", paired)
    lines = [
        "# F04 reconstruction on the Slovak draw",
        "",
        "Three-seed means on the 2024 test split. Selection uses 2023 validation loss only. All methods returned every prediction. See coverage.csv and attrition.csv for eligibility and metrics.csv for validation scores.",
        "",
        "| Target | Inputs | Method | Firms | Pinball | MAE EUR | Median ratio error | Coverage | Width |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        if r["split"] == "test":
            lines.append(
                "| {target} | {view} | {method} | {firms} | {pinball:.5f} | {mae_eur:,.0f} | {median_error:.4f} | {coverage:.1%} | {width:.4f} |".format(
                    **r
                )
            )
    lines += [
        "",
        "## Effect of history",
        "",
        "Test loss change for the validation-selected snapshot method. Negative values favor history. Intervals use 2,000 paired firm bootstraps.",
        "",
        "| Target | Method | Change | 95% interval |",
        "|---|---|---:|---|",
    ]
    for r in paired:
        lines.append(
            "| {target} | {snapshot} | {history_vs_snapshot:+.5f} | [{history_vs_snapshot_low:+.5f}, {history_vs_snapshot_high:+.5f}] |".format(
                **r
            )
        )
    (out / "scorecard.md").write_text("\n".join(lines) + "\n")
    write_json(
        out / "manifest.json",
        {
            "freeze_sha256": digest(base / "manifest.json"),
            "code": {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
            "outputs": {p.name: digest(p) for p in out.iterdir()},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.input, args.out)
