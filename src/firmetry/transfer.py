"""F06 — Czech transfer decision.

Matched-budget comparisons of local, transfer and joint training with
paired bootstrap uncertainty.  Tiny smoke mode uses reduced budgets and
is explicitly synthetic — never claim success from a tiny run.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from firmetry.benchmark import _pinball, _score, fit_baseline, metrics
from firmetry.model import fit_model

from .dataset import split_for as _split_of

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

BUDGETS = [500, 5_000, -1]  # -1 = full pool
SEEDS = [17, 42, 73]
N_BOOT = 2_000
COVERAGE_GATE = (0.75, 0.85)
GATE_REL_GAIN = 0.05


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _subsample(pool: list[dict], n: int, seed: int) -> list[dict]:
    firms = sorted(
        {e["firm_id"] for e in pool}, key=lambda f: hashlib.sha256(f.encode()).digest()
    )
    chosen = set(firms[:n] if n >= 0 else firms)
    return [e for e in pool if e["firm_id"] in chosen]


def _pooled_sk_cz(sk_train: list[dict], cz_train: list[dict]) -> list[dict]:
    return list(sk_train) + list(cz_train)


def _firm_pinball_map(rows: list[dict]) -> dict[str, float]:
    by_firm: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        pb = (
            sum(
                _pinball(q, r["target"] - r[k])
                for q, k in [(0.1, "q10"), (0.5, "q50"), (0.9, "q90")]
            )
            / 3
        )
        by_firm[r["firm_id"]].append(pb)
    return {k: float(np.mean(v)) for k, v in by_firm.items()}


# ---------------------------------------------------------------------------
# paired bootstrap
# ---------------------------------------------------------------------------


def _paired_bootstrap(
    map_a: dict[str, float],
    map_b: dict[str, float],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Bootstrap paired difference (A - B) over shared firms."""
    firms = sorted(set(map_a) & set(map_b))
    if len(firms) < 2:
        return {
            "mean_diff": float("nan"),
            "ci_lo": float("nan"),
            "ci_hi": float("nan"),
            "n_firms": len(firms),
        }
    diffs = np.array([map_a[f] - map_b[f] for f in firms])
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(diffs), size=len(diffs))
        boot_means[i] = diffs[idx].mean()
    return {
        "mean_diff": float(diffs.mean()),
        "ci_lo": float(np.percentile(boot_means, 2.5)),
        "ci_hi": float(np.percentile(boot_means, 97.5)),
        "n_firms": len(firms),
    }


# ---------------------------------------------------------------------------
# single-seed comparison
# ---------------------------------------------------------------------------


def _run_one_seed(
    sk_val,
    forecasts,
    cz_train,
    sk_train: list[dict],
    cz_val: list[dict],
    cz_test: list[dict],
    cz_budget: int,
    seed: int,
    tiny: bool,
    out: Path,
) -> dict[str, Any]:
    """Run all methods for one seed and one budget. Returns metrics dict."""
    cz_sub = _subsample(cz_train, cz_budget, seed)
    results: dict[str, Any] = {}
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_ids.json").write_text(json.dumps([e["example_id"] for e in cz_sub]))
    sk_pred = fit_model(
        sk_train + forecasts, sk_val, out / "sk", seed=seed, tiny=tiny, multitask=True
    )

    # --- local baselines (CZ only) ---
    local_methods = ["sector", "catboost", "mlp", "transformer"]
    for method in local_methods:
        try:
            pred_fn = (
                fit_model(cz_sub, cz_val, out / "local", seed, tiny)
                if method == "transformer"
                else fit_baseline(method, cz_sub, cz_val, seed=seed, tiny=tiny)
            )
            val_rows = _score(pred_fn, cz_val)
            test_rows = _score(pred_fn, cz_test)
            results[f"local_{method}"] = {
                "val": metrics(val_rows),
                "test": metrics(test_rows),
                "test_firms": _firm_pinball_map(test_rows),
                "predictions": test_rows,
            }
        except Exception as exc:  # noqa: BLE001
            results[f"local_{method}"] = {"error": str(exc)}

    # --- pooled SK+CZ CatBoost control ---
    pooled = _pooled_sk_cz(sk_train, cz_sub)
    try:
        pred_fn = fit_baseline("catboost", pooled, cz_val, seed=seed, tiny=tiny)
        test_rows = _score(pred_fn, cz_test)
        results["pooled_catboost"] = {
            "test": metrics(test_rows),
            "test_firms": _firm_pinball_map(test_rows),
            "predictions": test_rows,
        }
    except Exception as exc:  # noqa: BLE001
        results["pooled_catboost"] = {"error": str(exc)}

    # --- transfer: SK checkpoint then CZ adaptation ---
    try:
        pred_fn = fit_model(
            cz_sub,
            cz_val,
            out / f"transfer_model_s{seed}",
            seed=seed,
            tiny=tiny,
            checkpoint=out / "sk" / "model.pt",
        )
        test_rows = _score(pred_fn, cz_test)
        results["transfer"] = {
            "test": metrics(test_rows),
            "test_firms": _firm_pinball_map(test_rows),
            "predictions": test_rows,
        }
    except Exception as exc:  # noqa: BLE001
        results["transfer"] = {"error": str(exc)}

    # --- joint: mixed country training ---
    try:
        pred_fn = fit_model(
            pooled, cz_val, out / f"joint_model_s{seed}", seed=seed, tiny=tiny
        )
        test_rows = _score(pred_fn, cz_test)
        results["joint"] = {
            "test": metrics(test_rows),
            "test_firms": _firm_pinball_map(test_rows),
            "predictions": test_rows,
        }
    except Exception as exc:  # noqa: BLE001
        results["joint"] = {"error": str(exc)}

    # --- zero-shot: SK model, no CZ calibration ---
    try:
        test_rows = _score(sk_pred, cz_test)
        results["zero_shot"] = {
            "test": metrics(test_rows),
            "test_firms": _firm_pinball_map(test_rows),
            "predictions": test_rows,
        }
    except Exception as exc:  # noqa: BLE001
        results["zero_shot"] = {"error": str(exc)}

    return results


# ---------------------------------------------------------------------------
# validation-based local baseline selection
# ---------------------------------------------------------------------------


def _select_best_local(all_results: list[dict[str, Any]]) -> str | None:
    """Pick the local baseline with lowest mean validation pinball across seeds."""
    candidates = ["local_sector", "local_catboost", "local_mlp"]
    best_method: str | None = None
    best_loss = float("inf")
    for method in candidates:
        losses = []
        for res in all_results:
            entry = res.get(method, {})
            if "val" in entry:
                losses.append(entry["val"].get("mean_pinball", float("nan")))
        if len(losses) == len(all_results):
            avg = float(np.nanmean(losses))
            if avg < best_loss:
                best_loss = avg
                best_method = method
    return best_method


# ---------------------------------------------------------------------------
# aggregate across seeds
# ---------------------------------------------------------------------------


def _aggregate(
    all_results: list[dict[str, Any]], best_local: str | None
) -> dict[str, Any]:
    """Average test metrics across seeds, compute paired bootstraps."""
    method_names = set()
    for res in all_results:
        method_names.update(k for k, v in res.items() if "test" in v)

    agg: dict[str, Any] = {}
    for method in sorted(method_names):
        pinballs = []
        coverages = []
        for res in all_results:
            entry = res.get(method, {})
            if "test" in entry:
                pinballs.append(entry["test"].get("mean_pinball", float("nan")))
                coverages.append(entry["test"].get("coverage_80", float("nan")))
        agg[method] = {
            "mean_pinball": float(np.nanmean(pinballs)) if pinballs else float("nan"),
            "coverage_80": float(np.nanmean(coverages)) if coverages else float("nan"),
            "n_seeds": len(pinballs),
        }

    # paired bootstrap: transfer vs best local, transfer vs pooled, transfer vs zero-shot
    comparisons: dict[str, Any] = {}
    for control in (best_local, "local_transformer", "pooled_catboost", "zero_shot"):
        if not control:
            continue

        def averaged(method):
            maps = [r.get(method, {}).get("test_firms", {}) for r in all_results]
            common = set.intersection(*(set(m) for m in maps))
            return {f: float(np.mean([m[f] for m in maps])) for f in common}

        a, b = averaged("transfer"), averaged(control)
        if a and a.keys() == b.keys():
            comparisons[f"transfer_vs_{control}"] = _paired_bootstrap(a, b, N_BOOT, 42)

    return {"methods": agg, "comparisons": comparisons, "best_local": best_local}


# ---------------------------------------------------------------------------
# decision logic
# ---------------------------------------------------------------------------


def _decide(agg: dict[str, Any], tiny: bool) -> dict[str, Any]:
    """Apply the engineering gate from the protocol."""
    if tiny:
        return {
            "decision": "inconclusive",
            "reason": "Tiny smoke run — synthetic only, not a valid result.",
        }

    best_local = agg.get("best_local")
    if best_local is None:
        return {"decision": "inconclusive", "reason": "No local baseline available."}

    transfer_m = agg["methods"].get("transfer", {})
    local_m = agg["methods"].get(best_local, {})
    if not transfer_m or not local_m:
        return {"decision": "inconclusive", "reason": "Missing method results."}

    tp = transfer_m.get("mean_pinball", float("nan"))
    lp = local_m.get("mean_pinball", float("nan"))
    cov = transfer_m.get("coverage_80", float("nan"))

    if math.isnan(tp) or math.isnan(lp):
        return {"decision": "inconclusive", "reason": "NaN metrics."}

    rel_gain = (lp - tp) / lp if lp != 0 else 0.0
    comp = agg["comparisons"].get(f"transfer_vs_{best_local}", {})
    ci_favors = comp.get("ci_hi", float("nan")) < 0 if comp else False

    checks = {
        "rel_gain_5pct": rel_gain >= GATE_REL_GAIN,
        "ci_favors_transfer": ci_favors,
        "ci_vs_random": agg["comparisons"]
        .get("transfer_vs_local_transformer", {})
        .get("ci_hi", 1)
        < 0,
        "coverage_in_gate": COVERAGE_GATE[0] <= cov <= COVERAGE_GATE[1],
    }

    if all(checks.values()):
        return {
            "decision": "transfer_recommended",
            "checks": checks,
            "rel_gain": rel_gain,
        }
    return {"decision": "inconclusive", "checks": checks, "rel_gain": rel_gain}


# ---------------------------------------------------------------------------
# scorecard
# ---------------------------------------------------------------------------


def _write_scorecard(
    path: Path, agg: dict[str, Any], decision: dict[str, Any], tiny: bool
) -> None:
    lines = ["# F06 Transfer Decision Scorecard", ""]
    if tiny:
        lines.append(
            "> **TINY SMOKE RUN** — synthetic data only. Not a valid research result.\n"
        )
    lines.append(f"Best local baseline: **{agg.get('best_local', 'none')}**\n")
    lines.append("| Method | Mean Pinball | Coverage 80% | Seeds |")
    lines.append("|--------|-------------|-------------|-------|")
    for method, m in sorted(agg["methods"].items()):
        lines.append(
            f"| {method} | {m['mean_pinball']:.4f} | {m['coverage_80']:.2%} | {m['n_seeds']} |"
        )
    lines.append("")
    lines.append("## Paired comparisons (transfer vs control)")
    lines.append("| Comparison | Mean Diff | CI Lo | CI Hi | Firms |")
    lines.append("|-----------|-----------|-------|-------|-------|")
    for name, c in agg.get("comparisons", {}).items():
        lines.append(
            f"| {name} | {c['mean_diff']:.4f} | {c['ci_lo']:.4f} | {c['ci_hi']:.4f} | {c['n_firms']} |"
        )
    lines.append("")
    lines.append(f"## Decision: **{decision['decision']}**")
    lines.append(f"Reason: {decision.get('reason', 'gate evaluation')}")
    if "checks" in decision:
        for k, v in decision["checks"].items():
            lines.append(f"- {k}: {'PASS' if v else 'FAIL'}")
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------


def run_transfer(
    sk: list[dict],
    cz: list[dict],
    out: Path,
    tiny: bool = False,
    forecasts: list[dict] | None = None,
) -> dict[str, Any]:
    """Run matched-budget transfer comparisons.

    Parameters
    ----------
    sk : list[dict]
        Slovak training examples (same interface as benchmark.py).
    cz : list[dict]
        Czech examples with split assignments.
    out : Path
        Output directory for predictions, scorecard and manifest.
    tiny : bool
        Reduced budgets for smoke testing. Never claim success.
    """
    out.mkdir(parents=True, exist_ok=True)

    for country, items in [("CZ", cz), ("SK", sk)]:
        for ex in items:
            if (
                not ex["firm_id"].startswith(country + ":")
                or ex["split"] != _split_of(ex["firm_id"])
                or ex["task"] != "R"
                or ex["mask"] != "coarse"
                or any(t[0] not in {"assets", "equity"} for t in ex["tokens"])
            ):
                raise ValueError(
                    "expected country-specific R coarse examples with frozen splits"
                )
    forecasts = forecasts or []
    if any(
        e["task"] != "F"
        or e["target_year"] > 2022
        or not e["firm_id"].startswith("SK:")
        or _split_of(e["firm_id"]) != "train"
        for e in forecasts
    ):
        raise ValueError("pretraining requires eligible Slovak training histories")
    sk_train = [e for e in sk if e["split"] == "train"]
    sk_val = [e for e in sk if e["split"] == "validation"]
    # partition CZ
    splits: dict[str, list[dict]] = defaultdict(list)
    for ex in cz:
        splits[ex["split"]].append(ex)
    cz_train = splits.get("train", [])
    cz_val = splits.get("validation", [])
    cz_test = splits.get("test", [])

    report = {
        "decision": "inconclusive",
        "budgets": {},
        "skipped": [],
        "tiny": tiny,
        "validation_firms": len({e["firm_id"] for e in cz_val}),
    }
    count = len({e["firm_id"] for e in cz_train})
    for budget in [8, -1] if tiny else BUDGETS:
        if budget > count or not all([cz_train, cz_val, cz_test, sk_train, sk_val]):
            report["skipped"].append(budget)
            continue
        results = []
        for seed in [17] if tiny else SEEDS:
            directory = out / f"b{budget}_s{seed}"
            result = _run_one_seed(
                sk_val,
                forecasts,
                cz_train,
                sk_train,
                cz_val,
                cz_test,
                budget,
                seed,
                tiny,
                directory,
            )
            (directory / "results.json").write_text(json.dumps(result, indent=2))
            results.append(result)
        agg = _aggregate(results, _select_best_local(results))
        decision = (
            _decide(agg, tiny)
            if budget == 500
            else {"decision": "inconclusive", "reason": "Exploratory budget"}
        )
        if budget == 500:
            report["decision"] = decision["decision"]
        report["budgets"][str(budget)] = agg | {"decision": decision}
        _write_scorecard(out / f"scorecard_{budget}.md", agg, decision, tiny)
    (out / "manifest.json").write_text(json.dumps(report, indent=2))
    return report
