"""Firmetry benchmark – F04 frozen benchmark and baselines."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .dataset import ALLOWED_CONCEPTS, FORECAST, split_for
from .model import fit_model


def _features(ex):
    cells = {(t[0], t[2]): t[5] for t in ex["tokens"]}
    result = []
    for concept in sorted(ALLOWED_CONCEPTS["rich"] | FORECAST):
        for offset in range(-4, 1):
            value = cells.get((concept, offset))
            result.extend([math.asinh(value or 0.0), float(value is not None)])
    return result


def _pinball(q: float, u: float) -> float:
    return max(q * u, (q - 1) * u)


def _safe_div(a: float, b: float) -> float:
    return a / b if b != 0 else 0.0


def _quantile_sorted(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = q * (len(s) - 1)
    lo = math.floor(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1 - frac) + s[hi] * frac


# ---------------------------------------------------------------------------
# baseline predictors
# ---------------------------------------------------------------------------


class _SectorPredictor:
    """Empirical quantiles conditional on industry+size with global fallback."""

    def __init__(self, train: list[dict], seed: int = 17, tiny: bool = False):
        self._firms = defaultdict(set)
        self._cells: dict[str, list[float]] = defaultdict(list)
        self._global: list[float] = []
        for ex in train:
            ratio = ex["target"]
            self._global.append(ratio)
            key = f"{ex.get('industry', 'unknown')}|{ex.get('size', 'unknown')}"
            self._cells[key].append(ratio)
            self._firms[key].add(ex["firm_id"])
        self._global_q = (
            _quantile_sorted(self._global, 0.1),
            _quantile_sorted(self._global, 0.5),
            _quantile_sorted(self._global, 0.9),
        )

    def __call__(self, examples: list[dict]) -> list[tuple[float, float, float]]:
        out: list[tuple[float, float, float]] = []
        for ex in examples:
            key = f"{ex.get('industry', 'unknown')}|{ex.get('size', 'unknown')}"
            cell = self._cells.get(key, [])
            if len(self._firms[key]) >= 30:
                out.append(
                    (
                        _quantile_sorted(cell, 0.1),
                        _quantile_sorted(cell, 0.5),
                        _quantile_sorted(cell, 0.9),
                    )
                )
            else:
                out.append(self._global_q)
        return out


class _CatBoostPredictor:
    """CatBoost quantile regression (q10, q50, q90)."""

    def __init__(self, train: list[dict], seed: int = 17, tiny: bool = False):
        from catboost import CatBoostRegressor  # type: ignore[import-untyped]

        self._models: dict[str, Any] = {}
        for q, name in [(0.1, "q10"), (0.5, "q50"), (0.9, "q90")]:
            X, y = self._features(train)
            m = CatBoostRegressor(
                loss_function=f"Quantile:alpha={q}",
                iterations=50 if tiny else 200,
                random_seed=seed,
                verbose=0,
                allow_writing_files=False,
                thread_count=1,
            )
            m.fit(X, y)
            self._models[name] = m

    @staticmethod
    def _features(examples: list[dict]) -> tuple[list[list[float]], list[float]]:
        X: list[list[float]] = []
        y: list[float] = []
        for ex in examples:
            X.append(_features(ex))
            y.append(ex.get("target"))
        return X, y

    def __call__(self, examples: list[dict]) -> list[tuple[float, float, float]]:
        X, _ = self._features(examples)
        preds = {n: m.predict(X) for n, m in self._models.items()}
        return [
            tuple(sorted(max(0.0, float(v)) for v in values))
            for values in zip(*preds.values(), strict=True)
        ]


class _MLPPredictor:
    """Small MLP with quantile heads."""

    def __init__(self, train: list[dict], seed: int = 17, tiny: bool = False):
        import torch  # type: ignore[import-untyped]
        from torch import nn  # type: ignore[import-untyped]

        self._torch = torch
        self._nn = nn
        torch.manual_seed(seed)
        hidden = 16 if tiny else 64
        self._net = nn.Sequential(
            nn.Linear(len(_features(train[0])), hidden),
            nn.ReLU(),
            nn.Linear(hidden, 3),
            nn.Softplus(),
        )
        self._opt = torch.optim.Adam(self._net.parameters(), lr=1e-3)
        self._train(train, tiny)

    def _train(self, train: list[dict], tiny: bool) -> None:
        torch = self._torch
        X = torch.as_tensor([_features(e) for e in train], dtype=torch.float32)
        y = torch.tensor([ex["target"] for ex in train], dtype=torch.float32)
        epochs = 5 if tiny else 50
        for _ in range(epochs):
            self._opt.zero_grad()
            out = self._net(X).cumsum(-1)
            # split output into 3 quantile predictions
            X.shape[0]
            loss = torch.tensor(0.0)
            for qi, q in enumerate([0.1, 0.5, 0.9]):
                pred = out[:, qi]
                u = y - pred
                loss = (
                    loss + torch.clamp(q * u, min=0) + torch.clamp((q - 1) * u, min=0)
                )
            loss = loss / 3
            loss.mean().backward()
            self._opt.step()

    def __call__(self, examples: list[dict]) -> list[tuple[float, float, float]]:
        torch = self._torch
        X = self._torch.tensor(
            [_features(e) for e in examples], dtype=self._torch.float32
        )
        with torch.no_grad():
            out = self._net(X).cumsum(-1).numpy()
        return [
            (float(out[i, 0]), float(out[i, 1]), float(out[i, 2]))
            for i in range(len(examples))
        ]


class _LastSalesPredictor:
    """Last observed sales as point estimate with narrow interval."""

    def __init__(self, train: list[dict], seed: int = 17, tiny: bool = False):
        self.fallback = _SectorPredictor(train)

    def __call__(self, examples):
        result = []
        for ex in examples:
            values = [
                (t[2], t[5])
                for t in ex["tokens"]
                if t[0] == "sales" and t[5] is not None
            ]
            result.append((max(values)[1],) * 3 if values else self.fallback([ex])[0])
        return result


_PREDICTOR_MAP: dict[str, type] = {
    "sector": _SectorPredictor,
    "catboost": _CatBoostPredictor,
    "mlp": _MLPPredictor,
    "last": _LastSalesPredictor,
}


def fit_baseline(
    method: str,
    train: list[dict],
    validation: list[dict],
    seed: int = 17,
    tiny: bool = False,
) -> Any:
    """Fit a baseline predictor. *method* is one of sector/catboost/mlp/last."""
    cls = _PREDICTOR_MAP[method]
    return cls(train, seed=seed, tiny=tiny)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def metrics(rows: list[dict]) -> dict[str, Any]:
    """Compute benchmark metrics from prediction rows.

    Each row must have keys: firm_id, target, scale, q10, q50, q90.
    """
    if not rows:
        return {"n_firms": 0, "mean_pinball": float("nan")}

    # per-example pinball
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

    firm_means = [np.mean(v) for v in by_firm.values()]
    mean_pinball = float(np.mean(firm_means))

    # MAE in local currency
    abs_errors = [abs(r["target"] * r["scale"] - r["q50"] * r["scale"]) for r in rows]
    mae = float(np.mean(abs_errors)) if abs_errors else float("nan")

    # ratio error
    mape = float(np.median([abs(r["target"] - r["q50"]) for r in rows]))
    # 80% interval coverage and width
    covered = sum(1 for r in rows if r["q10"] <= r["target"] <= r["q90"])
    coverage = covered / len(rows) if rows else float("nan")
    widths = [r["q90"] - r["q10"] for r in rows]
    mean_width = float(np.mean(widths)) if widths else float("nan")

    return {
        "n_firms": len(by_firm),
        "n_examples": len(rows),
        "mean_pinball": mean_pinball,
        "mae_local": mae,
        "median_ratio_error": mape,
        "coverage_80": coverage,
        "mean_width": mean_width,
    }


# ---------------------------------------------------------------------------
# transformer model (optional)
# ---------------------------------------------------------------------------


def _leakage_check(examples: list[dict]) -> list[str]:
    """Verify hidden target has no effect on model inputs."""
    issues: list[str] = []
    for ex in examples:
        for tok in ex.get("tokens", []):
            concept = tok[0] if isinstance(tok, (list, tuple)) else ""
            allowed = ALLOWED_CONCEPTS[ex["mask"]] | (
                FORECAST if ex["task"] == "F" else set()
            )
            if concept not in allowed:
                issues.append(
                    f"{ex['example_id']}: token exposes sales concept '{concept}'"
                )
    return issues


# ---------------------------------------------------------------------------
# run_benchmark
# ---------------------------------------------------------------------------


def run_benchmark(
    examples: list[dict],
    out: Path,
    seed: int = 17,
    tiny: bool = False,
) -> dict[str, Any]:
    """Run all baselines and the transformer on *examples*, write scorecards.

    Returns a summary dict with per-method metrics and manifest paths.
    """
    out.mkdir(parents=True, exist_ok=True)

    # partition
    splits: dict[str, list[dict]] = defaultdict(list)
    for ex in examples:
        splits[ex.get("split", split_for(ex["firm_id"]))].append(ex)

    train = splits.get("train", [])
    val = splits.get("validation", [])
    test = splits.get("test", [])

    # leakage check
    leakage_issues = _leakage_check(examples)

    if (
        leakage_issues
        or not train
        or not val
        or not test
        or len({e["task"] for e in examples}) != 1
        or any(e["split"] != split_for(e["firm_id"]) for e in examples)
    ):
        raise ValueError("require one masked task with valid, nonempty firm splits")
    # determine task
    task = examples[0].get("task", "R") if examples else "R"

    methods_to_run = ["sector", "catboost", "mlp"]
    if task == "F":
        methods_to_run.append("last")

    summary: dict[str, Any] = {
        "task": task,
        "seed": seed,
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
        "leakage_issues": leakage_issues,
        "methods": {},
    }

    for method in [*methods_to_run, "transformer"]:
        try:
            predictor = (
                fit_model(train, val, out / "model", seed, tiny)
                if method == "transformer"
                else fit_baseline(method, train, val, seed, tiny)
            )
            result = {}
            for name, subset in [("val", val), ("test", test)]:
                rows = _score(predictor, subset)
                result["validation" if name == "val" else "test"] = metrics(rows)
                _write_predictions(out / f"{method}_{name}.json", rows)
                slices = defaultdict(list)
                for row, ex in zip(rows, subset, strict=True):
                    for key in ("industry", "size", "target_year", "mask"):
                        slices[f"{key}={ex.get(key)}"].append(row)
                    slices[f"history={len({t[2] for t in ex['tokens']})}"].append(row)
                    slices[f"zero={row['target'] == 0}"].append(row)
                _write_predictions(
                    out / f"{method}_{name}_slices.json",
                    {k: metrics(v) for k, v in slices.items()},
                )
            summary["methods"][method] = result
        except Exception as exc:  # noqa: BLE001
            summary["methods"][method] = {"error": str(exc)}
            for name, subset in [("val", val), ("test", test)]:
                _write_predictions(
                    out / f"{method}_{name}.json",
                    [
                        {"example_id": e["example_id"], "error": str(exc)}
                        for e in subset
                    ],
                )
    # manifest
    manifest = {
        "task": task,
        "seed": seed,
        "tiny": tiny,
        "n_examples": len(examples),
        "splits": {k: len(v) for k, v in splits.items()},
        "methods": list(summary["methods"].keys()),
        "leakage_issues": leakage_issues,
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str))
    summary["manifest"] = str(manifest_path)

    # scorecard markdown
    _write_scorecard(out / "scorecard.md", summary)

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------------------
# internal helpers
# ---------------------------------------------------------------------------


def _score(pred_fn: Any, examples: list[dict]) -> list[dict]:
    if not examples:
        return []
    preds = pred_fn(examples)
    rows: list[dict] = []
    for ex, (q10, q50, q90) in zip(examples, preds, strict=True):
        rows.append(
            {
                "example_id": ex["example_id"],
                "status": "estimate",
                "firm_id": ex["firm_id"],
                "target": ex["target"],
                "scale": ex["scale"],
                "q10": q10,
                "q50": q50,
                "q90": q90,
            }
        )
    return rows


def _write_predictions(path: Path, rows: list[dict]) -> None:
    path.write_text(json.dumps(rows, indent=2, default=str))


def _write_scorecard(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        f"# Benchmark Scorecard — task {summary['task']}, seed {summary['seed']}",
        "",
    ]
    lines.append(
        f"Train: {summary['n_train']} | Val: {summary['n_val']} | Test: {summary['n_test']}"
    )
    lines.append("")
    if summary["leakage_issues"]:
        lines.append("## Leakage issues")
        for issue in summary["leakage_issues"]:
            lines.append(f"- {issue}")
        lines.append("")
    lines.append("| Method | Split | Pinball | MAE | Coverage | Width |")
    lines.append("|--------|-------|---------|-----|----------|-------|")
    for method, res in summary["methods"].items():
        if "error" in res:
            lines.append(f"| {method} | — | ERROR: {res['error']} | | | |")
            continue
        for split in ("validation", "test"):
            m = res.get(split, {})
            lines.append(
                f"| {method} | {split} "
                f"| {m.get('mean_pinball', 'nan'):.4f} "
                f"| {m.get('mae_local', 'nan'):.2f} "
                f"| {m.get('coverage_80', 'nan'):.2%} "
                f"| {m.get('mean_width', 'nan'):.4f} |"
            )
    path.write_text("\n".join(lines) + "\n")
