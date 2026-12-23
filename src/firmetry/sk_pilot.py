"""Join a frozen population to one verified registry snapshot offline."""

import json
import re
from hashlib import sha256
from pathlib import Path

from .registry import MANIFEST_NAME, current_objects
from .replay import mapping_versions
from .sk_collect import _firm_row
from .sk_coverage import summarize
from .sk_sample import read_frozen_sample


def coverage(cache: Path, sample: Path | None, years: list[int], out: Path) -> int:
    if not years or any(not 1000 <= year <= 9999 for year in years):
        raise ValueError("Provide four-digit fiscal years")
    years = sorted(set(years))
    snapshot = (cache / MANIFEST_NAME).read_bytes()
    state = json.loads(snapshot)
    objects = current_objects(cache, manifest=state)
    sample_hash = None
    if sample is None:
        selected = {
            ico: ("unreviewed", "unknown")
            for entity in objects["entity"].values()
            if isinstance(ico := entity.get("ico"), str)
            and re.fullmatch("[0-9]{8}", ico)
        }
    else:
        selected, sample_hash = read_frozen_sample(sample)
    if not selected:
        raise ValueError("No firms with valid identifiers in the requested population")
    retrieval = None
    if sample and state.get("config"):
        results, collected_years = collection_results(
            cache, sample, selected, sample_hash, state, objects
        )
        if not set(years) <= set(collected_years):
            raise ValueError("Coverage years outside the collection")
        retrieval = {ico: r["status"] for ico, r in results.items()}
    report = {
        "schema_version": "2",
        "mapping_versions": mapping_versions(),
        "cache_manifest_sha256": sha256(snapshot).hexdigest(),
        "cache_complete": state["complete"],
        "population": "all_cached_unreviewed" if sample is None else "frozen_sample",
        "sample_sha256": sample_hash,
        "firms": len(selected),
        "years": years,
        "rows": summarize(objects, state, selected, years, retrieval),
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "coverage.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"firms={len(selected)} cache_complete={state['complete']} out={out}")
    return 0


def collection_results(
    cache: Path,
    sample: Path,
    selected: dict,
    sample_hash: str,
    state: dict,
    objects: dict,
) -> tuple[dict, list[int]]:
    """Check that the per-firm outcomes still describe this draw and cache."""
    config = state.get("config")
    if (
        not config
        or config["sample_sha256"] != sample_hash
        or config["sample_manifest_sha256"]
        != sha256((sample / MANIFEST_NAME).read_bytes()).hexdigest()
    ):
        raise ValueError("Collection requires its original frozen draw")
    report = json.loads((cache / "collection.json").read_bytes())
    start, end = config["from_year"], config["to_year"]
    years = list(range(start, end + 1))
    results = {r["ico"]: r for r in report["results"]}
    if (
        report["config"] != config
        or report["years"] != years
        or report["attempts"] != len(state["log"])
        or report["complete"] != state["complete"]
        or results.keys() != selected.keys()
        or len(results) != len(report["results"])
    ):
        raise ValueError("Stale or inconsistent collection summary")
    pending = {t["ico"] for t in state["queue"]}
    for ico, row in results.items():
        expected = _firm_row(
            ico, selected[ico], row["entity_ids"], state, objects, pending, start, end
        )
        if row != expected:
            raise ValueError("Inconsistent per-firm retrieval outcome")
    return results, years
