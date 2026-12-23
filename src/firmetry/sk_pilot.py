"""Join a frozen population to one verified registry snapshot offline."""

import json
import re
from hashlib import sha256
from pathlib import Path

from .registry import MANIFEST_NAME, current_objects
from .replay import mapping_versions
from .sk_coverage import summarize
from .sk_sample import read_sample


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
        manifest = json.loads((sample / "manifest.json").read_bytes())
        path = sample / "sample.csv"
        payload = path.read_bytes()
        sample_hash = sha256(payload).hexdigest()
        if not isinstance(manifest, dict) or sample_hash != manifest.get(
            "sample_sha256"
        ):
            raise ValueError("Sample digest differs from the frozen manifest")
        selected = read_sample(payload)
    if not selected:
        raise ValueError("No firms with valid identifiers in the requested population")
    report = {
        "schema_version": "1",
        "mapping_versions": mapping_versions(),
        "cache_manifest_sha256": sha256(snapshot).hexdigest(),
        "cache_complete": state["complete"],
        "population": "all_cached_unreviewed" if sample is None else "frozen_sample",
        "sample_sha256": sample_hash,
        "firms": len(selected),
        "years": years,
        "rows": summarize(objects, state, selected, years),
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "coverage.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"firms={len(selected)} cache_complete={state['complete']} out={out}")
    return 0
