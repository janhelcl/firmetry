"""Populate a fresh offline registry cache using the checked-in replay fixture."""

from pathlib import Path
from urllib.parse import urlparse

from firmetry.registry import fetch

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "sk699"


def fixture_transport(url: str) -> tuple[int, bytes, dict]:
    endpoint = urlparse(url).path.split("/")[-1]
    if endpoint == "uctovne-jednotky":
        return 200, b'{"id":[11]}', {}
    name = {
        "uctovna-jednotka": "entity",
        "uctovna-zavierka": "filing",
        "uctovny-vykaz": "report",
        "sablona": "template",
    }[endpoint]
    return 200, (FIXTURES / f"{name}.json").read_bytes(), {}


if __name__ == "__main__":
    out = Path("artifacts/sk-fixture")
    out.mkdir(parents=True, exist_ok=False)
    state = fetch(
        out, "2024-01-01", 1, 5, transport=fixture_transport, sleep=lambda _: None
    )
    print(f"complete={state['complete']} out={out}")
