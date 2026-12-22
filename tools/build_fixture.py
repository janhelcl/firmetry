"""Build RÚZ-shaped fixture bundle from replay-case.json and sk-699.json."""

import json
from pathlib import Path


def build(repo_root: Path) -> dict[str, dict]:
    case = json.loads((repo_root / "specs" / "replay-case.json").read_text())
    mapping = json.loads((repo_root / "specs" / "sk-699.json").read_text())

    entity = dict(case["entity"])

    filing = dict(case["filing"])

    report = dict(case["report"])
    report["multiplier"] = 1

    tables = []
    for tbl in mapping["tables"]:
        first, last = tbl["first_row"], tbl["last_row"]
        rows = [{"cisloRiadku": r} for r in range(first, last + 1)]
        tables.append(
            {
                "nazov": {"sk": tbl["name_sk"]},
                "pocetDatovychStlpcov": len(tbl["columns"]),
                "riadky": rows,
                "columns": tbl["columns"],
            }
        )

    template = {
        "id": mapping["template_id"],
        "nazov": {"sk": mapping["template_name"]},
        "tabulky": tables,
    }

    report["obsah"] = {"tabulky": []}
    for tbl in mapping["tables"]:
        stmt = tbl["statement"]
        case_rows = case["rows"].get(stmt, {})
        data: list[str | int | None] = []
        for r in range(tbl["first_row"], tbl["last_row"] + 1):
            row_vals = case_rows.get(str(r))
            if row_vals is not None:
                data.extend(row_vals)
            else:
                data.extend([None] * len(tbl["columns"]))
        report["obsah"]["tabulky"].append(
            {
                "nazov": {"sk": tbl["name_sk"]},
                "data": ["" if v is None else str(v) for v in data],
            }
        )

    return {"entity": entity, "filing": filing, "report": report, "template": template}


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "tests" / "fixtures" / "sk699"
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = build(repo_root)
    for name, obj in bundle.items():
        path = out_dir / f"{name}.json"
        path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
