"""Validate synthetic and public Slovak statements against reviewed mappings."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from typing import Any

_DECIMAL_RE = re.compile(r"[+-]?[0-9]{1,30}(\.[0-9]{1,2})?")


class Invalid(ValueError):
    """Raised when a bundle or mapping fails structural or semantic validation."""

    def __init__(self, reason: str, field: str, detail: str) -> None:
        self.reason = reason
        self.field = field
        self.detail = detail
        super().__init__(f"{reason}: {field} — {detail}")


def template_hash(template: dict) -> str:
    """Hash template content independently of JSON whitespace and key order."""
    canonical = json.dumps(
        template, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _ruz_view(bundle: dict, mapping: dict) -> dict:
    """Resolve the reviewed RÚZ form without changing the source evidence."""
    template = bundle.get("template")
    if not isinstance(template, dict) or not isinstance(template.get("nazov"), str):
        return bundle
    if template_hash(template) != mapping["ruz_template_sha256"]:
        raise Invalid("template_drift", "template", "unreviewed RÚZ layout")

    filing, report, entity = (bundle[key] for key in ("filing", "report", "entity"))
    if not all(isinstance(obj, dict) for obj in (filing, report, entity)):
        raise Invalid("shape_mismatch", "bundle", "expected objects")
    content = report.get("obsah")
    header = content.get("titulnaStrana") if isinstance(content, dict) else None
    if not isinstance(header, dict):
        raise Invalid("shape_mismatch", "titulnaStrana", "missing cover")
    if header.get("ico") != entity.get("ico"):
        raise Invalid("invalid_id", "titulnaStrana.ico", "company mismatch")
    if header.get("typZavierky") != "Riadna":
        raise Invalid("scope", "titulnaStrana", "expected regular accounts")
    size = header.get("typUctovnejJednotky")
    if mapping["template_id"] == 699 and size not in ("malá", "veľká"):
        raise Invalid("scope", "titulnaStrana", "expected small or large POD")
    if mapping["template_id"] == 687 and size not in (None, "mikro"):
        raise Invalid("scope", "titulnaStrana", "expected micro MUJ")
    for key in (
        "konsolidovana",
        "konsolidovanaZavierkaUstrednejStatnejSpravy",
        "suhrnnaUctovnaZavierkaVerejnejSpravy",
    ):
        if filing.get(key, False) is not False or header.get(key, False) is not False:
            raise Invalid("scope", key, "incompatible with individual accounts")
    for source in (header, content, filing):
        if source.get("mena", "EUR") != "EUR" or (
            "multiplier" in source
            and (type(source["multiplier"]) is not int or source["multiplier"] != 1)
        ):
            raise Invalid("shape_mismatch", "units", "expected whole euros")
    _validate_period(filing.get("obdobieOd"), filing.get("obdobieDo"))
    prior = int(filing["obdobieOd"][:4]) - 1
    for key, value in {
        "obdobieOd": filing["obdobieOd"],
        "obdobieDo": filing["obdobieDo"],
        "predchadzajuceObdobieOd": f"{prior:04d}-01",
        "predchadzajuceObdobieDo": f"{prior:04d}-12",
    }.items():
        if header.get(key) != value:
            raise Invalid(
                "invalid_period", f"titulnaStrana.{key}", "inconsistent calendar period"
            )
    # The pinned template binds all header spans and row labels to the mapping.
    tables = [
        table | {"columns": spec["columns"]}
        for table, spec in zip(template["tabulky"], mapping["tables"], strict=True)
    ]
    return bundle | {
        "template": template | {"nazov": {"sk": template["nazov"]}, "tabulky": tables},
        "filing": {"konsolidovana": False, **filing},
        "report": {"mena": "EUR", "multiplier": 1, **report},
    }


def validate(bundle: dict[str, Any], mapping: dict[str, Any]) -> dict:
    original = bundle
    bundle = _ruz_view(bundle, mapping)
    _validate_entity(bundle.get("entity"), mapping)
    _validate_filing(bundle.get("filing"), mapping)
    _validate_report(bundle.get("report"), mapping)
    live = bundle is not original
    _validate_template(bundle.get("template"), mapping, pinned=live)
    if live and any(
        "." in cell
        for table in bundle["report"]["obsah"]["tabulky"]
        for cell in table["data"]
    ):
        raise Invalid("shape_mismatch", "data", "RÚZ requires whole euros")

    e, f, r = bundle["entity"], bundle["filing"], bundle["report"]
    for obj in (e, f, r):
        if type(obj["id"]) is not int or obj["id"] >= 2**63:
            raise Invalid("invalid_id", "id", "expected positive signed int64")
    if (
        f["idUJ"] != e["id"]
        or f["id"] not in e["idUctovnychZavierok"]
        or r["idUctovnejZavierky"] != f["id"]
        or r["id"] not in f["idUctovnychVykazov"]
    ):
        raise Invalid("invalid_id", "links", "inconsistent parent and child IDs")
    try:
        date.fromisoformat(f["datumPodania"])
    except ValueError as exc:
        raise Invalid("invalid_period", "datumPodania", "invalid date") from exc
    return bundle


def _validate_entity(entity: Any, mapping: dict[str, Any]) -> None:
    if not isinstance(entity, dict):
        raise Invalid("shape_mismatch", "entity", "must be a dict")
    eid = entity.get("id")
    if not isinstance(eid, int) or eid <= 0:
        raise Invalid("shape_mismatch", "entity.id", "must be a positive integer")
    ico = entity.get("ico")
    if not isinstance(ico, str) or len(ico) != 8 or not ico.isdigit():
        raise Invalid("shape_mismatch", "entity.ico", "must be an 8-digit string")
    closures = entity.get("idUctovnychZavierok")
    if not isinstance(closures, list) or len(closures) == 0:
        raise Invalid(
            "shape_mismatch", "entity.idUctovnychZavierok", "must be a non-empty list"
        )
    for c in closures:
        if not isinstance(c, int) or c <= 0:
            raise Invalid(
                "shape_mismatch",
                "entity.idUctovnychZavierok",
                "each id must be positive int",
            )


# ---------------------------------------------------------------------------
# Filing
# ---------------------------------------------------------------------------


def _validate_filing(filing: Any, mapping: dict[str, Any]) -> None:
    if not isinstance(filing, dict):
        raise Invalid("shape_mismatch", "filing", "must be a dict")
    fid = filing.get("id")
    if not isinstance(fid, int) or fid <= 0:
        raise Invalid("shape_mismatch", "filing.id", "must be a positive integer")
    iuj = filing.get("idUJ")
    if not isinstance(iuj, int) or iuj <= 0:
        raise Invalid("shape_mismatch", "filing.idUJ", "must be a positive integer")

    period_start = filing.get("obdobieOd")
    period_end = filing.get("obdobieDo")
    _validate_period(period_start, period_end)

    datum = filing.get("datumPodania")
    if not isinstance(datum, str) or not re.match(r"^\d{4}-\d{2}-\d{2}$", datum):
        raise Invalid("invalid_period", "filing.datumPodania", "must be YYYY-MM-DD")

    typ = filing.get("typ")
    if typ != "Riadna":
        raise Invalid("shape_mismatch", "filing.typ", "must be 'Riadna'")
    kons = filing.get("konsolidovana")
    if kons is not False:
        raise Invalid("shape_mismatch", "filing.konsolidovana", "must be false")

    reports = filing.get("idUctovnychVykazov")
    if not isinstance(reports, list) or len(reports) == 0:
        raise Invalid(
            "shape_mismatch", "filing.idUctovnychVykazov", "must be a non-empty list"
        )
    for r in reports:
        if not isinstance(r, int) or r <= 0:
            raise Invalid(
                "shape_mismatch",
                "filing.idUctovnychVykazov",
                "each id must be positive int",
            )


def _validate_period(start: Any, end: Any) -> None:
    if not isinstance(start, str) or not re.match(r"^\d{4}-\d{2}$", start):
        raise Invalid("invalid_period", "filing.obdobieOd", "must be YYYY-MM")
    if not isinstance(end, str) or not re.match(r"^\d{4}-\d{2}$", end):
        raise Invalid("invalid_period", "filing.obdobieDo", "must be YYYY-MM")
    if not start.endswith("-01"):
        raise Invalid("invalid_period", "filing.obdobieOd", "must start in January")
    if not end.endswith("-12"):
        raise Invalid("invalid_period", "filing.obdobieDo", "must end in December")
    start_year = int(start[:4])
    end_year = int(end[:4])
    if start_year < 2 or start_year != end_year:
        raise Invalid(
            "invalid_period", "filing.obdobieDo", "start and end year must match"
        )


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _validate_report(report: Any, mapping: dict[str, Any]) -> None:
    if not isinstance(report, dict):
        raise Invalid("shape_mismatch", "report", "must be a dict")
    rid = report.get("id")
    if not isinstance(rid, int) or rid <= 0:
        raise Invalid("shape_mismatch", "report.id", "must be a positive integer")
    iuz = report.get("idUctovnejZavierky")
    if not isinstance(iuz, int) or iuz <= 0:
        raise Invalid(
            "shape_mismatch", "report.idUctovnejZavierky", "must be a positive integer"
        )
    tid = report.get("idSablony")
    if not isinstance(tid, int) or tid <= 0:
        raise Invalid(
            "shape_mismatch", "report.idSablony", "must be a positive integer"
        )
    if tid != mapping["template_id"]:
        raise Invalid(
            "unsupported_template",
            "report.idSablony",
            f"expected {mapping['template_id']}",
        )
    mena = report.get("mena")
    if mena != "EUR":
        raise Invalid("shape_mismatch", "report.mena", "must be 'EUR'")
    mult = report.get("multiplier")
    if type(mult) is not int or mult != 1:
        raise Invalid("shape_mismatch", "report.multiplier", "must be 1")
    pristupnost = report.get("pristupnostDat")
    if pristupnost != "Verejné":
        raise Invalid("shape_mismatch", "report.pristupnostDat", "must be 'Verejné'")

    obsah = report.get("obsah")
    if not isinstance(obsah, dict):
        raise Invalid("shape_mismatch", "report.obsah", "must be a dict")
    tabulky = obsah.get("tabulky")
    if not isinstance(tabulky, list):
        raise Invalid("shape_mismatch", "report.obsah.tabulky", "must be a list")
    if len(tabulky) != len(mapping["tables"]):
        raise Invalid("shape_mismatch", "report.obsah.tabulky", "table count mismatch")

    for idx, (tbl_spec, tbl_data) in enumerate(
        zip(mapping["tables"], tabulky, strict=True)
    ):
        _validate_report_table(tbl_data, tbl_spec, idx)


def _validate_report_table(tbl_data: Any, tbl_spec: dict, idx: int) -> None:
    if not isinstance(tbl_data, dict):
        raise Invalid(
            "shape_mismatch", f"report.obsah.tabulky[{idx}]", "must be a dict"
        )
    nazov = tbl_data.get("nazov")
    if not isinstance(nazov, dict) or nazov.get("sk") != tbl_spec["name_sk"]:
        raise Invalid(
            "shape_mismatch",
            f"report.obsah.tabulky[{idx}].nazov",
            f"expected sk='{tbl_spec['name_sk']}'",
        )
    data = tbl_data.get("data")
    if not isinstance(data, list):
        raise Invalid(
            "shape_mismatch", f"report.obsah.tabulky[{idx}].data", "must be a list"
        )
    expected_len = (tbl_spec["last_row"] - tbl_spec["first_row"] + 1) * len(
        tbl_spec["columns"]
    )
    if len(data) != expected_len:
        raise Invalid(
            "shape_mismatch",
            f"report.obsah.tabulky[{idx}].data",
            f"expected length {expected_len}, got {len(data)}",
        )
    for i, cell in enumerate(data):
        _validate_cell(cell, f"report.obsah.tabulky[{idx}].data[{i}]")


# ---------------------------------------------------------------------------
# Template
# ---------------------------------------------------------------------------


def _validate_template(template: Any, mapping: dict[str, Any], *, pinned: bool) -> None:
    if not isinstance(template, dict):
        raise Invalid("shape_mismatch", "template", "must be a dict")
    tid = template.get("id")
    if not isinstance(tid, int) or tid <= 0:
        raise Invalid("shape_mismatch", "template.id", "must be a positive integer")
    if tid != mapping["template_id"]:
        raise Invalid(
            "unsupported_template", "template.id", f"expected {mapping['template_id']}"
        )
    nazov = template.get("nazov")
    if not isinstance(nazov, dict) or nazov.get("sk") != mapping.get("template_name"):
        raise Invalid("shape_mismatch", "template.nazov", "name mismatch")

    tabulky = template.get("tabulky")
    if not isinstance(tabulky, list):
        raise Invalid("shape_mismatch", "template.tabulky", "must be a list")
    if len(tabulky) != len(mapping["tables"]):
        raise Invalid("shape_mismatch", "template.tabulky", "table count mismatch")

    for idx, (tbl_spec, tbl_tmpl) in enumerate(
        zip(mapping["tables"], tabulky, strict=True)
    ):
        _validate_template_table(tbl_tmpl, tbl_spec, idx)

    if not pinned and template_hash(template) != mapping.get("template_sha256"):
        raise Invalid(
            "template_drift", "template", "content differs from the reviewed mapping"
        )


def _validate_template_table(tbl_tmpl: Any, tbl_spec: dict, idx: int) -> None:
    prefix = f"template.tabulky[{idx}]"
    if not isinstance(tbl_tmpl, dict):
        raise Invalid("shape_mismatch", prefix, "must be a dict")

    nazov = tbl_tmpl.get("nazov")
    if not isinstance(nazov, dict) or nazov.get("sk") != tbl_spec["name_sk"]:
        raise Invalid(
            "shape_mismatch", f"{prefix}.nazov", f"expected sk='{tbl_spec['name_sk']}'"
        )

    ncols = tbl_tmpl.get("pocetDatovychStlpcov")
    if not isinstance(ncols, int) or ncols <= 0:
        raise Invalid(
            "shape_mismatch",
            f"{prefix}.pocetDatovychStlpcov",
            "must be a positive integer",
        )
    if ncols != len(tbl_spec["columns"]):
        raise Invalid(
            "shape_mismatch",
            f"{prefix}.pocetDatovychStlpcov",
            f"expected {len(tbl_spec['columns'])}, got {ncols}",
        )

    columns = tbl_tmpl.get("columns")
    if not isinstance(columns, list) or columns != tbl_spec["columns"]:
        raise Invalid("shape_mismatch", f"{prefix}.columns", "column names mismatch")

    riadky = tbl_tmpl.get("riadky")
    if not isinstance(riadky, list):
        raise Invalid("shape_mismatch", f"{prefix}.riadky", "must be a list")
    expected_count = tbl_spec["last_row"] - tbl_spec["first_row"] + 1
    if len(riadky) != expected_count:
        raise Invalid(
            "shape_mismatch",
            f"{prefix}.riadky",
            f"expected {expected_count} rows, got {len(riadky)}",
        )
    for i, row in enumerate(riadky):
        if not isinstance(row, dict):
            raise Invalid("shape_mismatch", f"{prefix}.riadky[{i}]", "must be a dict")
        cislo = row.get("cisloRiadku")
        expected_row_num = tbl_spec["first_row"] + i
        if not isinstance(cislo, int) or cislo != expected_row_num:
            raise Invalid(
                "shape_mismatch",
                f"{prefix}.riadky[{i}].cisloRiadku",
                f"expected {expected_row_num}, got {cislo}",
            )


# ---------------------------------------------------------------------------
# Cell validation
# ---------------------------------------------------------------------------


def _validate_cell(cell: Any, field: str) -> None:
    if cell == "":
        return
    if not isinstance(cell, str):
        raise Invalid(
            "shape_mismatch",
            field,
            f"expected string or empty, got {type(cell).__name__}",
        )
    if not _DECIMAL_RE.fullmatch(cell):
        raise Invalid(
            "shape_mismatch",
            field,
            f"not a valid decimal (max 30 int digits, 2 fractional): '{cell}'",
        )
