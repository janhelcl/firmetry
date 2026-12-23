"""Synthetic tests for the D02 streaming line profiles."""

from decimal import Decimal

import pytest

from firmetry.sk_profiles import LineProfiles


def make_cell(**overrides):
    """One verified 699 income cell: current goods sales."""
    cell = {
        "year": 2024,
        "template_id": 699,
        "industry": "trade",
        "size_band": "small",
        "statement": "income",
        "row": 3,
        "column_role": "current",
        "period_role": "current",
        "label": "Goods and materials",
        "concept": "goods_sales",
        "status": "observed",
        "amount": Decimal(100),
    }
    cell.update(overrides)
    return cell


def test_counts_reconcile_and_metadata():
    profiles = LineProfiles()
    for amount in ("100", "250.5", "7", "0", "0.00", "-3"):
        profiles.add(make_cell(amount=Decimal(amount)))
    profiles.add(make_cell(status="blank", amount=None))
    profiles.add(make_cell(status="blank", amount=None))
    profiles.add(make_cell(status="parse_failure", amount=None))
    (row,) = profiles.rows()
    assert row["template_id"] == 699
    assert row["year"] == 2024
    assert row["industry"] == "trade"
    assert row["size_band"] == "small"
    assert row["statement"] == "income"
    assert row["row"] == 3
    assert row["column_role"] == "current"
    assert row["period_role"] == "current"
    assert row["label"] == "Goods and materials"
    assert row["concept"] == "goods_sales"
    assert row["total"] == 9
    assert row["positive"] == 3
    assert row["explicit_zero"] == 2
    assert row["negative"] == 1
    assert row["blank"] == 2
    assert row["parse_failure"] == 1
    assert row["total"] == (
        row["blank"]
        + row["explicit_zero"]
        + row["positive"]
        + row["negative"]
        + row["parse_failure"]
    )
    # Observed values only: [-3, 0, 0, 7, 100, 250.5], nearest rank.
    assert row["p10"] == Decimal(-3)
    assert row["p50"] == 0
    assert row["p90"] == Decimal("250.5")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("year", 2023),
        ("template_id", 687),
        ("industry", "manufacturing"),
        ("size_band", "micro"),
        ("statement", "assets"),
        ("row", 4),
        ("column_role", "prior"),
        ("period_role", "prior"),
        ("label", "Products sold"),
        ("concept", None),
    ],
)
def test_each_dimension_forms_its_own_group(field, value):
    profiles = LineProfiles()
    profiles.add(make_cell())
    profiles.add(make_cell(**{field: value}))
    assert len(profiles.rows()) == 2


def test_identical_cells_merge_into_one_line():
    profiles = LineProfiles()
    for _ in range(3):
        profiles.add(make_cell(amount=Decimal(10)))
    (row,) = profiles.rows()
    assert row["total"] == 3
    assert row["positive"] == 3


@pytest.mark.parametrize(
    ("amounts", "p10", "p50", "p90"),
    [
        ([5], 5, 5, 5),
        # Nearest rank, not interpolation: the p50 of four values is the 2nd.
        ([10, 20, 30, 40], 10, 20, 40),
        ([-5, 0, 3, 7, 100], -5, 3, 100),
        ([1, 2, 3, 4, 5, 6, 7], 1, 4, 7),
        # Two values: every rank below 100% selects the smaller one.
        (
            [Decimal("1.5"), Decimal("2.5")],
            Decimal("1.5"),
            Decimal("1.5"),
            Decimal("2.5"),
        ),
    ],
)
def test_nearest_rank_quantiles(amounts, p10, p50, p90):
    profiles = LineProfiles()
    for amount in amounts:
        profiles.add(make_cell(amount=Decimal(amount)))
    (row,) = profiles.rows()
    assert row["p10"] == Decimal(p10)
    assert row["p50"] == Decimal(p50)
    assert row["p90"] == Decimal(p90)


def test_amounts_stay_exact_decimals():
    exact = Decimal("1234.567890123456789")
    profiles = LineProfiles()
    profiles.add(make_cell(amount=exact))
    (row,) = profiles.rows()
    assert isinstance(row["p50"], Decimal)
    assert row["p10"] == row["p50"] == row["p90"] == exact


def test_missing_cells_do_not_affect_quantiles():
    profiles = LineProfiles()
    profiles.add(make_cell(amount=Decimal(10)))
    profiles.add(make_cell(amount=Decimal(20)))
    profiles.add(make_cell(status="blank", amount=None))
    profiles.add(make_cell(status="blank", amount=None))
    profiles.add(make_cell(status="parse_failure", amount=None))
    (row,) = profiles.rows()
    assert row["total"] == 5
    assert row["p10"] == Decimal(10)
    assert row["p50"] == Decimal(10)
    assert row["p90"] == Decimal(20)


def test_no_observed_values_give_null_quantiles():
    profiles = LineProfiles()
    profiles.add(make_cell(status="blank", amount=None))
    profiles.add(make_cell(status="parse_failure", amount=None))
    (row,) = profiles.rows()
    assert row["total"] == 2
    assert row["blank"] == 1
    assert row["parse_failure"] == 1
    assert row["p10"] is None
    assert row["p50"] is None
    assert row["p90"] is None


def test_signed_zero_counts_as_explicit_zero():
    profiles = LineProfiles()
    profiles.add(make_cell(amount=Decimal("-0.00")))
    (row,) = profiles.rows()
    assert row["explicit_zero"] == 1
    assert row["positive"] == 0
    assert row["negative"] == 0
    assert row["p50"] == 0


def test_rows_sorted_with_null_concept_last():
    profiles = LineProfiles()
    for year in (2023, 2024):
        for concept in ("goods_sales", None, "product_sales"):
            profiles.add(make_cell(year=year, concept=concept))
    order = [(row["year"], row["concept"]) for row in profiles.rows()]
    assert order == [
        (2023, "goods_sales"),
        (2023, "product_sales"),
        (2023, None),
        (2024, "goods_sales"),
        (2024, "product_sales"),
        (2024, None),
    ]


def test_rows_do_not_depend_on_feed_order():
    cells = [
        make_cell(
            year=year,
            row=row,
            status=status,
            amount=Decimal(amount) if amount is not None else None,
        )
        for year in (2023, 2024)
        for row in (3, 4)
        for amount, status in (("10", "observed"), ("0", "observed"), (None, "blank"))
    ]
    forward, backward = LineProfiles(), LineProfiles()
    for cell in cells:
        forward.add(cell)
    for cell in reversed(cells):
        backward.add(cell)
    rows = forward.rows()
    assert rows == backward.rows()
    assert rows == forward.rows()


def test_rows_snapshot_is_stable_across_later_adds():
    profiles = LineProfiles()
    profiles.add(make_cell(amount=Decimal(10)))
    before = profiles.rows()
    profiles.add(make_cell(row=9, amount=Decimal(90)))
    after = profiles.rows()
    assert len(before) == 1
    assert len(after) == 2
    assert before[0] == after[0]


def test_row_fields_are_fixed():
    profiles = LineProfiles()
    profiles.add(make_cell(report_id="r1", source_hash="abc"))
    (row,) = profiles.rows()
    assert set(row) == {
        "template_id",
        "year",
        "industry",
        "size_band",
        "statement",
        "row",
        "column_role",
        "period_role",
        "label",
        "concept",
        "total",
        "blank",
        "explicit_zero",
        "positive",
        "negative",
        "parse_failure",
        "p10",
        "p50",
        "p90",
    }


def test_missing_field_rejected():
    cell = make_cell()
    del cell["label"]
    with pytest.raises(ValueError, match="label"):
        LineProfiles().add(cell)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"status": "undisclosed"}, "status"),
        ({"status": "missing"}, "status"),
        ({"amount": None}, "Decimal"),
        ({"amount": 5}, "Decimal"),
        ({"amount": 1.5}, "Decimal"),
        ({"year": "2024"}, "year"),
        ({"template_id": "699"}, "template_id"),
        ({"row": "3"}, "row"),
        ({"concept": 42}, "concept"),
    ],
)
def test_invalid_cells_rejected(overrides, match):
    with pytest.raises(ValueError, match=match):
        LineProfiles().add(make_cell(**overrides))


@pytest.mark.parametrize("status", ["blank", "parse_failure"])
def test_non_observed_cells_must_not_carry_amounts(status):
    with pytest.raises(ValueError, match="amount"):
        LineProfiles().add(make_cell(status=status, amount=Decimal(0)))


def test_invalid_cell_leaves_no_state():
    profiles = LineProfiles()
    with pytest.raises(ValueError):
        profiles.add(make_cell(status="observed", amount=None))
    assert profiles.rows() == []


def test_streaming_volume_reconciles():
    """100k synthetic cells: counts reconcile and quantiles match an
    independently computed nearest rank over the observed values."""
    profiles = LineProfiles()
    lines, per_line = 25, 4000
    observed: dict[int, list[int]] = {line: [] for line in range(lines)}
    for line in range(lines):
        for i in range(per_line):
            kind = i % 8
            amount = ((i * 37 + line * 11) % 201) - 100
            if kind < 5:
                status, value = "observed", Decimal(amount)
                observed[line].append(amount)
            elif kind < 7:
                status, value = "blank", None
            else:
                status, value = "parse_failure", None
            profiles.add(make_cell(row=line + 1, status=status, amount=value))
    rows = profiles.rows()
    assert len(rows) == lines
    for line, row in enumerate(rows):
        assert row["row"] == line + 1
        assert row["total"] == per_line
        assert row["total"] == (
            row["blank"]
            + row["explicit_zero"]
            + row["positive"]
            + row["negative"]
            + row["parse_failure"]
        )
        values = sorted(observed[line])
        assert row["explicit_zero"] + row["positive"] + row["negative"] == len(values)
        for percent in (10, 50, 90):
            rank = (percent * len(values) + 99) // 100
            assert row[f"p{percent}"] == Decimal(values[rank - 1])
