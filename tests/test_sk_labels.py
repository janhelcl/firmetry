from decimal import Decimal

import pytest

from firmetry.sk_labels import candidates


def labels(form, values):
    cells = [
        {
            "row": i,
            "amount": None if v is None else Decimal(v),
            "status": "blank" if v is None else "observed",
            "cell_id": str(i),
        }
        for i, v in enumerate(values, 1)
    ]
    return {r["strategy"]: r for r in candidates(form, cells)}


def test_complete_signed_and_turnover():
    result = labels(699, [999, 90, 20, 30, 50, -10, 0, 0, 0])
    assert result["strict"]["amount"] == 100
    assert result["strict"]["residual"] == 0
    assert result["turnover"]["amount"] == 999
    assert result["strict"]["evidence"] == ["3", "4", "5"]


@pytest.mark.parametrize("goods", [None, 15])
def test_exact_total_with_blanks(goods):
    result = labels(687, [860000, goods, None, -50, 0, 50, 10000])
    assert result["strict"]["amount"] is None
    assert result["reconciled"]["amount"] == 850000
    assert result["reconciled"]["residual"] is None
    assert result["sensitivity"]["amount"] == (goods or 0)
    assert result["sensitivity"]["all_blank"] == (goods is None)
    assert result["turnover"]["amount"] is None


def test_unresolved_and_explicit_zero():
    assert labels(687, [100, None, None, 0, 0, 0, None])["reconciled"]["amount"] is None
    zero = labels(687, [1, 0, 0, 0, 0, 0, 0])["strict"]
    assert zero["amount"] == 0 and zero["residual"] == -1
    assert not zero["all_blank"]
    assert (
        labels(699, [1, 90, None, 10, None, -10, 0, 0, 0])["reconciled"]["amount"]
        == 100
    )


@pytest.mark.parametrize("status", ["parse_failure", "undisclosed"])
def test_invalid_is_never_zero(status):
    cells = [
        {
            "row": i,
            "cell_id": str(i),
            "amount": None,
            "status": "blank" if i == 2 else status,
        }
        for i in [2, 3]
    ]
    assert all(c["amount"] is None for c in candidates(687, cells))
