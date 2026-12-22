"""Write synthetic fact tables for exercising the CLI without external data."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def synthetic_facts(cc):
    facts = []
    for i in range(35):
        for year in range(2021, 2025):
            for concept, value in [
                ("assets", 100 + i),
                ("equity", i),
                ("sales", 2 * i + year - 2021),
            ]:
                facts.append(
                    {
                        "firm_id": f"{cc}:{i:08d}",
                        "period_end": f"{year}-12-31",
                        "period_role": "current",
                        "available_at": f"{year + 1}-03-01",
                        "concept": concept,
                        "amount": value,
                        "currency": "EUR" if cc == "SK" else "CZK",
                        "status": "observed",
                        "statement": {
                            "assets": "assets",
                            "equity": "funding",
                            "sales": "income",
                        }[concept],
                        "fact_id": f"{cc}{i}{concept}{year}",
                    }
                )
    return facts


if __name__ == "__main__":
    out = Path("artifacts/synthetic")
    out.mkdir(exist_ok=True, parents=True)
    for country in ("SK", "CZ"):
        pq.write_table(
            pa.Table.from_pylist(synthetic_facts(country)), out / f"{country}.parquet"
        )
