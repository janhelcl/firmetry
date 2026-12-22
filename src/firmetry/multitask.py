import random


def sample_tasks(examples: list[dict], rng: random.Random) -> list[dict]:
    """Generate mixed training tasks from examples for one epoch."""
    out: list[dict] = []
    pools = {name: [] for name in ("R", "F", "random", "history")}
    for ex in examples:
        pools[ex["task"]].append(ex)
        candidates = [
            t
            for t in ex["tokens"]
            if t[4] == "observed"
            and t[5] is not None
            and not (t[0] == "assets" and t[2] == 0)
        ]
        if candidates:
            pools["random"].append((ex, candidates))
        historical = [
            t for t in candidates if t[2] < 0 or t[1] not in ("assets", "balance_sheet")
        ]
        if historical:
            pools["history"].append((ex, historical))
    weights = [
        w if pools[k] else 0 for k, w in zip(pools, [40, 25, 20, 15], strict=True)
    ]
    for task in rng.choices(list(pools), weights=weights, k=len(examples)):
        if task in ("R", "F"):
            out.append(rng.choice(pools[task]))
            continue
        ex, eligible = rng.choice(pools[task])
        tokens = ex["tokens"]
        if task == "random":
            n_mask = max(1, round(len(eligible) * rng.uniform(0.15, 0.35)))
            masked = rng.sample(eligible, n_mask)
        else:
            t = rng.choice(eligible)
            index = 2 if t[2] < 0 and rng.random() < 0.5 else 1
            if index == 1 and t[1] in ("assets", "balance_sheet"):
                index = 2
            masked = [v for v in tokens if v[index] == t[index]]
        t = rng.choice([v for v in masked if v[5] is not None and v[4] == "observed"])
        masked_set = {id(v) for v in masked}
        aliases = {
            "sales",
            "goods_sales",
            "product_sales",
            "service_sales",
            "net_turnover_sk",
            "product_service_sales",
        }
        years = {v[2] for v in masked if v[0] in aliases}
        new_tokens = [
            v
            for v in tokens
            if id(v) not in masked_set and not (v[2] in years and v[0] in aliases)
        ]
        query = [t[0], t[1], t[2], t[3], "hidden", None]
        out.append(
            ex | {"task": task, "tokens": new_tokens, "query": query, "target": t[5]}
        )
    return out
