"""CLI entry point for firmetry."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

EXIT_OK = 0
EXIT_RUNTIME = 1
EXIT_VALIDATION = 2


def _cmd_replay(args: argparse.Namespace) -> int:
    from firmetry.replay import replay

    input_dir = Path(args.input)
    out = Path(args.out)
    return replay(input_dir, out)


def _cmd_sk_fetch(args: argparse.Namespace) -> int:
    from firmetry.registry import fetch

    out = Path(args.out)
    result = fetch(
        out,
        since=args.since,
        max_entities=args.max_entities,
        max_requests=args.max_requests,
    )
    print(f"complete={result['complete']} out={out}")
    return EXIT_OK


def _cmd_sk_audit(args: argparse.Namespace) -> int:
    from firmetry.sk_audit import audit

    return audit(args.input, args.out)


def _cmd_sk_sample(args: argparse.Namespace) -> int:
    from firmetry.sk_sample import sample

    return sample(args.frame, args.out, seed=args.seed, per_stratum=args.per_stratum)


def _cmd_sk_resolve(args: argparse.Namespace) -> int:
    from firmetry.sk_resolve import resolve

    return resolve(
        args.sample,
        args.cache,
        args.index,
        args.max_requests,
        since=args.since,
        rps=args.rps,
    )


def _cmd_sk_collect(args: argparse.Namespace) -> int:
    from firmetry.sk_collect import collect

    return collect(
        args.sample,
        args.index,
        args.from_year,
        args.to_year,
        args.max_requests,
        args.out,
        rps=args.rps,
        previous_sample=args.previous_sample,
        previous_index=args.previous_index,
    )


def _cmd_sk_discover(args: argparse.Namespace) -> int:
    from firmetry.sk_discover import discover

    return discover(args.input, args.sample, args.out)


def _cmd_sk_coverage(args: argparse.Namespace) -> int:
    from firmetry.sk_pilot import coverage

    return coverage(args.input, args.sample, args.year, args.out)


def _cmd_normalize(args: argparse.Namespace) -> int:
    from firmetry.normalize import normalize

    input_dir = Path(args.input)
    out = Path(args.out)
    return normalize(input_dir, out)


def _cmd_cz_import(args: argparse.Namespace) -> int:
    from firmetry.czech import import_cz

    input_path = Path(args.input)
    out = Path(args.out)
    sample = args.sample
    return import_cz(input_path, out, sample=sample)


def _cmd_benchmark(args: argparse.Namespace) -> int:
    import pyarrow.parquet as pq

    from firmetry.benchmark import run_benchmark
    from firmetry.dataset import build_examples, write_manifests

    facts_path = Path(args.input)
    out = Path(args.out)
    task = args.task
    tiny = args.tiny
    table = pq.read_table(facts_path)
    facts = table.to_pylist()

    examples, exclusions = build_examples(facts, task)
    write_manifests(out, examples, exclusions)
    summary = run_benchmark(examples, out, seed=args.seed, tiny=tiny)
    if any("error" in method for method in summary["methods"].values()):
        print(f"Some methods failed. See {out / 'scorecard.md'}", file=sys.stderr)
        return EXIT_RUNTIME

    print(
        f"task={task} examples={len(examples)} exclusions={len(exclusions)} out={out}"
    )
    return EXIT_OK


def _cmd_transfer(args):
    import pyarrow.parquet as pq

    from .dataset import build_examples, write_manifests
    from .transfer import run_transfer

    cohorts = []
    for country, path in [("SK", args.sk), ("CZ", args.cz)]:
        facts = pq.read_table(path).to_pylist()
        examples, exclusions = build_examples(facts, "R")
        write_manifests(args.out / country, examples, exclusions)
        cohorts.append(examples)
        if country == "SK":
            histories, excluded = build_examples(facts, "F")
            forecasts = [e for e in histories if e["split"] == "train"]
            write_manifests(args.out / "SK-forecast", forecasts, excluded)
    report = run_transfer(*cohorts, args.out, tiny=args.tiny, forecasts=forecasts)
    print(report["decision"])
    return EXIT_OK


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="firmetry",
        description="Firmetry — probabilistic model of private companies from annual accounts.",
    )
    sub = parser.add_subparsers(dest="command")

    # replay
    p_replay = sub.add_parser("replay", help="Replay a filing bundle offline.")
    p_replay.add_argument("--input", required=True, help="Input fixture directory.")
    p_replay.add_argument("--out", required=True, help="Output artifacts directory.")
    p_replay.set_defaults(func=_cmd_replay)

    # sk fetch
    p_sk = sub.add_parser("sk", help="Slovak registry operations.")
    sk_sub = p_sk.add_subparsers(dest="sk_command")

    p_fetch = sk_sub.add_parser("fetch", help="Fetch Slovak filings.")
    p_fetch.add_argument("--since", required=True, help="Start date (YYYY-MM-DD).")
    p_fetch.add_argument(
        "--max-entities", required=True, type=int, help="Max entities."
    )
    p_fetch.add_argument(
        "--max-requests", required=True, type=int, help="Max HTTP requests."
    )
    p_fetch.add_argument("--out", required=True, help="Output directory.")
    p_fetch.set_defaults(func=_cmd_sk_fetch)

    p_audit = sk_sub.add_parser(
        "audit", help="Audit a local Slovak registry cache offline."
    )
    p_audit.add_argument(
        "--input", type=Path, required=True, help="Registry cache directory."
    )
    p_audit.add_argument(
        "--out", type=Path, required=True, help="Audit output directory."
    )
    p_audit.set_defaults(func=_cmd_sk_audit)

    p_sample = sk_sub.add_parser("sample", help="Freeze a stratified Slovak sample.")
    p_sample.add_argument(
        "--frame", type=Path, required=True, help="Reviewed eligible firms CSV."
    )
    p_sample.add_argument("--seed", type=int, required=True)
    p_sample.add_argument("--per-stratum", type=int, required=True)
    p_sample.add_argument("--out", type=Path, required=True)
    p_sample.set_defaults(func=_cmd_sk_sample)

    p_resolve = sk_sub.add_parser(
        "resolve", help="Resolve drawn IČOs to RÚZ entity IDs (D01)."
    )
    p_resolve.add_argument(
        "--sample", type=Path, required=True, help="Frozen draw directory."
    )
    p_resolve.add_argument(
        "--cache", type=Path, required=True, help="Registry fetch cache directory."
    )
    p_resolve.add_argument(
        "--index", type=Path, required=True, help="Output ico,entity_id CSV."
    )
    p_resolve.add_argument(
        "--max-requests", type=int, required=True, help="Request budget for this run."
    )
    p_resolve.add_argument(
        "--since", default="2000-01-01", help="Search change date (YYYY-MM-DD)."
    )
    p_resolve.add_argument(
        "--rps", type=float, default=1.0, help="Requests per second."
    )
    p_resolve.set_defaults(func=_cmd_sk_resolve)

    p_collect = sk_sub.add_parser(
        "collect", help="Collect filings for a frozen draw (D01)."
    )
    p_collect.add_argument(
        "--sample", type=Path, required=True, help="Frozen sample directory."
    )
    p_collect.add_argument(
        "--index", type=Path, required=True, help="IČO-to-entity index CSV."
    )
    p_collect.add_argument(
        "--from-year", type=int, required=True, help="First fiscal year."
    )
    p_collect.add_argument(
        "--to-year", type=int, required=True, help="Last fiscal year."
    )
    p_collect.add_argument(
        "--max-requests", type=int, required=True, help="Request budget for this run."
    )
    p_collect.add_argument(
        "--rps", type=float, default=1.0, help="Requests per second."
    )
    p_collect.add_argument(
        "--previous-sample",
        type=Path,
        default=None,
        help="Frozen draw the cached run used, for superset extension.",
    )
    p_collect.add_argument(
        "--previous-index",
        type=Path,
        default=None,
        help="Entity index the cached run used, for superset extension.",
    )
    p_collect.add_argument("--out", type=Path, required=True)
    p_collect.set_defaults(func=_cmd_sk_collect)

    discovery = sk_sub.add_parser(
        "discover", help="Profile Slovak statement cells offline (D02)."
    )
    discovery.add_argument("--input", type=Path, required=True)
    population = discovery.add_mutually_exclusive_group(required=True)
    population.add_argument("--sample", type=Path)
    population.add_argument(
        "--all-cached",
        action="store_true",
        help="Unreviewed 2019–2025 cache diagnostic.",
    )
    discovery.add_argument("--out", type=Path, required=True)
    discovery.set_defaults(func=_cmd_sk_discover)

    p_coverage = sk_sub.add_parser(
        "coverage", help="Measure current sales coverage offline."
    )
    p_coverage.add_argument(
        "--input", type=Path, required=True, help="Registry cache directory."
    )
    population = p_coverage.add_mutually_exclusive_group(required=True)
    population.add_argument("--sample", type=Path, help="Frozen sample directory.")
    population.add_argument(
        "--all-cached", action="store_true", help="Inspect unreviewed cached firms."
    )
    p_coverage.add_argument(
        "--year",
        type=int,
        action="append",
        required=True,
        help="Repeat for each fiscal year.",
    )
    p_coverage.add_argument("--out", type=Path, required=True)
    p_coverage.set_defaults(func=_cmd_sk_coverage)

    p_norm = sub.add_parser("normalize", help="Normalize fetched data.")
    p_norm.add_argument("--input", required=True, help="Input directory.")
    p_norm.add_argument("--out", required=True, help="Output directory.")
    p_norm.set_defaults(func=_cmd_normalize)

    # cz import
    p_cz = sub.add_parser("cz", help="Czech import operations.")
    p_cz = p_cz.add_subparsers(required=True).add_parser("import")
    p_cz.add_argument("--input", required=True, help="Input path.")
    p_cz.add_argument("--out", required=True, help="Output directory.")
    p_cz.add_argument("--sample", type=Path, help="Sample CSV.")
    p_cz.set_defaults(func=_cmd_cz_import)

    # benchmark
    p_bm = sub.add_parser("benchmark", help="Run benchmark evaluation.")
    p_bm.add_argument("--input", required=True, help="Path to facts.parquet.")
    p_bm.add_argument(
        "--task", required=True, choices=["R", "F"], help="R=reconstruct, F=forecast."
    )
    p_bm.add_argument("--out", required=True, help="Output directory.")
    p_bm.add_argument("--tiny", action="store_true", help="Tiny synthetic smoke test.")
    p_bm.add_argument("--seed", type=int, default=17)
    transfer = sub.add_parser("transfer", help="Compare R coarse training budgets.")
    for key in ("--sk", "--cz", "--out"):
        transfer.add_argument(key, type=Path, required=True)
    transfer.add_argument("--tiny", action="store_true")
    transfer.set_defaults(func=_cmd_transfer)
    p_bm.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return EXIT_OK

    # Handle sk subcommand dispatch
    if args.command == "sk" and not hasattr(args, "func"):
        parser.parse_args(["sk", "--help"])
        return EXIT_OK

    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return EXIT_OK

    try:
        return func(args)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return EXIT_RUNTIME
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return EXIT_VALIDATION
    except (OSError, ImportError, RuntimeError, KeyError) as exc:
        print(f"unexpected error: {exc}", file=sys.stderr)
        return EXIT_RUNTIME


if __name__ == "__main__":
    sys.exit(main())
