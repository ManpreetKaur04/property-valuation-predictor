"""Command-line entry point: ``pvp <stage>``."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from pvp import __version__
from pvp.config import CFG, PROJECT_ROOT


def _cmd_generate(args: argparse.Namespace) -> int:
    from dataclasses import replace

    from pvp.data import generate_raw

    cfg = replace(CFG.synth, seed=args.seed) if args.seed is not None else CFG.synth
    manifest = generate_raw.generate(cfg)
    print(
        f"Wrote {len(manifest['files'])} raw files: "
        f"{manifest['n_transactions']:,} transactions across "
        f"{manifest['n_zips']} zips ({manifest['quarters'][0]}-{manifest['quarters'][1]})."
    )
    return 0


def _cmd_clean(args: argparse.Namespace) -> int:
    from pvp.data import clean

    _, report = clean.run()
    print(f"{'step':<24}{'rows in':>10}{'rows out':>10}{'dropped':>10}")
    print("-" * 54)
    for step in report.steps:
        print(f"{step.step:<24}{step.rows_in:>10,}{step.rows_out:>10,}{step.dropped:>10,}")
    print(f"\nRetention: {report.retention:.2%}")
    if args.verbose:
        print("\nMissingness before -> after:")
        for col, before in sorted(report.missingness_before.items()):
            after = report.missingness_after.get(col, 0.0)
            print(f"  {col:<22}{before:>7.1%} -> {after:>6.1%}")
        print(
            "\nNote: missingness can *rise*. Sentinel codes such as -999 count as "
            "present in the raw file and as missing once identified - which is correct."
        )
    return 0


def _cmd_features(args: argparse.Namespace) -> int:
    from pvp.features import build

    df = build.run()
    print(
        f"Feature table: {len(df):,} zip-quarters x {len(build.FEATURE_COLUMNS)} features "
        f"({df['zip'].nunique()} zips, {df['quarter'].min()}-{df['quarter'].max()})."
    )
    print(f"Labelled rows: {int(df[build.TARGET_REGRESSION].notna().sum()):,}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from pvp.models import train

    report = train.run()
    val, drop = report["valuation"], report["pricedrop"]
    alpha_cv = val["cv_mean"]["alpha"]
    alpha_ho = val["holdout"]["alpha"]
    level_ho = val["holdout"]["level_market_known"]

    print("Valuation model - metro-relative alpha")
    print(
        f"  skill vs naive : {alpha_cv['skill_vs_naive']:+.1%} cv, "
        f"{alpha_ho['skill_vs_naive']:+.1%} holdout"
    )
    print(f"  MAE (log pts)  : {alpha_ho['mae_log']:.4f} vs ridge {alpha_ho['ridge_mae_log']:.4f}")
    print(f"  price MAPE given a correct market view: {level_ho['mape_ppsf']:.1%}")
    print(f"  flat-market MAPE: {val['holdout']['level_flat_market']['mape_ppsf']:.1%}")

    print(
        "\nPrice-drop model - P(real fall > "
        f"{drop['drop_threshold']:.0%} in {drop['horizon_quarters']}q)"
    )
    print(
        f"  ROC-AUC        : {drop['cv_mean']['roc_auc']:.3f} cv, "
        f"{drop['holdout']['roc_auc']:.3f} holdout"
    )
    print(
        f"  PR-AUC         : {drop['cv_mean']['pr_auc']:.3f} cv, "
        f"{drop['holdout']['pr_auc']:.3f} holdout"
    )
    print(f"  Brier          : {drop['holdout']['brier']:.3f}")
    print(
        f"  top-decile hit : {drop['holdout']['precision_top_decile']:.1%} "
        f"(base rate {drop['holdout']['base_rate']:.1%})"
    )
    print("\nArtefacts written to artifacts/.")
    return 0


def _cmd_all(args: argparse.Namespace) -> int:
    from pvp.pipeline import run_all

    run_all(regenerate=not args.keep_raw, verbose=True)
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    from pvp.models import predict as P

    bundle = P.load_bundle()
    rows = P.snapshot(bundle.features, args.quarter)
    scored = P.score(bundle, rows, args.scenario)
    if args.zip:
        scored = scored.loc[scored["zip"].isin(args.zip)]

    if args.json:
        print(scored.to_json(orient="records", indent=2))
        return 0

    sc = P.SCENARIOS_BY_KEY[args.scenario]
    print(f"Quarter {rows['quarter'].iloc[0]}  |  scenario: {sc.label}  |  {sc.note}")
    view = scored.head(args.limit)[
        [
            "zip",
            "neighborhood",
            "metro",
            "current_ppsf",
            "alpha_pct",
            "expected_return",
            "drop_probability",
            "risk_band",
        ]
    ]
    print(view.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    return 0


def _cmd_app(args: argparse.Namespace) -> int:
    app = PROJECT_ROOT / "app" / "streamlit_app.py"
    if not app.exists():
        print(f"Dashboard not found at {app}", file=sys.stderr)
        return 1
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app)])


def _cmd_report(args: argparse.Namespace) -> int:
    from pvp.config import METRICS

    path = Path(METRICS)
    if not path.exists():
        print("No metrics file. Run `pvp train` first.", file=sys.stderr)
        return 1
    print(json.dumps(json.loads(path.read_text()), indent=2)[: args.chars])
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pvp",
        description="Property Valuation & Price-Drop Predictor.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Typical first run:\n"
            "  pvp all           # generate -> clean -> features -> train\n"
            "  pvp app           # launch the Streamlit dashboard\n"
        ),
    )
    parser.add_argument("--version", action="version", version=f"pvp {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate", help="write the simulated messy raw records")
    p.add_argument("--seed", type=int, default=None, help="override the generator seed")
    p.set_defaults(func=_cmd_generate)

    p = sub.add_parser("clean", help="clean the raw records and write the audit report")
    p.add_argument("-v", "--verbose", action="store_true", help="show per-column missingness")
    p.set_defaults(func=_cmd_clean)

    p = sub.add_parser("features", help="build the zip x quarter feature panel")
    p.set_defaults(func=_cmd_features)

    p = sub.add_parser("train", help="train and validate both models")
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("all", help="run the whole pipeline")
    p.add_argument("--keep-raw", action="store_true", help="reuse existing raw files")
    p.set_defaults(func=_cmd_all)

    p = sub.add_parser("predict", help="score the latest quarter")
    p.add_argument(
        "--scenario",
        default="flat",
        choices=[s.key for s in _scenario_keys()],
        help="market view to condition on",
    )
    p.add_argument("--quarter", default=None, help="quarter to score (default: latest)")
    p.add_argument("--zip", nargs="*", default=None, help="restrict to these zips")
    p.add_argument("--limit", type=int, default=15, help="rows to display")
    p.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    p.set_defaults(func=_cmd_predict)

    p = sub.add_parser("app", help="launch the Streamlit dashboard")
    p.set_defaults(func=_cmd_app)

    p = sub.add_parser("report", help="print the saved metrics JSON")
    p.add_argument("--chars", type=int, default=100_000, help="truncate output")
    p.set_defaults(func=_cmd_report)
    return parser


def _scenario_keys():
    from pvp.models.predict import SCENARIOS

    return SCENARIOS


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
