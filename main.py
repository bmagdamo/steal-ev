import argparse

import pandas as pd

from src.analysis import MIN_ATTEMPTS
from src.content import build_page
from src.dashboard import create_app
from src.data_loader import DEFAULT_YEARS
from src.pipeline import Results, run

REPORTED_METRICS = [
    "brier",
    "brier_skill",
    "auc",
    "ece",
    "calibration_slope",
    "reliability",
    "resolution",
]

RUNNER_COLUMNS = [
    "player_name",
    "attempts",
    "actual_sb_pct",
    "ev_per_attempt_shrunk",
    "ev_per_attempt_low",
    "ev_per_attempt_high",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=list(DEFAULT_YEARS),
        help="Seasons to analyze",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=100,
        help="Bootstrap replicates for per-attempt uncertainty",
    )
    parser.add_argument(
        "--min-attempts",
        type=int,
        default=MIN_ATTEMPTS,
        help="Minimum attempts a runner needs before appearing on the leaderboard",
    )
    parser.add_argument(
        "--skip-selection",
        action="store_true",
        help="Skip propensity model",
    )
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Ignore the cached fit and run it again",
    )
    parser.add_argument("--port", type=int, default=8050, help="Port to serve on")
    return parser.parse_args()


def print_table(df: pd.DataFrame, columns: list[str], rows: int = 5) -> None:
    print(df[columns].head(rows).to_string(index=False), "\n")


def print_report(results: Results) -> None:
    report, stats = results.report, results.stats

    we = results.we_metrics
    print(
        f"Win expectancy — held-out Brier: {we['brier']:.4f}"
        f"  skill: {we['brier_skill']:+.3f}"
        f"  calibration slope: {we['calibration_slope']:.3f}"
    )
    if we["brier_skill"] <= 0:
        print(
            "  Warning: the win-expectancy model is no better than the base rate,\n"
            "  so every WPA figure below is noise. Check the game-state cache."
        )

    print(f"{report['n_samples']:,} attempts, base rate {report['baseline_rate']:.1%}")
    print(f"Selected: {report['primary']}\n")
    print(
        report["comparison"][["model", "split", *REPORTED_METRICS]].to_string(
            index=False
        )
    )
    margin = report["primary_vs_runner_up"]
    print(
        f"\n  {report['primary']} vs {report['runner_up']} — Brier difference "
        f"{margin['brier_diff']:+.5f} "
        f"(95% CI {margin['ci_low']:+.5f} to {margin['ci_high']:+.5f})"
    )
    if margin["ci_low"] < 0 < margin["ci_high"]:
        print("  The interval spans zero: the two are not distinguishable here.")

    print(f"  Mean break-even (runs):          {stats['mean_breakeven']:.1%}")
    print(f"  Attempts above break-even:       {stats['pct_good_decisions']:.1%}")
    print(f"  Total decision EV ({results.span}):      {stats['total_ev']:+.1f} runs")
    if "total_wpa" in stats:
        print(
            f"  Attempts above break-even (wins):{stats['pct_good_decisions_we']:.1%}"
        )
        print(f"  Total decision WPA:              {stats['total_wpa']:+.3f} wins")
    if "pct_ambiguous" in stats:
        print(
            f"  Confidently +EV:                 {stats['pct_confidently_positive']:.1%}"
        )
        print(f"  Too close to call:               {stats['pct_ambiguous']:.1%}")
    print()

    print("Best decision-makers (shrunk EV per attempt):")
    print_table(results.runners, RUNNER_COLUMNS)
    print("Worst decision-makers:")
    print_table(results.runners.tail(5).iloc[::-1], RUNNER_COLUMNS)
    print("Teams by decision EV:")
    print_table(results.teams, ["batting_team", "season", "attempts", "total_ev"])

    if results.sensitivity is not None:
        print("If runners go partly on information the model cannot see:")
        print(results.sensitivity.to_string(index=False), "\n")


def main() -> None:
    args = parse_args()
    results = run(
        years=tuple(args.years),
        bootstrap=args.bootstrap,
        min_attempts=args.min_attempts,
        skip_selection=args.skip_selection,
        refit=args.refit,
    )
    print_report(results)

    print("Building dashboard...")
    app = create_app(build_page(results))
    print(f"Serving on http://127.0.0.1:{args.port}\n")
    app.run(port=args.port)


if __name__ == "__main__":
    main()
