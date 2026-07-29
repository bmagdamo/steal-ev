import hashlib
import pickle
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.analysis import (
    add_decision_quality,
    runner_leaderboard,
    summary,
    team_leaderboard,
)
from src.data_loader import (
    DATA_DIR,
    fetch_catcher_poptime,
    fetch_game_states,
    fetch_lead_distance,
    fetch_player_names,
    fetch_sprint_speed,
    fetch_steal_events,
    fetch_steal_opportunities,
)
from src.features import (
    add_context,
    add_lead_distance,
    add_pop_time,
    add_sprint_speed,
    build_features,
)
from src.model import train
from src.selection import analyze_selection, sensitivity_table
from src.win_expectancy import WinExpectancy, add_we_columns


@dataclass
class Results:
    span: str
    min_attempts: int
    stats: dict
    report: dict
    we_metrics: dict
    selection_metrics: dict | None
    modeled: pd.DataFrame
    analyzed: pd.DataFrame
    runners: pd.DataFrame
    teams: pd.DataFrame
    player_names: pd.DataFrame | None
    sensitivity: pd.DataFrame | None


def _cache_path(key: tuple) -> Path:
    digest = hashlib.sha1(repr(key).encode()).hexdigest()[:12]
    return DATA_DIR / f"results_{digest}.pkl"


def _selection(
    years: tuple[int, ...],
    analyzed: pd.DataFrame,
    steal_events: pd.DataFrame,
    sprint_speed: pd.DataFrame,
    catcher_poptime: pd.DataFrame,
    lead_distance: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    opportunities = add_context(fetch_steal_opportunities(years))
    opportunities["runner_id"] = opportunities["on_1b"].astype("Int64")
    opportunities = add_sprint_speed(opportunities, sprint_speed)
    opportunities = add_pop_time(opportunities, catcher_poptime)
    opportunities = add_lead_distance(opportunities, lead_distance)

    selection, metrics = analyze_selection(opportunities, steal_events)
    print(f"  {len(selection):,} steal-of-2nd opportunities")
    print(f"  Attempt rate: {selection['attempted'].mean():.2%}")
    print(f"  Propensity model AUC: {metrics['auc']:.3f}\n")

    analyzed = analyzed.merge(
        selection.groupby("runner_id")["propensity"].mean().rename("propensity"),
        on="runner_id",
        how="left",
    )
    return analyzed, sensitivity_table(analyzed), metrics


def _fit(
    years: tuple[int, ...], bootstrap: int, min_attempts: int, skip_selection: bool
) -> Results:
    span = f"{years[0]}-{years[-1]}"

    print("Loading data...")
    steal_events = fetch_steal_events(years)
    sprint_speed = fetch_sprint_speed(years)
    catcher_poptime = fetch_catcher_poptime(years)
    lead_distance = fetch_lead_distance(years)
    print(f"  {len(steal_events):,} steal events across {span}\n")

    print("Building features...")
    df = build_features(steal_events, sprint_speed, catcher_poptime, lead_distance)
    print(f"  {len(df):,} attempts with complete features")
    print(f"  Overall success rate: {df['success'].mean():.1%}\n")

    print("Fitting win expectancy...")
    win_expectancy = WinExpectancy().fit(fetch_game_states(years))
    df = add_we_columns(df, win_expectancy)

    print("Training and validating...")
    modeled, report = train(df, n_boot=bootstrap)

    print("Computing decision quality...")
    analyzed = add_decision_quality(modeled)

    try:
        player_names = fetch_player_names(analyzed["runner_id"].dropna().unique())
    except Exception as exc:
        print(f"  (Player name lookup failed, falling back to ids: {exc})\n")
        player_names = None

    sensitivity, selection_metrics = None, None
    if not skip_selection:
        print("Modelling who chose to run...")
        analyzed, sensitivity, selection_metrics = _selection(
            years, analyzed, steal_events, sprint_speed, catcher_poptime, lead_distance
        )

    return Results(
        span=span,
        min_attempts=min_attempts,
        stats=summary(analyzed),
        report=report,
        we_metrics=win_expectancy.metrics,
        selection_metrics=selection_metrics,
        modeled=modeled,
        analyzed=analyzed,
        runners=runner_leaderboard(
            analyzed, player_names=player_names, min_attempts=min_attempts
        ),
        teams=team_leaderboard(analyzed),
        player_names=player_names,
        sensitivity=sensitivity,
    )


def run(
    years: tuple[int, ...],
    bootstrap: int,
    min_attempts: int,
    skip_selection: bool,
    refit: bool = False,
) -> Results:
    path = _cache_path((years, bootstrap, min_attempts, skip_selection))
    if path.exists() and not refit:
        try:
            results = pickle.loads(path.read_bytes())
            print(f"Loaded {path.name}; --refit to run it again.\n")
            return results
        except Exception as exc:
            print(f"Ignoring unreadable cache {path.name}: {exc}\n")

    results = _fit(years, bootstrap, min_attempts, skip_selection)
    path.write_bytes(pickle.dumps(results))
    return results
