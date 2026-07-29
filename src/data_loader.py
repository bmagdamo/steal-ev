"""Statcast pulls, cached per season.

a season's statcast download takes about 10 minutes and already contains everything
the three separate analyses need, so one run writes three caches: the steal events,
the deduplicated game states used to fit win expectancy, and the
full set of steal opportunities used to model who chose to run. caching per
season rather than per year means adding a season doesn't refetch the
ones already on disk.
"""

import hashlib
import io
from pathlib import Path

import pandas as pd
import pybaseball as pb
import requests

from src.events import PICKOFF_CAUGHT_STEALING, STEAL_EVENTS
from src.statsapi import fetch_steal_plays

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

DEFAULT_YEARS = (2023, 2024)

LEAD_DISTANCE_URL = (
    "https://baseballsavant.mlb.com/leaderboard/basestealing-run-value"
    "?season_start={year}&season_end={year}&csv=true"
)
LEAD_COLUMNS = ("r_primary_lead", "r_secondary_lead", "r_sec_minus_prim_lead")

SEASON_START = "03-15"
SEASON_END = "10-15"

_STATE_COLUMNS = [
    "game_pk",
    "game_date",
    "inning",
    "inning_topbot",
    "outs_when_up",
    "on_1b",
    "on_2b",
    "on_3b",
    # Home/away rather than batting/fielding: the final score decides the game
    # and this choice lets it be recovered by grouping on game_pk
    "home_score",
    "away_score",
    "post_home_score",
    "post_away_score",
    "home_team",
    "away_team",
]

_PITCH_COLUMNS = [
    *_STATE_COLUMNS,
    "at_bat_number",
    "pitch_number",
    "balls",
    "strikes",
    "events",
    "pitcher",
    "fielder_2",
    "batter",
    "p_throws",
    "stand",
    "pitch_type",
]


def _path(name: str, year: int) -> Path:
    return DATA_DIR / f"{name}_{year}.parquet"


def _dedupe_states(df: pd.DataFrame) -> pd.DataFrame:
    """One row per distinct game state, not per pitch.

    every pitch of a plate appearance shares a base/out/score state, so keeping
    all of them would weight win expectancy toawrd long at bats.
    """
    keys = [
        "game_pk",
        "inning",
        "inning_topbot",
        "outs_when_up",
        "on_1b",
        "on_2b",
        "on_3b",
        "home_score",
        "away_score",
    ]
    available = [col for col in _STATE_COLUMNS if col in df.columns]
    return df[available].drop_duplicates(subset=[k for k in keys if k in df.columns])


def _ensure_season(year: int, force_refresh: bool = False) -> None:
    targets = {
        name: _path(name, year)
        for name in ("pitch_context", "game_states", "steal_opportunities")
    }
    if all(path.exists() for path in targets.values()) and not force_refresh:
        return

    print(f"Downloading {year} Statcast data (first run only, ~10 min per season)...")
    raw = pb.statcast(
        start_dt=f"{year}-{SEASON_START}", end_dt=f"{year}-{SEASON_END}", verbose=True
    )
    raw = raw.assign(season=year)

    on_base = raw[raw[["on_1b", "on_2b", "on_3b"]].notna().any(axis=1)]
    available = [col for col in _PITCH_COLUMNS if col in on_base.columns]
    on_base[[*available, "season"]].to_parquet(targets["pitch_context"], index=False)

    states = _dedupe_states(raw).assign(season=year)
    states.to_parquet(targets["game_states"], index=False)

    # a clean steal-of-2nd chance defined as a runner on 1st with 2nd open. Excluding
    # occupied 2nd keeps the decision comparable across rows since a runner
    # ahead changes both the payoff and whether the runner is free to go
    chances = raw[raw["on_1b"].notna() & raw["on_2b"].isna()]
    available = [col for col in _PITCH_COLUMNS if col in chances.columns]
    chances[[*available, "season"]].to_parquet(
        targets["steal_opportunities"], index=False
    )

    print(
        f"  {len(on_base):,} pitches with a runner on, {len(states):,} game states, "
        f"{len(chances):,} steal-of-2nd opportunities in {year}"
    )


def _load(name: str, years: tuple[int, ...], force_refresh: bool) -> pd.DataFrame:
    for year in years:
        _ensure_season(year, force_refresh)
    frames = [pd.read_parquet(_path(name, year)) for year in years]
    return pd.concat(frames, ignore_index=True)


def _steal_plays(year: int, force_refresh: bool) -> pd.DataFrame:
    path = _path("steal_plays", year)
    if path.exists() and not force_refresh:
        return pd.read_parquet(path)

    game_pks = pd.read_parquet(_path("game_states", year))["game_pk"].unique()
    print(f"Fetching {year} play-by-play for {len(game_pks):,} games...")
    plays = fetch_steal_plays(game_pks)
    plays.to_parquet(path, index=False)
    return plays


def fetch_steal_events(
    years: tuple[int, ...] = DEFAULT_YEARS,
    force_refresh: bool = False,
    include_pickoff_caught_stealing: bool = True,
) -> pd.DataFrame:
    """Steal attempts in the correct pipeline format.

    The outcome and the runner come from StatsAPI, which is the only source that
    records them; everything elsecomes from the pitch the runner left after. 
    """
    keep = STEAL_EVENTS | (
        PICKOFF_CAUGHT_STEALING if include_pickoff_caught_stealing else frozenset()
    )
    frames = []
    for year in years:
        _ensure_season(year, force_refresh)
        plays = _steal_plays(year, force_refresh)
        plays = plays[plays["events"].isin(keep)]
        context = pd.read_parquet(_path("pitch_context", year))

        merged = plays.merge(
            context.drop(columns=["events", "balls", "strikes", "outs_when_up"]),
            left_on=["game_pk", "at_bat_number", "anchor_pitch_number"],
            right_on=["game_pk", "at_bat_number", "pitch_number"],
            how="inner",
        )
        frames.append(merged)

    combined = pd.concat(frames, ignore_index=True)
    if combined.empty:
        raise ValueError(
            "No steal attempts survived the join to Statcast pitch context. "
            "Check that the pitch_context caches cover the same seasons."
        )
    return combined


def fetch_game_states(
    years: tuple[int, ...] = DEFAULT_YEARS, force_refresh: bool = False
) -> pd.DataFrame:
    return _load("game_states", years, force_refresh)


def fetch_steal_opportunities(
    years: tuple[int, ...] = DEFAULT_YEARS, force_refresh: bool = False
) -> pd.DataFrame:
    return _load("steal_opportunities", years, force_refresh)


def _leaderboard(
    name: str, fetch, years: tuple[int, ...], force_refresh: bool
) -> pd.DataFrame:
    frames = []
    for year in years:
        path = _path(name, year)
        if path.exists() and not force_refresh:
            frames.append(pd.read_parquet(path))
            continue
        df = fetch(year).assign(season=year)
        df.to_parquet(path, index=False)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def fetch_sprint_speed(
    years: tuple[int, ...] = DEFAULT_YEARS, force_refresh: bool = False
) -> pd.DataFrame:
    return _leaderboard("sprint_speed", pb.statcast_sprint_speed, years, force_refresh)


def _lead_distance(year: int) -> pd.DataFrame:
    """Primary and secondary lead in feet, per runner from Savant.

    The season is selected by `season_start`/`season_end` only. `year`,
    `season`, `start_year` and the rest are accepted and silently ignored
    """
    response = requests.get(
        LEAD_DISTANCE_URL.format(year=year),
        timeout=120,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    response.raise_for_status()
    frame = pd.read_csv(io.StringIO(response.text))
    missing = set(LEAD_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Lead distance leaderboard is missing {sorted(missing)}")
    if not (frame["start_year"] == year).all():
        raise ValueError(
            f"Asked for {year} but the leaderboard returned "
            f"{sorted(frame['start_year'].unique())}"
        )
    return frame[["player_id", *LEAD_COLUMNS]]


def fetch_lead_distance(
    years: tuple[int, ...] = DEFAULT_YEARS, force_refresh: bool = False
) -> pd.DataFrame:
    return _leaderboard("lead_distance", _lead_distance, years, force_refresh)


def fetch_catcher_poptime(
    years: tuple[int, ...] = DEFAULT_YEARS, force_refresh: bool = False
) -> pd.DataFrame:
    return _leaderboard(
        "catcher_poptime",
        lambda year: pb.statcast_catcher_poptime(year, min_2b_att=5),
        years,
        force_refresh,
    )


def fetch_player_names(player_ids, force_refresh: bool = False) -> pd.DataFrame:
    ids = sorted({int(pid) for pid in player_ids if pd.notna(pid)})
    # Keyed on the id set. a cache keyed only by name goes stale the moment the
    # event sample changes.
    digest = hashlib.sha1(",".join(map(str, ids)).encode()).hexdigest()[:12]
    cache = DATA_DIR / f"player_names_{digest}.parquet"
    if cache.exists() and not force_refresh:
        return pd.read_parquet(cache)

    result = pb.playerid_reverse_lookup(ids, key_type="mlbam")
    result.to_parquet(cache, index=False)
    return result
