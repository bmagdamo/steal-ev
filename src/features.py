import numpy as np
import pandas as pd

from src.encoders import add_identity_encodings
from src.run_expectancy import add_re_columns, base_state_from_runners

# Savant's column names, mapped to the project's. Lead distance is the closest
# stand in for the "jump" MLB's model uses.
LEAD_COLUMNS = {
    "r_primary_lead": "runner_primary_lead",
    "r_secondary_lead": "runner_secondary_lead",
    "r_sec_minus_prim_lead": "runner_lead_gain",
}

MODEL_FEATURES = [
    "runner_primary_lead",
    "runner_secondary_lead",
    "runner_lead_gain",
    "runner_lead_missing",
    "runner_sprint_speed",
    "runner_sprint_speed_missing",
    "catcher_pop_time",
    "catcher_pop_time_missing",
    "runner_rate",
    "runner_prior_n",
    "catcher_rate",
    "catcher_prior_n",
    "pitcher_rate",
    "pitcher_prior_n",
    "pitcher_lhp",
    "batter_lhb",
    "outs_when_up",
    "inning",
    "score_diff_clipped",
    "late_innings",
    "steal_base",
    "balls",
    "strikes",
]

# create encodings for everything Statcast's public leaderboards do
# not expose
IDENTITY_SPECS = {
    "runner_": ["runner_id"],
    "catcher_": ["fielder_2"],
    "pitcher_": ["pitcher"],
}

SCORE_DIFF_CLIP = 5
LATE_INNING = 7


def _score_diff(df: pd.DataFrame) -> pd.Series:
    if "bat_score" in df.columns and "fld_score" in df.columns:
        return df["bat_score"] - df["fld_score"]
    return pd.Series(
        np.where(
            df["inning_topbot"] == "Top",
            df["away_score"] - df["home_score"],
            df["home_score"] - df["away_score"],
        ),
        index=df.index,
    )

_POP_TIME_COLUMN = "pop_2b_sba"
_CATCHER_ID_COLUMNS = ("entity_id", "player_id", "fielder_2", "catcher_id")


def _catcher_id_col(catcher_poptime: pd.DataFrame) -> str:
    column = next(
        (col for col in _CATCHER_ID_COLUMNS if col in catcher_poptime.columns), None
    )
    if column is None:
        raise ValueError(
            "No catcher id column in the pop time leaderboard; "
            f"got {list(catcher_poptime.columns)}"
        )
    return column


def _impute_median(df: pd.DataFrame, col: str) -> None:
    missing = df[col].isna()
    if missing.all():
        raise ValueError(f"'{col}' is entirely missing — the leaderboard join failed")
    df[f"{col}_missing"] = missing.astype(int)
    df[col] = df[col].fillna(df[col].median())


def label_steal_events(df: pd.DataFrame) -> pd.DataFrame:
    """Outcome, destination, and the identity of the runner who went."""
    df = df.copy()
    df["success"] = df["events"].str.startswith("stolen_base").astype(int)
    df["steal_base"] = (
        df["events"]
        .str.extract(r"_(2b|3b|home)$")[0]
        .map({"2b": 2, "3b": 3, "home": 4})
    )
    df["runner_id"] = np.select(
        [df["steal_base"] == 2, df["steal_base"] == 3],
        [df["on_1b"], df["on_2b"]],
        default=df["on_3b"],
    )
    df = df.dropna(subset=["runner_id", "steal_base"]).reset_index(drop=True)
    df["runner_id"] = df["runner_id"].astype("Int64")
    df["steal_base"] = df["steal_base"].astype(int)
    return df


def add_context(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["base_state"] = base_state_from_runners(df)
    df["score_diff"] = _score_diff(df)
    df["score_diff_clipped"] = df["score_diff"].clip(-SCORE_DIFF_CLIP, SCORE_DIFF_CLIP)
    df["late_innings"] = (df["inning"] >= LATE_INNING).astype(int)
    df["pitcher_lhp"] = (df["p_throws"] == "L").astype(int)
    df["batter_lhb"] = (df["stand"] == "L").astype(int)
    return df


def add_sprint_speed(df: pd.DataFrame, sprint_speed: pd.DataFrame) -> pd.DataFrame:
    sprint_avg = (
        sprint_speed.groupby(["player_id", "season"])["sprint_speed"]
        .mean()
        .reset_index()
        .rename(
            columns={"player_id": "runner_id", "sprint_speed": "runner_sprint_speed"}
        )
    )
    df = df.merge(sprint_avg, on=["runner_id", "season"], how="left")
    _impute_median(df, "runner_sprint_speed")
    return df


def add_lead_distance(df: pd.DataFrame, lead_distance: pd.DataFrame) -> pd.DataFrame:
    leads = (
        lead_distance.groupby(["player_id", "season"])[list(LEAD_COLUMNS)]
        .mean()
        .reset_index()
        .rename(columns={"player_id": "runner_id", **LEAD_COLUMNS})
    )
    df = df.merge(leads, on=["runner_id", "season"], how="left")

    renamed = list(LEAD_COLUMNS.values())
    missing = df[renamed].isna().all(axis=1)
    if missing.all():
        raise ValueError("Lead distance is entirely missing — the join failed")
    df["runner_lead_missing"] = missing.astype(int)
    for column in renamed:
        df[column] = df[column].fillna(df[column].median())
    return df


def add_pop_time(df: pd.DataFrame, catcher_poptime: pd.DataFrame) -> pd.DataFrame:
    if _POP_TIME_COLUMN not in catcher_poptime.columns:
        raise ValueError(
            f"No '{_POP_TIME_COLUMN}' column in the pop time leaderboard; "
            f"got {list(catcher_poptime.columns)}"
        )
    id_col = _catcher_id_col(catcher_poptime)
    pop_avg = (
        catcher_poptime.groupby([id_col, "season"])[_POP_TIME_COLUMN]
        .mean()
        .reset_index()
        .rename(columns={id_col: "fielder_2", _POP_TIME_COLUMN: "catcher_pop_time"})
    )
    df = df.merge(pop_avg, on=["fielder_2", "season"], how="left")
    _impute_median(df, "catcher_pop_time")
    return df


def build_features(
    steal_events: pd.DataFrame,
    sprint_speed: pd.DataFrame,
    catcher_poptime: pd.DataFrame,
    lead_distance: pd.DataFrame,
) -> pd.DataFrame:
    df = label_steal_events(steal_events)
    df = add_context(df)
    df = add_sprint_speed(df, sprint_speed)
    df = add_pop_time(df, catcher_poptime)
    df = add_lead_distance(df, lead_distance)
    df = add_identity_encodings(df, IDENTITY_SPECS)
    return add_re_columns(df)
