"""Break-even thresholds in win probability instead of runs.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src.calibration import score_predictions
from src.run_expectancy import steal_transition

# Anything past this gets pooled
MAX_INNING = 12

# starting in 2020 every half inning in extras starts with a runner on second
AUTOMATIC_RUNNER_INNING = 10

STATE_FEATURES = [
    "inning",
    "is_bottom",
    "outs",
    "runner_1b",
    "runner_2b",
    "runner_3b",
    "home_lead",
]

_LEAD_CLIP = 10


def _occupied(series: pd.Series) -> pd.Series:
    return series.notna().astype(int)


def states_from_pitches(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "inning": df["inning"].clip(upper=MAX_INNING).astype(int),
            "is_bottom": (df["inning_topbot"] == "Bot").astype(int),
            "outs": df["outs_when_up"].astype(int),
            "runner_1b": _occupied(df["on_1b"]),
            "runner_2b": _occupied(df["on_2b"]),
            "runner_3b": _occupied(df["on_3b"]),
            "home_lead": (df["home_score"] - df["away_score"]).clip(
                -_LEAD_CLIP, _LEAD_CLIP
            ),
        },
        index=df.index,
    )


def game_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """Final score per game, from the running post-pitch scores."""
    finals = df.groupby("game_pk").agg(
        final_home=("post_home_score", "max"),
        final_away=("post_away_score", "max"),
    )
    # auspended and weather suspended games can end level. a tie says
    # nothing about which state favours who.
    return finals[finals["final_home"] != finals["final_away"]].assign(
        home_win=lambda f: (f["final_home"] > f["final_away"]).astype(int)
    )


def _base_state_strings(states: pd.DataFrame) -> list[str]:
    """The 3-char occupancy encoding run_expectancy speaks."""
    return (
        states["runner_1b"].astype(int).astype(str)
        + states["runner_2b"].astype(int).astype(str)
        + states["runner_3b"].astype(int).astype(str)
    ).tolist()


def _apply_state(
    states: pd.DataFrame, base_states: list[str], outs: np.ndarray
) -> pd.DataFrame:
    updated = states.copy()
    occupancy = np.array([[int(c) for c in state] for state in base_states])
    updated["runner_1b"] = occupancy[:, 0]
    updated["runner_2b"] = occupancy[:, 1]
    updated["runner_3b"] = occupancy[:, 2]
    updated["outs"] = outs
    return updated


def advance_half_inning(states: pd.DataFrame) -> pd.DataFrame:
    """The state the other team inherits after the third out."""
    nxt = states.copy()
    was_bottom = states["is_bottom"] == 1
    nxt["inning"] = np.where(was_bottom, states["inning"] + 1, states["inning"]).clip(
        max=MAX_INNING
    )
    nxt["is_bottom"] = np.where(was_bottom, 0, 1)
    nxt["outs"] = 0
    nxt["runner_1b"] = 0
    nxt["runner_2b"] = (nxt["inning"] >= AUTOMATIC_RUNNER_INNING).astype(int)
    nxt["runner_3b"] = 0
    return nxt


class WinExpectancy:
    """P(home team wins) as a function of the game state."""

    def __init__(self, random_state: int = 42):
        self.model = HistGradientBoostingClassifier(
            max_depth=6,
            max_iter=300,
            learning_rate=0.08,
            l2_regularization=1.0,
            random_state=random_state,
        )
        self.metrics: dict[str, float] = {}

    def fit(self, game_states: pd.DataFrame) -> "WinExpectancy":
        outcomes = game_outcomes(game_states)
        labelled = game_states.join(outcomes["home_win"], on="game_pk").dropna(
            subset=["home_win"]
        )

        X = states_from_pitches(labelled)[STATE_FEATURES]
        y = labelled["home_win"].astype(int).to_numpy()

        # Held out by game, not by state.
        games = labelled["game_pk"].to_numpy()
        holdout_games = set(pd.unique(games)[::5])
        test = np.fromiter((g in holdout_games for g in games), dtype=bool)

        self.model.fit(X[~test], y[~test])
        self.metrics = score_predictions(
            y[test], self.model.predict_proba(X[test])[:, 1]
        )
        self.model.fit(X, y)
        return self

    def home_win_probability(self, states: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(states[STATE_FEATURES])[:, 1]

    def _oriented(
        self, states: pd.DataFrame, batting_is_home: np.ndarray
    ) -> np.ndarray:
        """Win probability for one fixed team, whoever happens to be batting.

        After the third out the other side bats, so `is_bottom` on the resulting
        state no longer points at the team whose decision we're grading.
        """
        home = self.home_win_probability(states)
        return np.where(batting_is_home, home, 1 - home)

    def steal_values(
        self, states: pd.DataFrame, steal_base: np.ndarray
    ) -> pd.DataFrame:
        """Win probability before the attempt and after each outcome.

        Base-state bookkeeping is handed off to `steal_transition`, so double
        steals and the run a steal of home plates get handled the same way here
        as in the runs version.
        """
        steal_base = np.asarray(steal_base)
        batting_is_home = (states["is_bottom"] == 1).to_numpy()
        base_states = _base_state_strings(states)

        moves = [
            steal_transition(state, outs, base)
            for state, outs, base in zip(
                base_states, states["outs"], steal_base, strict=True
            )
        ]

        success = _apply_state(
            states, [move.success_state for move in moves], states["outs"].to_numpy()
        )
        fail = _apply_state(
            states,
            [move.fail_state for move in moves],
            np.array([move.fail_outs for move in moves]),
        )

        direction = np.where(batting_is_home, 1, -1)
        success["home_lead"] = states["home_lead"] + direction * np.array(
            [move.success_runs for move in moves]
        )
        fail["home_lead"] = states["home_lead"] + direction * np.array(
            [move.fail_runs for move in moves]
        )

        ends_inning = fail["outs"] >= 3
        if ends_inning.any():
            fail.loc[ends_inning] = advance_half_inning(fail.loc[ends_inning])

        return pd.DataFrame(
            {
                "pre_we": self._oriented(states, batting_is_home),
                "success_we": self._oriented(success, batting_is_home),
                "fail_we": self._oriented(fail, batting_is_home),
            },
            index=states.index,
        )

    def breakeven(self, states: pd.DataFrame, steal_base: np.ndarray) -> pd.DataFrame:
        values = self.steal_values(states, steal_base)
        spread = values["success_we"] - values["fail_we"]
        # Zero spread means the attempt can't change anything
        values["breakeven_we"] = np.where(
            spread.abs() > 1e-9,
            (values["pre_we"] - values["fail_we"]) / spread,
            np.nan,
        )
        return values


def add_we_columns(df: pd.DataFrame, win_expectancy: WinExpectancy) -> pd.DataFrame:
    states = states_from_pitches(df)
    return df.assign(**win_expectancy.breakeven(states, df["steal_base"].to_numpy()))
