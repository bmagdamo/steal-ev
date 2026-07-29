import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.calibration import score_predictions
from src.encoders import expanding_rate

# The pitch a steal was launched from, as recorded by the play-by-play parser
_ANCHOR_KEYS = ["game_pk", "at_bat_number", "pitch_number"]

PROPENSITY_FEATURES = [
    "runner_primary_lead",
    "runner_secondary_lead",
    "runner_lead_gain",
    "runner_sprint_speed",
    "catcher_pop_time",
    "runner_attempt_rate",
    "runner_attempt_prior_n",
    "outs_when_up",
    "inning",
    "score_diff_clipped",
    "late_innings",
    "pitcher_lhp",
    "batter_lhb",
    "balls",
    "strikes",
]

RHO_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


def label_opportunities(
    opportunities: pd.DataFrame, attempts: pd.DataFrame
) -> pd.DataFrame:
    launched = (
        attempts.loc[attempts["events"].str.endswith("_2b"), _ANCHOR_KEYS]
        .drop_duplicates()
        .assign(attempted=1)
    )
    df = opportunities.merge(launched, on=_ANCHOR_KEYS, how="left")
    df["attempted"] = df["attempted"].fillna(0).astype(int)
    df["runner_id"] = df["on_1b"].astype("Int64")
    return df.dropna(subset=["runner_id"]).reset_index(drop=True)


def add_attempt_history(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(
        **expanding_rate(
            df, ["runner_id"], target="attempted", prefix="runner_attempt_"
        )
    )


def fit_propensity(
    df: pd.DataFrame, random_state: int = 42
) -> tuple[np.ndarray, dict[str, float]]:
    """OOF P(attempt) for every steal of 2nd opportunity.

    Logistic rather than a boosted tree
    """
    usable = df[PROPENSITY_FEATURES].notna().all(axis=1)
    model = Pipeline(
        [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]
    )
    X = df.loc[usable, PROPENSITY_FEATURES].astype(float)
    y = df.loc[usable, "attempted"].to_numpy()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]

    out = np.full(len(df), np.nan)
    out[usable.to_numpy()] = proba
    return out, score_predictions(y, proba)


def _inverse_mills(index: np.ndarray) -> np.ndarray:
    """phi(w) / Phi(w) — the selection term in a bivariate probit."""
    return stats.norm.pdf(index) / np.clip(stats.norm.cdf(index), 1e-12, None)


def adjust_for_selection(
    p_success: np.ndarray, propensity: np.ndarray, rho: float
) -> np.ndarray:
    """Success probability implied if selection on unobservables had strength rho.

    with correlated errors, the fitted success
    index among attempters overstates the latent index by rho times the inverse
    Mills ratio of the selection index. Subtracting it gives what the same
    attempt would be worth absent the runner's private information. rho = 0, and
    any attempt whose runner has no propensity estimate, return unchanged.
    """
    index = stats.norm.ppf(np.clip(p_success, 1e-6, 1 - 1e-6))
    selection_index = stats.norm.ppf(np.clip(propensity, 1e-6, 1 - 1e-6))
    adjusted = stats.norm.cdf(index - rho * _inverse_mills(selection_index))
    return np.where(np.isnan(propensity), p_success, adjusted)


def sensitivity_table(
    df: pd.DataFrame, rho_grid: tuple[float, ...] = RHO_GRID
) -> pd.DataFrame:
    rows = []
    usable = df["propensity"].notna() & df["p_success"].notna()
    subset = df[usable]
    for rho in rho_grid:
        adjusted = adjust_for_selection(
            subset["p_success"].to_numpy(), subset["propensity"].to_numpy(), rho
        )
        ev = adjusted * (subset["success_re"] - subset["pre_re"]) + (1 - adjusted) * (
            subset["fail_re"] - subset["pre_re"]
        )
        rows.append(
            {
                "rho": rho,
                "mean_p_success": float(adjusted.mean()),
                "pct_above_breakeven": float(
                    (adjusted > subset["breakeven_rate"]).mean()
                ),
                "total_ev": float(ev.sum()),
                "ev_per_attempt": float(ev.mean()),
            }
        )
    return pd.DataFrame(rows)


def analyze_selection(
    opportunities: pd.DataFrame, attempts: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, float]]:
    df = add_attempt_history(label_opportunities(opportunities, attempts))
    df["propensity"], metrics = fit_propensity(df)
    return df, metrics
