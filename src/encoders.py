"""Empirical-Bayes target encoding for the identity columns.
"""

import numpy as np
import pandas as pd

CHRONOLOGICAL_KEYS = ["game_date", "game_pk", "at_bat_number", "pitch_number"]

# Set so a
# player needs roughly a season before his own record outweighs the prior.
# estimate_prior_weight works it out from the data instead.
DEFAULT_PRIOR_WEIGHT = 15.0


def chronological_order(df: pd.DataFrame) -> pd.Index:
    keys = [col for col in CHRONOLOGICAL_KEYS if col in df.columns]
    if not keys:
        raise ValueError(f"None of {CHRONOLOGICAL_KEYS} are present to order by")
    return df.sort_values(keys, kind="mergesort").index


def estimate_prior_weight(
    counts: np.ndarray, successes: np.ndarray, floor: float = 1.0
) -> float:
    """Beta-binomial prior strength from the between-player spread by moments.

    An observed rate might vary for two reasons: real skill differences or
    binomial noise. Only the first should move the estimate. Falls back to the floor when
    the spread is no wider than noise alone.
    """
    counts = np.asarray(counts, dtype=float)
    successes = np.asarray(successes, dtype=float)
    usable = counts > 0
    if usable.sum() < 2:
        return DEFAULT_PRIOR_WEIGHT

    counts, successes = counts[usable], successes[usable]
    rates = successes / counts
    grand_mean = successes.sum() / counts.sum()

    observed_var = np.average((rates - grand_mean) ** 2, weights=counts)
    binomial_var = grand_mean * (1 - grand_mean) / np.average(counts, weights=counts)
    skill_var = observed_var - binomial_var
    if skill_var <= 0:
        return DEFAULT_PRIOR_WEIGHT
    return max(floor, grand_mean * (1 - grand_mean) / skill_var)


def expanding_rate(
    df: pd.DataFrame,
    group_cols: list[str],
    target: str = "success",
    prior_weight: float | None = None,
    prefix: str = "",
) -> pd.DataFrame:
    """Shrunk success rate and exposure count over each group's prior attempts.
    """
    order = chronological_order(df)
    ordered = df.loc[order]
    grouped = ordered.groupby(group_cols, observed=True)[target]

    prior_count = grouped.cumcount().astype(float)
    prior_success = grouped.cumsum() - ordered[target]
    league_rate = float(df[target].mean())

    if prior_weight is None:
        totals = df.groupby(group_cols, observed=True)[target].agg(["count", "sum"])
        prior_weight = estimate_prior_weight(
            totals["count"].to_numpy(), totals["sum"].to_numpy()
        )

    rate = (prior_success + prior_weight * league_rate) / (prior_count + prior_weight)
    return pd.DataFrame(
        {
            f"{prefix}rate": rate,
            f"{prefix}prior_n": prior_count,
        }
    ).reindex(df.index)


def add_identity_encodings(
    df: pd.DataFrame, specs: dict[str, list[str]]
) -> pd.DataFrame:
    """Attach one shrunk rate + exposure pair per entry in `specs`.

    `specs` maps a feature prefix to the columns identifying the group, i.e.
    {"runner_": ["runner_id"]}
    """
    encodings = [
        expanding_rate(df, cols, prefix=prefix) for prefix, cols in specs.items()
    ]
    return df.assign(**pd.concat(encodings, axis=1))
