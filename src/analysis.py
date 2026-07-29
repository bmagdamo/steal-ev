import numpy as np
import pandas as pd

MIN_ATTEMPTS = 8


def attach_player_names(
    df: pd.DataFrame,
    player_names: pd.DataFrame | None,
    id_col: str = "runner_id",
    out_col: str = "player_name",
) -> pd.DataFrame:
    if player_names is None or "key_mlbam" not in player_names.columns:
        return df.assign(**{out_col: df[id_col].astype(str)})

    merged = df.merge(
        player_names[["key_mlbam", "name_first", "name_last"]],
        left_on=id_col,
        right_on="key_mlbam",
        how="left",
    )
    names = (
        merged["name_first"].fillna("") + " " + merged["name_last"].fillna("")
    ).str.strip()
    return merged.assign(
        **{out_col: names.where(names != "", merged[id_col].astype(str))}
    )


def add_decision_quality(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    gain = df["success_re"] - df["fail_re"]
    df["decision_ev"] = (df["fail_re"] - df["pre_re"]) + df["p_success"] * gain
    df["ev_margin"] = df["p_success"] - df["breakeven_rate"]
    df["good_decision"] = df["ev_margin"] > 0

    # decision_ev is linear in p_success, so the uncertainty carries through on
    # the slope alone. attempts share a model, so adding these up in
    # quadrature across a runner understates the real spread.
    if "p_success_sd" in df.columns:
        df["decision_ev_sd"] = df["p_success_sd"] * gain.abs()

    if {"success_we", "fail_we", "pre_we"} <= set(df.columns):
        we_gain = df["success_we"] - df["fail_we"]
        df["decision_wpa"] = (df["fail_we"] - df["pre_we"]) + df["p_success"] * we_gain
        df["we_margin"] = df["p_success"] - df["breakeven_we"]
        df["good_decision_we"] = df["we_margin"] > 0
    return df


def empirical_bayes_shrink(
    means: np.ndarray, counts: np.ndarray, within_var: float
) -> tuple[np.ndarray, np.ndarray]:
    """Shrink group means toward the grand mean; returns estimates and posterior sd.
    """
    counts = np.asarray(counts, dtype=float)
    means = np.asarray(means, dtype=float)
    if counts.size == 0 or counts.sum() == 0:
        return means.copy(), np.zeros_like(means)
    grand_mean = float(np.average(means, weights=counts))

    observed_var = float(np.average((means - grand_mean) ** 2, weights=counts))
    noise_var = within_var * float(np.average(1 / counts, weights=counts))
    between_var = max(observed_var - noise_var, 0.0)

    if between_var == 0:
        return np.full_like(means, grand_mean), np.zeros_like(means)

    precision = 1 / between_var + counts / within_var
    shrunk = (grand_mean / between_var + means * counts / within_var) / precision
    return shrunk, np.sqrt(1 / precision)


def _shrink_column(
    agg: pd.DataFrame, raw_col: str, count_col: str, within_var: float, prefix: str
) -> pd.DataFrame:
    shrunk, posterior_sd = empirical_bayes_shrink(
        agg[raw_col].to_numpy(), agg[count_col].to_numpy(), within_var
    )
    return agg.assign(
        **{
            f"{prefix}_shrunk": shrunk,
            f"{prefix}_sd": posterior_sd,
            f"{prefix}_low": shrunk - 1.96 * posterior_sd,
            f"{prefix}_high": shrunk + 1.96 * posterior_sd,
        }
    )


def runner_leaderboard(
    df: pd.DataFrame,
    player_names: pd.DataFrame | None = None,
    min_attempts: int = MIN_ATTEMPTS,
) -> pd.DataFrame:
    agg = (
        df.groupby("runner_id")
        .agg(
            attempts=("success", "count"),
            actual_sb_pct=("success", "mean"),
            ev_per_attempt=("decision_ev", "mean"),
        )
        .reset_index()
    )
    agg = agg[agg["attempts"] >= min_attempts]

    within_var = float(df["decision_ev"].var())
    agg = _shrink_column(
        agg, "ev_per_attempt", "attempts", within_var, "ev_per_attempt"
    )
    # Shrunk per-attempt rate scaled back up by playing time, so volume only
    # counts once the rate is actually established.
    agg["credited_ev"] = agg["ev_per_attempt_shrunk"] * agg["attempts"]

    agg = attach_player_names(agg, player_names)
    return agg.sort_values("credited_ev", ascending=False)


def team_leaderboard(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["batting_team"] = np.where(
        data["inning_topbot"] == "Bot", data["home_team"], data["away_team"]
    )
    return (
        data.groupby(["batting_team", "season"])
        .agg(
            attempts=("success", "count"),
            total_ev=("decision_ev", "sum"),
            good_decision_pct=("good_decision", "mean"),
        )
        .reset_index()
        .sort_values("total_ev", ascending=False)
    )


def summary(df: pd.DataFrame) -> dict:
    stats = {
        "total_attempts": len(df),
        "overall_sb_pct": df["success"].mean(),
        "mean_breakeven": df["breakeven_rate"].mean(),
        "pct_good_decisions": df["good_decision"].mean(),
        "total_ev": df["decision_ev"].sum(),
    }
    if "prob_positive_ev" in df.columns and df["prob_positive_ev"].notna().any():
        stats["pct_confidently_positive"] = (df["prob_positive_ev"] > 0.9).mean()
        stats["pct_ambiguous"] = df["prob_positive_ev"].between(0.1, 0.9).mean()
    if "decision_wpa" in df.columns:
        stats["total_wpa"] = df["decision_wpa"].sum()
        stats["pct_good_decisions_we"] = df["good_decision_we"].mean()
    return stats
