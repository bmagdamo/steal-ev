import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def equal_mass_bins(proba: np.ndarray, n_bins: int) -> np.ndarray:
    """Bin edges holding roughly equal counts.

    On a target this imbalanced, equal width bins leave the low ones nearly
    empty and ECE ends up driven by a handful of rows. Heavily tied predictions
    collapse into fewer bins than asked for, since you can't split a tie.
    """
    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(np.asarray(proba, dtype=float), quantiles))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def reliability_table(
    y: np.ndarray, proba: np.ndarray, n_bins: int = 10
) -> pd.DataFrame:
    y = np.asarray(y, dtype=float)
    proba = np.asarray(proba, dtype=float)
    bins = np.digitize(proba, equal_mass_bins(proba, n_bins)[1:-1])
    frame = pd.DataFrame({"bin": bins, "y": y, "p": proba})
    return (
        frame.groupby("bin")
        .agg(n=("y", "size"), observed=("y", "mean"), predicted=("p", "mean"))
        .reset_index(drop=True)
    )


def expected_calibration_error(
    y: np.ndarray, proba: np.ndarray, n_bins: int = 10
) -> tuple[float, float]:
    """(ECE, MCE) over equal-mass bins.
    """
    table = reliability_table(y, proba, n_bins)
    gap = (table["observed"] - table["predicted"]).abs()
    weight = table["n"] / table["n"].sum()
    return float((weight * gap).sum()), float(gap.max())


def calibration_intercept_slope(
    y: np.ndarray, proba: np.ndarray
) -> tuple[float, float]:
    """Cox recalibration coefficients, from regressing the outcome on logit(p).

    Slope under 1 means the predictions are too spread out, i.e. the confident ones
    are more confident than the data supports.
    """
    y = np.asarray(y)
    x = _logit(proba).reshape(-1, 1)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    fit = LogisticRegression(C=np.inf, max_iter=1000).fit(x, y)
    return float(fit.intercept_[0]), float(fit.coef_[0][0])


def brier_decomposition(
    y: np.ndarray, proba: np.ndarray, n_bins: int = 10
) -> dict[str, float]:
    """Murphy's split of Brier into reliability, resolution, uncertainty.
    """
    y = np.asarray(y, dtype=float)
    table = reliability_table(y, proba, n_bins)
    weight = table["n"] / table["n"].sum()
    base_rate = y.mean()

    reliability = float((weight * (table["predicted"] - table["observed"]) ** 2).sum())
    resolution = float((weight * (table["observed"] - base_rate) ** 2).sum())
    uncertainty = float(base_rate * (1 - base_rate))
    return {
        "reliability": reliability,
        "resolution": resolution,
        "uncertainty": uncertainty,
    }


def score_predictions(
    y: np.ndarray, proba: np.ndarray, n_bins: int = 10
) -> dict[str, float]:
    y = np.asarray(y)
    proba = np.asarray(proba, dtype=float)
    base_rate = float(y.mean())

    brier = float(brier_score_loss(y, proba))
    reference = float(brier_score_loss(y, np.full(len(y), base_rate)))
    ece, mce = expected_calibration_error(y, proba, n_bins)
    intercept, slope = calibration_intercept_slope(y, proba)

    return {
        "auc": float(roc_auc_score(y, proba)),
        "brier": brier,
        "brier_skill": 1 - brier / reference,
        "log_loss": float(log_loss(y, np.clip(proba, _EPS, 1 - _EPS))),
        "ece": ece,
        "mce": mce,
        # Mean prediction minus base rate: systematic optimism or pessimism.
        "calibration_in_the_large": float(proba.mean() - base_rate),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        **brier_decomposition(y, proba, n_bins),
    }
