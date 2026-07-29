from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.calibration import score_predictions
from src.features import MODEL_FEATURES

RANDOM_STATE = 42
N_FOLDS = 5
N_BOOTSTRAP = 100


def _logistic() -> Pipeline:
    return Pipeline(
        [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]
    )


def _gradient_boosting() -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        verbosity=0,
    )


def candidate_models() -> dict[str, object]:
    """Raw and recalibrated versions of each candidate.

    Sigmoid, not isotonic — isotonic wants a lot more than a few thousand
    attempts before its extra flexibility stops being overfitting.
    """
    base = {"logistic": _logistic(), "gbm": _gradient_boosting()}
    calibrated = {
        f"{name}_calibrated": CalibratedClassifierCV(
            model, method="sigmoid", cv=N_FOLDS
        )
        for name, model in base.items()
    }
    return {**base, **calibrated}


@dataclass
class Fit:
    proba: np.ndarray
    metrics: dict[str, float]


def out_of_fold(
    model, X: pd.DataFrame, y: np.ndarray, cv, groups: np.ndarray | None = None
) -> np.ndarray:
    return cross_val_predict(model, X, y, cv=cv, groups=groups, method="predict_proba")[
        :, 1
    ]


def validate(
    X: pd.DataFrame, y: np.ndarray, runners: np.ndarray, seasons: np.ndarray
) -> tuple[dict[str, Fit], pd.DataFrame]:
    """OOF fits on a random split.
    """
    stratified = StratifiedKFold(
        n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    grouped = GroupKFold(n_splits=N_FOLDS)
    latest = seasons.max()
    has_history = (seasons < latest).any()

    fits: dict[str, Fit] = {}
    rows = []
    for name, model in candidate_models().items():
        proba = out_of_fold(model, X, y, stratified)
        fits[name] = Fit(proba=proba, metrics=score_predictions(y, proba))
        rows.append({"model": name, "split": "random", **fits[name].metrics})

        grouped_proba = out_of_fold(model, X, y, grouped, groups=runners)
        rows.append(
            {"model": name, "split": "grouped", **score_predictions(y, grouped_proba)}
        )

        if has_history:
            train, test = seasons < latest, seasons == latest
            fitted = clone(model).fit(X[train], y[train])
            future = fitted.predict_proba(X[test])[:, 1]
            rows.append(
                {
                    "model": name,
                    "split": "temporal",
                    **score_predictions(y[test], future),
                }
            )

    return fits, pd.DataFrame(rows)


def paired_bootstrap(
    y: np.ndarray,
    proba_a: np.ndarray,
    proba_b: np.ndarray,
    n_boot: int = 2000,
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    """Brier difference (a - b) with a percentile interval, resampling attempts.
    """
    rng = np.random.default_rng(random_state)
    n = len(y)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = brier_score_loss(y[idx], proba_a[idx]) - brier_score_loss(
            y[idx], proba_b[idx]
        )
    return {
        "brier_diff": float(
            brier_score_loss(y, proba_a) - brier_score_loss(y, proba_b)
        ),
        "ci_low": float(np.quantile(diffs, 0.025)),
        "ci_high": float(np.quantile(diffs, 0.975)),
    }


def bootstrap_uncertainty(
    model,
    X: pd.DataFrame,
    y: np.ndarray,
    breakeven: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Spread of P(success) per attempt, and the odds the attempt was positive EV.

    Each replicate only predicts rows it didn't train on so it measures
    real estimation uncertainty
    """
    rng = np.random.default_rng(random_state)
    n = len(y)
    total = np.zeros(n)
    total_sq = np.zeros(n)
    positive = np.zeros(n)
    seen = np.zeros(n)

    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        oob = np.setdiff1d(np.arange(n), idx, assume_unique=False)
        if oob.size == 0:
            continue
        fitted = clone(model).fit(X.iloc[idx], y[idx])
        proba = fitted.predict_proba(X.iloc[oob])[:, 1]
        total[oob] += proba
        total_sq[oob] += proba**2
        positive[oob] += proba > breakeven[oob]
        seen[oob] += 1

    counted = np.maximum(seen, 1)
    mean = total / counted
    variance = np.maximum(total_sq / counted - mean**2, 0.0)
    return pd.DataFrame(
        {
            "p_success_mean": np.where(seen > 0, mean, np.nan),
            "p_success_sd": np.where(seen > 0, np.sqrt(variance), np.nan),
            "prob_positive_ev": np.where(seen > 0, positive / counted, np.nan),
            "bootstrap_n": seen,
        }
    )


def select_primary(fits: dict[str, Fit]) -> str:
    """Lowest Brier wins.

    Picked on the same out-of-fold predictions it then reports, so the winner
    keeps whatever part of its margin was luck. `nested_out_of_fold` is what
    measures that.
    """
    return min(fits, key=lambda name: fits[name].metrics["brier"])


def nested_out_of_fold(
    X: pd.DataFrame,
    y: np.ndarray,
    n_splits: int = N_FOLDS,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, list[str]]:
    outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    # Different shuffle inside, so the inner contest isn't decided on the same
    # partition that later defines the outer test rows.
    inner = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state + 1
    )

    proba = np.empty(len(y), dtype=float)
    selected: list[str] = []
    for train_index, test_index in outer.split(X, y):
        X_train, y_train = X.iloc[train_index], y[train_index]
        scores = {
            name: brier_score_loss(y_train, out_of_fold(model, X_train, y_train, inner))
            for name, model in candidate_models().items()
        }
        winner = min(scores, key=scores.get)
        selected.append(winner)
        fitted = clone(candidate_models()[winner]).fit(X_train, y_train)
        proba[test_index] = fitted.predict_proba(X.iloc[test_index])[:, 1]

    return proba, selected


def train(df: pd.DataFrame, n_boot: int = N_BOOTSTRAP) -> tuple[pd.DataFrame, dict]:
    usable = df[MODEL_FEATURES].notna().all(axis=1) & df["breakeven_rate"].notna()
    data = df[usable].copy().reset_index(drop=True)

    X = data[MODEL_FEATURES].astype(float)
    y = data["success"].to_numpy()
    runners = data["runner_id"].to_numpy()
    seasons = data["season"].to_numpy()

    fits, comparison = validate(X, y, runners, seasons)
    primary = select_primary(fits)
    runner_up = min(
        (name for name in fits if name != primary),
        key=lambda name: fits[name].metrics["brier"],
    )

    for name, fit in fits.items():
        data[f"p_success_{name}"] = fit.proba

    # Everything downstream reads p_success, so it gets the nested estimate
    nested_proba, nested_choices = nested_out_of_fold(X, y)
    data["p_success"] = nested_proba
    nested_metrics = score_predictions(y, nested_proba)

    model = clone(candidate_models()[primary]).fit(X, y)
    spread = bootstrap_uncertainty(
        candidate_models()[primary],
        X,
        y,
        data["breakeven_rate"].to_numpy(),
        n_boot=n_boot,
    )
    data = pd.concat([data, spread], axis=1)

    report = {
        "primary": primary,
        "runner_up": runner_up,
        "comparison": comparison,
        "metrics": nested_metrics,
        "flat_metrics": fits[primary].metrics,
        "nested_selected": nested_choices,
        # Positive means the flat estimate favored the winner
        "selection_optimism": (
            nested_metrics["brier"] - fits[primary].metrics["brier"]
        ),
        "primary_vs_runner_up": paired_bootstrap(
            y, fits[primary].proba, fits[runner_up].proba
        ),
        "baseline_rate": float(y.mean()),
        "n_samples": len(y),
        "model": model,
    }
    return data, report
