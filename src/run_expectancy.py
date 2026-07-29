from dataclasses import dataclass

import pandas as pd

# Calibrated to the 2023-2024 MLB run environment (~4.7 R/G).
# base_state is a 3-char string; index 0 = 1st, 1 = 2nd, 2 = 3rd, where "1" = occupied.
RE24: dict[tuple[str, int], float] = {
    ("000", 0): 0.544,
    ("000", 1): 0.291,
    ("000", 2): 0.112,
    ("100", 0): 0.941,
    ("100", 1): 0.545,
    ("100", 2): 0.239,
    ("010", 0): 1.170,
    ("010", 1): 0.724,
    ("010", 2): 0.343,
    ("001", 0): 1.434,
    ("001", 1): 0.989,
    ("001", 2): 0.371,
    ("110", 0): 1.556,
    ("110", 1): 0.950,
    ("110", 2): 0.460,
    ("101", 0): 1.904,
    ("101", 1): 1.243,
    ("101", 2): 0.499,
    ("011", 0): 2.052,
    ("011", 1): 1.467,
    ("011", 2): 0.598,
    ("111", 0): 2.417,
    ("111", 1): 1.650,
    ("111", 2): 0.813,
}

_RE_COLUMNS = ["pre_re", "success_re", "fail_re", "breakeven_rate"]
_DEGENERATE = 1e-10


def base_state_from_runners(df: pd.DataFrame) -> pd.Series:
    return (
        df["on_1b"].notna().astype(int).astype(str)
        + df["on_2b"].notna().astype(int).astype(str)
        + df["on_3b"].notna().astype(int).astype(str)
    )


def _advance_chain(bases: list[str], first: int) -> tuple[list[str], float]:
    """Move the runner at 1st up a base, plus anyone stacked ahead of him.
    """
    result = list(bases)
    moving = []
    index = first
    while index < 3 and result[index] == "1":
        moving.append(index)
        index += 1

    runs = 0.0
    for base in reversed(moving):
        result[base] = "0"
        if base + 1 < 3:
            result[base + 1] = "1"
        else:
            runs += 1.0
    return result, runs


@dataclass(frozen=True)
class Transition:
    """where a steal attempt leaves the inning, either way"""

    success_state: str
    success_runs: float
    fail_state: str
    fail_runs: float
    fail_outs: int


def steal_transition(base_state: str, outs: int, steal_base: int) -> Transition:
    origin = steal_base - 2
    success, success_runs = _advance_chain(list(base_state), origin)

    # The runner who went is out, but anyone stacked ahead still advances.
    caught = list(base_state)
    caught[origin] = "0"
    fail, fail_runs = _advance_chain(caught, origin + 1)

    return Transition(
        success_state="".join(success),
        success_runs=success_runs,
        fail_state="".join(fail),
        fail_runs=fail_runs,
        fail_outs=outs + 1,
    )


def _outcome_values(base_state: str, outs: int, steal_base: int) -> tuple[float, float]:
    """Run value of a successful and a failed attempt, in expected runs.
    """
    move = steal_transition(base_state, outs, steal_base)
    success_value = RE24[(move.success_state, outs)] + move.success_runs
    # A run crossing on the play that makes the third out is a time play, and
    # scoring it needs to the-second timing this data doesn't have
    fail_value = (
        0.0
        if move.fail_outs >= 3
        else RE24[(move.fail_state, move.fail_outs)] + move.fail_runs
    )
    return success_value, fail_value


def _resolve(base_state: str, outs: int, steal_base: int) -> tuple:
    pre_re = RE24[(base_state, outs)]
    success_re, fail_re = _outcome_values(base_state, outs, steal_base)
    denom = success_re - fail_re
    breakeven = (pre_re - fail_re) / denom if abs(denom) > _DEGENERATE else None
    return pre_re, success_re, fail_re, breakeven


def breakeven_rate(base_state: str, outs: int, steal_base: int) -> float | None:
    """Minimum success rate that makes a steal attempt run-expectancy positive."""
    if (base_state, outs) not in RE24:
        return None
    return _resolve(base_state, outs, steal_base)[3]


def add_re_columns(df: pd.DataFrame) -> pd.DataFrame:
    keys = list(
        df[["base_state", "outs_when_up", "steal_base"]]
        .astype({"outs_when_up": int, "steal_base": int})
        .itertuples(index=False, name=None)
    )
    resolved = {key: _resolve(*key) for key in set(keys)}
    return df.assign(
        **pd.DataFrame(
            [resolved[key] for key in keys], index=df.index, columns=_RE_COLUMNS
        )
    )
