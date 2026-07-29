import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.inspection import permutation_importance

from src.analysis import attach_player_names
from src.calibration import reliability_table
from src.run_expectancy import breakeven_rate

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
BLUE, ORANGE, AQUA, YELLOW = SERIES


DIVERGING = [[0.0, "#d03b3b"], [0.5, "#f0efec"], [1.0, "#2a78d6"]]
SEQUENTIAL = "Blues"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"

_LAYOUT = {
    "paper_bgcolor": SURFACE,
    "plot_bgcolor": SURFACE,
    "font": {"color": INK, "family": "system-ui, -apple-system, sans-serif"},
    "xaxis": {"gridcolor": GRID, "zerolinecolor": GRID},
    "yaxis": {"gridcolor": GRID, "zerolinecolor": GRID},
}

_FEATURE_LABELS = {
    "runner_primary_lead": "Runner primary lead (ft)",
    "runner_secondary_lead": "Runner secondary lead (ft)",
    "runner_lead_gain": "Secondary minus primary lead (ft)",
    "runner_lead_missing": "Lead distance unavailable",
    "runner_sprint_speed": "Runner sprint speed",
    "runner_sprint_speed_missing": "Sprint speed unavailable",
    "catcher_pop_time": "Catcher pop time",
    "catcher_pop_time_missing": "Pop time unavailable",
    "runner_rate": "Runner steal rate to date",
    "runner_prior_n": "Runner attempts to date",
    "catcher_rate": "Catcher steal rate allowed",
    "catcher_prior_n": "Catcher attempts faced",
    "pitcher_rate": "Pitcher steal rate allowed",
    "pitcher_prior_n": "Pitcher attempts faced",
    "pitcher_lhp": "Left-handed pitcher",
    "batter_lhb": "Left-handed batter",
    "outs_when_up": "Outs",
    "inning": "Inning",
    "score_diff_clipped": "Score differential",
    "late_innings": "Late innings (7+)",
    "steal_base": "Steal destination",
    "balls": "Balls",
    "strikes": "Strikes",
}

# Only base states with a runner on 1st can produce a steal of 2nd. Where 2nd is
# already occupied the runner ahead has to go as well, so the bar is a double
# steal's — much lower, and worth labelling rather than quietly mixing in.
_STEAL_2B_STATES = {
    "100": "Runner on 1st",
    "101": "1st & 3rd",
    "110": "1st & 2nd (double steal)",
    "111": "Bases loaded (double steal)",
}


def _style(fig: go.Figure) -> go.Figure:
    fig.update_layout(**_LAYOUT)
    return fig


def _label(name: str) -> str:
    return _FEATURE_LABELS.get(name, name)


def plot_breakeven_heatmap() -> go.Figure:
    """The bar every attempt has to clear, by base state and out count."""
    states, labels = list(_STEAL_2B_STATES), list(_STEAL_2B_STATES.values())
    matrix = np.array(
        [[breakeven_rate(state, outs, 2) for outs in range(3)] for state in states],
        dtype=float,
    )

    low, high = np.nanmin(matrix), np.nanmax(matrix)
    # Every cell is labelled, so the ramp only has to rank them; the ink flips
    # to white once a cell is dark enough to swallow it.
    text = [[("" if np.isnan(v) else f"{v:.1%}") for v in row] for row in matrix]
    depth = (matrix - low) / (high - low) if high > low else np.zeros_like(matrix)

    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=["0 outs", "1 out", "2 outs"],
            y=labels,
            colorscale=SEQUENTIAL,
            colorbar={"title": "Required<br>success rate", "tickformat": ".0%"},
            hovertemplate="<b>%{y}</b>, %{x}<br>Needs %{z:.1%}<extra></extra>",
            xgap=2,
            ygap=2,
        )
    )
    for row, (label_row, depth_row) in enumerate(zip(text, depth, strict=True)):
        for col, (value, shade) in enumerate(zip(label_row, depth_row, strict=True)):
            if value:
                fig.add_annotation(
                    x=col,
                    y=row,
                    text=value,
                    showarrow=False,
                    font={"color": "white" if shade > 0.55 else INK, "size": 12},
                )

    fig.update_layout(
        title="Break-even success rate for a steal of 2nd",
        height=380,
        yaxis={"autorange": "reversed"},
    )
    return _style(fig)


def plot_model_calibration(df: pd.DataFrame, model_columns: list[str]) -> go.Figure:
    """Reliability curves — whether a stated 80% actually comes in 80% of the time."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Reliability", "Predicted probability by outcome"],
    )

    for column, colour in zip(model_columns, SERIES, strict=False):
        table = reliability_table(df["success"], df[column], n_bins=10)
        fig.add_trace(
            go.Scatter(
                x=table["predicted"],
                y=table["observed"],
                mode="lines+markers",
                name=column.removeprefix("p_success_"),
                line={"color": colour, "width": 2},
                marker={"size": 8},
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect calibration",
            line={"color": MUTED, "dash": "dash", "width": 1},
        ),
        row=1,
        col=1,
    )

    primary = model_columns[0]
    for outcome, label, colour in [(1, "Stolen base", BLUE), (0, "Caught", ORANGE)]:
        fig.add_trace(
            go.Histogram(
                x=df.loc[df["success"] == outcome, primary],
                name=label,
                opacity=0.65,
                marker_color=colour,
                histnorm="probability density",
                nbinsx=25,
            ),
            row=1,
            col=2,
        )

    fig.update_xaxes(title_text="Predicted P(success)", row=1, col=1, range=[0, 1])
    fig.update_yaxes(title_text="Observed success rate", row=1, col=1, range=[0, 1])
    fig.update_xaxes(title_text="Predicted P(success)", row=1, col=2)
    fig.update_yaxes(title_text="Density", row=1, col=2)
    fig.update_layout(
        title_text="Are the probabilities trustworthy?", barmode="overlay"
    )
    return _style(fig)


def plot_feature_importance(model, X: pd.DataFrame, y: np.ndarray) -> go.Figure:
    """Permutation importance in Brier units.

    Gain importance is biased toward high-cardinality features and is unavailable
    once a model is wrapped in a calibrator. Permuting a column and measuring how
    far the Brier score degrades works for any model and reports the loss in the
    currency the rest of the project spends.
    """
    result = permutation_importance(
        model, X, y, scoring="neg_brier_score", n_repeats=10, random_state=42, n_jobs=1
    )
    order = np.argsort(result.importances_mean)
    names = [_label(X.columns[i]) for i in order]

    fig = go.Figure(
        go.Bar(
            x=result.importances_mean[order],
            y=names,
            orientation="h",
            marker_color=BLUE,
            error_x={
                "type": "data",
                "array": result.importances_std[order],
                "color": MUTED,
                "thickness": 1,
            },
            hovertemplate="<b>%{y}</b><br>Brier cost when shuffled: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="What actually drives steal success?",
        xaxis_title="Increase in Brier score when the feature is shuffled",
        height=600,
    )
    return _style(fig)


def plot_decision_scatter(
    df: pd.DataFrame, player_names: pd.DataFrame | None = None
) -> go.Figure:
    """Every attempt against the bar it had to clear.

    Identity is carried by hue (was the attempt justified) and outcome by marker
    shape, rather than by four hues — two of which no colourblind reader could
    separate on a dense scatter.
    """
    data = attach_player_names(df, player_names, out_col="runner_name")
    fig = go.Figure()

    for justified, colour in [(True, BLUE), (False, ORANGE)]:
        for outcome, symbol, outcome_label in [
            (1, "circle", "stolen base"),
            (0, "x", "caught"),
        ]:
            subset = data[
                (data["good_decision"] == justified) & (data["success"] == outcome)
            ]
            if subset.empty:
                continue
            label = f"{'Justified' if justified else 'Not justified'} / {outcome_label}"
            fig.add_trace(
                go.Scatter(
                    x=subset["p_success"],
                    y=subset["breakeven_rate"],
                    mode="markers",
                    name=label,
                    marker={
                        "color": colour,
                        "symbol": symbol,
                        "size": 7,
                        "opacity": 0.55,
                        "line": {"width": 0},
                    },
                    customdata=np.stack(
                        [subset["runner_name"], subset["decision_ev"]], axis=-1
                    ),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>P(success): %{x:.3f}"
                        "<br>Break-even: %{y:.3f}"
                        "<br>Decision EV: %{customdata[1]:+.3f} runs<extra></extra>"
                    ),
                )
            )

    low = float(min(data["p_success"].min(), data["breakeven_rate"].min())) - 0.03
    high = float(max(data["p_success"].max(), data["breakeven_rate"].max())) + 0.03
    fig.add_shape(
        type="line",
        x0=low,
        y0=low,
        x1=high,
        y1=high,
        line={"color": MUTED, "dash": "dash", "width": 1},
    )
    fig.update_layout(
        title="Should he have run? Every attempt against its break-even",
        xaxis={"title": "Predicted P(success)", "range": [low, high]},
        yaxis={"title": "Break-even rate required", "range": [low, high]},
        height=650,
    )
    return _style(fig)


def plot_runner_leaderboard(runner_df: pd.DataFrame) -> go.Figure:
    """Shrunk per-attempt EV with the interval that goes with it.

    The bars are the estimate after shrinking toward the league average; the
    whiskers are why several of them should not be read as a ranking at all.
    """
    combined = pd.concat(
        [
            runner_df.nlargest(15, "ev_per_attempt_shrunk"),
            runner_df.nsmallest(10, "ev_per_attempt_shrunk"),
        ]
    ).drop_duplicates("runner_id")
    combined = combined.sort_values("ev_per_attempt_shrunk")

    fig = go.Figure(
        go.Bar(
            x=combined["ev_per_attempt_shrunk"],
            y=combined["player_name"],
            orientation="h",
            marker={
                "color": combined["ev_per_attempt_shrunk"],
                "colorscale": DIVERGING,
                "cmid": 0,
                "showscale": False,
            },
            error_x={
                "type": "data",
                "symmetric": False,
                "array": combined["ev_per_attempt_high"]
                - combined["ev_per_attempt_shrunk"],
                "arrayminus": combined["ev_per_attempt_shrunk"]
                - combined["ev_per_attempt_low"],
                "color": MUTED,
                "thickness": 1,
            },
            customdata=np.stack(
                [combined["attempts"], combined["actual_sb_pct"]], axis=-1
            ),
            hovertemplate=(
                "<b>%{y}</b><br>EV per attempt: %{x:+.4f} runs"
                "<br>Attempts: %{customdata[0]}"
                "<br>Actual SB%%: %{customdata[1]:.1%}<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=0, line_color=INK, line_width=1)
    # Where the bars actually sit relative to their peers. Against zero almost
    # every runner looks good, because almost any steal beats never running.
    league_ev = float(
        np.average(runner_df["ev_per_attempt"], weights=runner_df["attempts"])
    )
    fig.add_vline(
        x=league_ev,
        line_color=MUTED,
        line_width=1,
        line_dash="dash",
        annotation_text="League average",
        annotation_position="top",
        annotation_font={"color": MUTED, "size": 11},
    )
    fig.update_layout(
        title="Runner decision quality, shrunk toward the league average",
        xaxis_title="Expected run value per attempt",
        height=750,
    )
    return _style(fig)


def plot_team_analysis(team_df: pd.DataFrame) -> go.Figure:
    agg = (
        team_df.groupby("batting_team")
        .agg(
            total_attempts=("attempts", "sum"),
            total_ev=("total_ev", "sum"),
            good_pct=("good_decision_pct", "mean"),
        )
        .reset_index()
        .sort_values("total_ev")
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Total decision EV", "Share of attempts above break-even"],
    )
    fig.add_trace(
        go.Bar(
            x=agg["total_ev"],
            y=agg["batting_team"],
            orientation="h",
            marker={
                "color": agg["total_ev"],
                "colorscale": DIVERGING,
                "cmid": 0,
                "showscale": False,
            },
            hovertemplate="<b>%{y}</b><br>Decision EV: %{x:+.2f} runs<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=agg["good_pct"],
            y=agg["total_ev"],
            mode="markers+text",
            text=agg["batting_team"],
            textposition="top center",
            textfont={"size": 9, "color": MUTED},
            marker={
                "size": np.clip(agg["total_attempts"] / 4, 6, 26),
                "color": agg["total_ev"],
                "colorscale": DIVERGING,
                "cmid": 0,
                "showscale": False,
                "line": {"width": 2, "color": SURFACE},
            },
            hovertemplate=(
                "<b>%{text}</b><br>Above break-even: %{x:.1%}"
                "<br>Decision EV: %{y:+.2f} runs<extra></extra>"
            ),
        ),
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="Decision EV (runs)", row=1, col=1)
    fig.update_xaxes(title_text="Attempts above break-even", row=1, col=2)
    fig.update_yaxes(title_text="Decision EV (runs)", row=1, col=2)
    fig.add_hline(y=0, line_dash="dash", line_color=MUTED, row=1, col=2)
    fig.update_layout(
        title_text="Team running-game decisions", showlegend=False, height=700
    )
    return _style(fig)


def plot_sprint_vs_poptime(
    df: pd.DataFrame, player_names: pd.DataFrame | None = None
) -> go.Figure:
    # Imputed values collapse onto the medians and would read as a real cluster.
    observed = df[
        (df["runner_sprint_speed_missing"] == 0) & (df["catcher_pop_time_missing"] == 0)
    ]
    data = attach_player_names(observed, player_names, out_col="runner_name")

    fig = go.Figure()
    for outcome, label, colour, symbol in [
        (1, "Stolen base", BLUE, "circle"),
        (0, "Caught stealing", ORANGE, "x"),
    ]:
        subset = data[data["success"] == outcome]
        fig.add_trace(
            go.Scatter(
                x=subset["catcher_pop_time"],
                y=subset["runner_sprint_speed"],
                mode="markers",
                name=label,
                marker={
                    "color": colour,
                    "symbol": symbol,
                    "size": 7,
                    "opacity": 0.5,
                    "line": {"width": 0},
                },
                text=subset["runner_name"],
                hovertemplate=(
                    "<b>%{text}</b><br>Pop time: %{x:.2f}s"
                    "<br>Sprint speed: %{y:.1f} ft/s<extra></extra>"
                ),
            )
        )

    fig.add_vline(
        x=data["catcher_pop_time"].median(), line_dash="dot", line_color=MUTED
    )
    fig.add_hline(
        y=data["runner_sprint_speed"].median(), line_dash="dot", line_color=MUTED
    )
    fig.update_layout(
        title="The matchup: runner speed against catcher pop time",
        xaxis_title="Catcher pop time (seconds)",
        yaxis_title="Runner sprint speed (ft/sec)",
        height=600,
    )
    return _style(fig)


def plot_validation_comparison(comparison: pd.DataFrame) -> go.Figure:
    """The same models under three splits.

    A model that looks strong only under the random split has learned who the
    players are rather than what makes an attempt work.
    """
    fig = make_subplots(
        rows=1, cols=2, subplot_titles=["Brier score (lower is better)", "AUC"]
    )
    splits = list(dict.fromkeys(comparison["split"]))

    for index, split in enumerate(splits):
        subset = comparison[comparison["split"] == split]
        for column, col_index in [("brier", 1), ("auc", 2)]:
            fig.add_trace(
                go.Bar(
                    x=subset["model"],
                    y=subset[column],
                    name=split,
                    marker_color=SERIES[index % len(SERIES)],
                    legendgroup=split,
                    showlegend=col_index == 1,
                    hovertemplate=(
                        f"<b>%{{x}}</b><br>{split} split<br>"
                        f"{column}: %{{y:.4f}}<extra></extra>"
                    ),
                ),
                row=1,
                col=col_index,
            )

    fig.add_hline(y=0.5, line_dash="dash", line_color=MUTED, row=1, col=2)
    fig.update_layout(
        title_text="Does the model survive a harder split?",
        barmode="group",
        height=520,
    )
    return _style(fig)


def plot_selection_sensitivity(table: pd.DataFrame) -> go.Figure:
    """How far the conclusions move as unobserved selection is assumed stronger.

    Two panels rather than two y-axes: a share and a run total do not belong on
    one scale, and overlaying them would invent a crossing point that means
    nothing.
    """
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[
            "Attempts judged above break-even",
            "Total decision EV (runs)",
        ],
    )
    for column, col_index, colour in [
        ("pct_above_breakeven", 1, BLUE),
        ("total_ev", 2, ORANGE),
    ]:
        fig.add_trace(
            go.Scatter(
                x=table["rho"],
                y=table[column],
                mode="lines+markers",
                line={"color": colour, "width": 2},
                marker={"size": 9},
                showlegend=False,
                hovertemplate="rho %{x:.2f}<br>%{y:.3f}<extra></extra>",
            ),
            row=1,
            col=col_index,
        )

    fig.add_hline(y=0, line_dash="dash", line_color=MUTED, row=1, col=2)
    for col_index in (1, 2):
        fig.update_xaxes(
            title_text="Assumed selection strength (rho)", row=1, col=col_index
        )
    fig.update_layout(
        title_text="Do the findings survive the assumption we are least sure of?",
        height=520,
    )
    return _style(fig)


def plot_runs_vs_wins(df: pd.DataFrame) -> go.Figure:
    """Where the run-based and win-based thresholds disagree.

    RE24 has no idea what inning it is. The attempts furthest off the diagonal
    are the ones where that matters — late and close, where an extra run in
    expectation is worth much less than the runner already standing there.
    """
    data = df.dropna(subset=["breakeven_we", "breakeven_rate"])
    fig = go.Figure(
        go.Scatter(
            x=data["breakeven_rate"],
            y=data["breakeven_we"],
            mode="markers",
            marker={
                "color": data["inning"],
                "colorscale": SEQUENTIAL,
                "size": 6,
                "opacity": 0.6,
                "colorbar": {"title": "Inning"},
                "line": {"width": 0},
            },
            hovertemplate=(
                "Runs break-even: %{x:.3f}<br>Wins break-even: %{y:.3f}<extra></extra>"
            ),
        )
    )
    limits = [
        float(min(data["breakeven_rate"].min(), data["breakeven_we"].min())) - 0.05,
        float(max(data["breakeven_rate"].max(), data["breakeven_we"].max())) + 0.05,
    ]
    fig.add_shape(
        type="line",
        x0=limits[0],
        y0=limits[0],
        x1=limits[1],
        y1=limits[1],
        line={"color": MUTED, "dash": "dash", "width": 1},
    )
    fig.update_layout(
        title="Runs say one thing, wins say another",
        xaxis={"title": "Break-even from run expectancy", "range": limits},
        yaxis={"title": "Break-even from win expectancy", "range": limits},
        height=650,
    )
    return _style(fig)
