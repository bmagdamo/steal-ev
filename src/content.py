from collections import Counter

import numpy as np
import pandas as pd

from src.analysis import add_decision_quality, runner_leaderboard
from src.dashboard import Control, Note, Page, Section, Tile
from src.features import MODEL_FEATURES
from src.pipeline import Results
from src.selection import RHO_GRID, adjust_for_selection
from src.visualization import (
    plot_breakeven_heatmap,
    plot_decision_scatter,
    plot_feature_importance,
    plot_model_calibration,
    plot_runner_leaderboard,
    plot_runs_vs_wins,
    plot_selection_sensitivity,
    plot_sprint_vs_poptime,
    plot_team_analysis,
    plot_validation_comparison,
)

TITLE = "Were these stolen base attempts the right call?"


def selection_flip_point(sensitivity: pd.DataFrame) -> float | None:
    """Lowest assumed selection strength where the headline flips sign."""
    reversed_rows = sensitivity[sensitivity["total_ev"] <= 0]
    return float(reversed_rows["rho"].iloc[0]) if len(reversed_rows) else None


def _tiles(stats: dict, span: str) -> list[Tile]:
    return [
        Tile("Attempts", f"{stats['total_attempts']:,}", span),
        Tile(
            "Above break-even",
            f"{stats['pct_good_decisions']:.1%}",
            "worth making",
            tone="good" if stats["pct_good_decisions"] > 0.5 else "bad",
        ),
        Tile(
            "Total decision EV",
            f"{stats['total_ev']:+,.1f}",
            f"runs, {span}",
            tone="good" if stats["total_ev"] > 0 else "bad",
        ),
        Tile("Mean break-even", f"{stats['mean_breakeven']:.1%}", "success rate needed"),
    ]


def _verdict(results: Results) -> Section:
    stats = results.stats
    section = Section(
        heading="Was it the right call?",
        question=(
            "Stealing pays off when your chance of making it beats what the situation "
            "demands. That bar moves around a lot, so the same runner can be right to "
            "go in one inning and wrong in the next."
        ),
        figures=[
            plot_breakeven_heatmap(),
            plot_decision_scatter(results.analyzed, results.player_names),
        ],
        notes=[
            f"Across {stats['total_attempts']:,} attempts the average bar was "
            f"{stats['mean_breakeven']:.1%}, and runners actually made it "
            f"{stats['overall_sb_pct']:.1%} of the time. "
            f"{stats['pct_good_decisions']:.1%} of attempts cleared the bar the model "
            f"set for them, which comes out to {stats['total_ev']:+,.1f} runs.",
            "Anything above the diagonal needed a better success rate than the runner "
            "actually had. Those are the ones that shouldn't have happened.",
        ],
    )
    if "pct_ambiguous" in stats:
        section.notes.append(
            Note(
                f"**{stats['pct_ambiguous']:.1%} of these are too close to call.** "
                f"Refit the model on bootstrap samples and they land anywhere between "
                f"10% and 90% confidence of being +EV. So the tidy good/bad split above "
                f"is sharper than the evidence really supports — only "
                f"{stats['pct_confidently_positive']:.1%} are solidly positive."
            )
        )
    return section


def _trust(results: Results) -> Section:
    report = results.report
    metrics = report["metrics"]
    slope = metrics["calibration_slope"]

    chosen = Counter(report["nested_selected"])
    selected_summary = (
        f"**{next(iter(chosen))}** every time"
        if len(chosen) == 1
        else ", ".join(f"{name} ({count}x)" for name, count in chosen.most_common())
    )

    section = Section(
        heading="Can you trust the probabilities?",
        question=(
            "Every number here traces back to one model's P(success). It's not enough "
            "for it to rank attempts in the right order: if it says 80%, that has to "
            "come in 80% of the time, or comparing it to the break-even means nothing."
        ),
        figures=[
            plot_model_calibration(
                results.modeled,
                [f"p_success_{report['primary']}", f"p_success_{report['runner_up']}"],
            ),
            plot_validation_comparison(report["comparison"]),
        ],
        notes=[
            f"These come from nested cross-validation — the pick between the "
            f"{len(report['comparison']['model'].unique())} candidates happens inside "
            f"each training fold, so nothing gets scored by a model that was chosen "
            f"using its own outcome. Brier score {metrics['brier']:.4f}, skill "
            f"{metrics['brier_skill']:+.3f} against a {report['baseline_rate']:.1%} "
            f"base rate, calibration slope {slope:.2f}. A slope of 1.00 would mean you "
            f"can take the probabilities at face value.",
            f"Picking the winner on the same predictions it then reports would have "
            f"claimed {report['flat_metrics']['brier']:.4f} instead, so that shortcut "
            f"flatters the model by {report['selection_optimism']:+.5f} Brier. The "
            f"inner contest went with {selected_summary}.",
            "The grouped split holds out whole runners; the temporal one only trains on "
            "earlier seasons. If a model looks good on the random split alone, it has "
            "learned who the players are rather than what makes a steal work.",
        ],
        table=report["comparison"].round(4),
        table_caption="Every candidate under all three splits — the numbers behind the bars.",
    )
    if metrics["brier_skill"] <= 0:
        section.notes.append(
            Note(
                "**Negative Brier skill.** The model is doing worse than just guessing "
                "the league average every time. Take the run totals as a demo of the "
                "plumbing, not as a result.",
                tone="bad",
            )
        )
    elif not 0.8 <= slope <= 1.25:
        section.notes.append(
            Note(
                f"**Calibration slope {slope:.2f}.** The probabilities are a bit "
                f"{'over' if slope < 1 else 'under'}-confident, so the attempts sitting "
                f"near the break-even line are the ones most likely to land on the "
                f"wrong side of it."
            )
        )
    return section


def _who(results: Results) -> Section:
    runners, analyzed = results.runners, results.analyzed
    # Zero is the wrong yardstick for a leaderboard where every entry is positive —
    # it asks "better than never running", which almost everything clears. The
    # attempt-weighted league mean is the grand mean the shrinkage pulled toward.
    league_ev = (
        float(np.average(runners["ev_per_attempt"], weights=runners["attempts"]))
        if len(runners)
        else 0.0
    )
    indistinguishable = int(
        (
            (runners["ev_per_attempt_low"] <= league_ev)
            & (runners["ev_per_attempt_high"] >= league_ev)
        ).sum()
    )

    return Section(
        heading="Who decides well?",
        question=(
            "Rank runners on total run value and you're mostly measuring playing time. "
            "Rank on a raw per-attempt average and, for anyone with a handful of "
            "attempts, you're mostly measuring luck."
        ),
        control=Control(
            id="min-attempts",
            label="Minimum attempts to qualify",
            marks=sorted({4, 8, 12, 16, 20, 24, results.min_attempts}),
            value=results.min_attempts,
            redraw=lambda n: plot_runner_leaderboard(
                runner_leaderboard(
                    analyzed, player_names=results.player_names, min_attempts=n
                )
            ),
        ),
        figures=[plot_team_analysis(results.teams)],
        notes=[
            "So these get pulled toward the league average, harder the less a runner "
            "has done — a good rate over eight attempts moves further than the same "
            "rate over forty. Worth knowing when you drag the slider: changing the "
            "minimum changes who is in the pool being shrunk toward, so the bars shift "
            "too, not just the roster.",
            f"Whiskers are 95% credible intervals. The dashed line is the league "
            f"average of {league_ev:+.3f} runs per attempt, which is the comparison "
            f"that matters here — nearly every attempt beats not running at all. "
            f"{indistinguishable:,} of {len(runners):,} runners have an interval "
            f"covering it, so you can't really tell them apart from average.",
        ],
    )


def _drivers(results: Results) -> Section:
    return Section(
        heading="What actually drives success?",
        question=(
            "Importance here is just: shuffle a feature, see how much worse the Brier "
            "score gets. Same units as the rest of the page, rather than some "
            "tree-specific number."
        ),
        figures=[
            plot_feature_importance(
                results.report["model"],
                results.modeled[MODEL_FEATURES].astype(float),
                results.modeled["success"],
            ),
            plot_sprint_vs_poptime(results.analyzed, results.player_names),
        ],
        notes=[
            "The runner and catcher identity encodings are standing in for things "
            "Statcast doesn't publish per attempt — the jump, the pitcher's time to the "
            "plate. There is real signal in them, but don't read them as physical "
            "measurements.",
        ],
    )


def _fragility(results: Results) -> Section:
    analyzed, sensitivity = results.analyzed, results.sensitivity
    section = Section(
        heading="How much of this holds up?",
        question=(
            "The model only ever sees attempts that actually happened, so what it "
            "really estimates is P(success | someone decided to go). Runners go when "
            "they like their read, and there is nothing in attempts-only data that can "
            "tell you what that hunch was worth."
        ),
        figures=[plot_runs_vs_wins(analyzed)],
        notes=[
            "Runs and wins disagree most late in close games, where RE24 can't see that "
            "an extra expected run is worth less than the runner you already have "
            "standing on first.",
        ],
    )
    if sensitivity is None:
        return section

    section.figures.insert(0, plot_selection_sensitivity(sensitivity))
    section.control = Control(
        id="rho",
        label="Assumed selection strength (rho)",
        marks=list(RHO_GRID),
        value=0.0,
        redraw=lambda rho: plot_decision_scatter(
            add_decision_quality(
                analyzed.assign(
                    p_success=adjust_for_selection(
                        analyzed["p_success"].to_numpy(),
                        analyzed["propensity"].to_numpy(),
                        rho,
                    )
                )
            ),
            results.player_names,
        ),
    )
    flip = selection_flip_point(sensitivity)
    section.notes[:0] = [
        Note(
            (
                f"**The whole thing flips at rho ≈ {flip:.2f}.** Assume runners know "
                f"even that little that the model doesn't, and the total goes negative. "
                f"Which means this result rests on an assumption the data can't check."
            )
            if flip is not None
            else (
                "**It holds up across the whole rho grid.** Even assuming runners act "
                "on a lot the model can't see, the total stays positive."
            ),
            tone="warn" if flip is not None else "good",
        ),
        "The slider redraws the scatter from the first section under whatever "
        "assumption you pick. Watch points cross the diagonal as rho goes up — those "
        "are the calls that only look good if the runner knew nothing extra.",
    ]
    section.table = sensitivity.round(4)
    section.table_caption = "The headline numbers, recomputed at each rho."
    return section


def build_page(results: Results) -> Page:
    return Page(
        title=TITLE,
        scope=(
            f"{results.stats['total_attempts']:,} attempts · {results.span} · "
            f"outcomes from MLB play-by-play, context from Statcast"
        ),
        tiles=_tiles(results.stats, results.span),
        sections=[
            _verdict(results),
            _trust(results),
            _who(results),
            _drivers(results),
            _fragility(results),
        ],
    )
