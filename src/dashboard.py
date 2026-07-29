from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

# Status colours only — never reuse these for a data series.
_TONE = {"good": "#0ca30c", "bad": "#d03b3b", "warn": "#fab219", "neutral": "#52514e"}

_GRAPH_CONFIG = {"displayModeBar": False, "responsive": True}


@dataclass
class Tile:
    label: str
    value: str
    note: str = ""
    tone: str = "neutral"


@dataclass
class Note:
    """Something the reader shouldn't scroll past."""

    text: str
    tone: str = "warn"


@dataclass
class Control:
    """A slider that redraws one figure. `redraw` turns its value into that figure."""

    id: str
    label: str
    marks: list[int | float]
    value: int | float
    redraw: Callable[[int | float], go.Figure]


@dataclass
class Section:
    heading: str
    question: str
    figures: list[go.Figure] = field(default_factory=list)
    notes: list[str | Note] = field(default_factory=list)
    control: Control | None = None
    table: pd.DataFrame | None = None
    table_caption: str = ""


@dataclass
class Page:
    title: str
    scope: str
    tiles: list[Tile]
    sections: list[Section]


def _cell(value) -> str:
    if isinstance(value, float):
        return f"{value:,.4f}" if abs(value) < 1 else f"{value:,.3f}"
    return str(value)


def _table(df: pd.DataFrame, caption: str) -> html.Figure:
    return html.Figure(
        html.Table(
            [
                html.Caption(caption),
                html.Thead(html.Tr([html.Th(str(c)) for c in df.columns])),
                html.Tbody(
                    [
                        html.Tr([html.Td(_cell(v)) for v in row])
                        for row in df.itertuples(index=False)
                    ]
                ),
            ]
        ),
        className="table-wrap",
    )


def _tile(tile: Tile) -> html.Div:
    return html.Div(
        [
            html.Span(tile.label, className="tile-label"),
            html.Span(
                tile.value, className="tile-value", style={"color": _TONE[tile.tone]}
            ),
            html.Span(tile.note, className="tile-note") if tile.note else None,
        ],
        className="tile",
    )


def _note(note: str | Note) -> html.Div:
    if isinstance(note, str):
        return html.Div(dcc.Markdown(note), className="note")
    return html.Div(
        dcc.Markdown(note.text, className="flag", style={"--flag": _TONE[note.tone]}),
        className="note",
    )


def _graph(figure: go.Figure, graph_id: str = "") -> html.Div:
    identifier = {"id": graph_id} if graph_id else {}
    return html.Div(
        dcc.Graph(figure=figure, config=_GRAPH_CONFIG, **identifier),
        className="figure",
    )


def _control(control: Control) -> html.Div:
    return html.Div(
        [
            html.Div(
                [
                    html.Label(control.label, className="control-label"),
                    dcc.Slider(
                        id=control.id,
                        min=min(control.marks),
                        max=max(control.marks),
                        step=None,
                        marks={m: str(m) for m in control.marks},
                        value=control.value,
                    ),
                ],
                className="control",
            ),
            _graph(control.redraw(control.value), f"{control.id}-figure"),
        ]
    )


def _section(section: Section, index: int) -> html.Section:
    return html.Section(
        [
            html.H2([html.Span(index, className="step"), section.heading]),
            html.P(section.question, className="question"),
            *[_note(note) for note in section.notes],
            _control(section.control) if section.control else None,
            *[_graph(figure) for figure in section.figures],
            _table(section.table, section.table_caption)
            if section.table is not None
            else None,
        ],
        id=f"s{index}",
    )


def create_app(page: Page) -> Dash:
    app = Dash(__name__, assets_folder=str(ASSETS_DIR), title=page.title)
    app.layout = html.Div(
        [
            html.Header([html.H1(page.title), html.P(page.scope, className="scope")]),
            html.Div([_tile(tile) for tile in page.tiles], className="tiles"),
            *[_section(s, i) for i, s in enumerate(page.sections, start=1)],
            html.Footer(
                "Every probability here is out-of-fold — nothing was scored by a "
                "model that had already seen its outcome."
            ),
        ],
        className="page",
    )

    for section in page.sections:
        if section.control:
            app.callback(
                Output(f"{section.control.id}-figure", "figure"),
                Input(section.control.id, "value"),
            )(section.control.redraw)

    return app
