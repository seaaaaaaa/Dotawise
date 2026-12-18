"""Ward map: where winning players put their wards, and where one player put theirs (D43).

Positions are on OpenDota's 0..255 map grid, which STRATZ uses too (STRATZ rounds to even
numbers); the playable map spans about 60..195 on both axes, Radiant bottom-left. Winners' wards
are counted on CELL x CELL squares per (side, position, ward type, stage) and saved with each
rank's benchmark as counts only. For the map the counts are smoothed and turned into shares;
"busiest spots" are the fewest squares that together hold COMMON_SHARE of the winners' wards.
Post-match only, like every benchmark: nothing here feeds the win-probability model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go
import polars as pl
from scipy.ndimage import gaussian_filter

LO, HI, CELL = 56, 200, 4
N = (HI - LO) // CELL
PHASES = ("Before 10:00", "10:00 to 20:00", "After 20:00")
PHASE_START_S = (None, 600, 1200)
KINDS = {"obs": "Observer", "sen": "Sentry"}
PLURAL = {"obs": "observers", "sen": "sentries"}
MIN_SPOT_WARDS = 200  # fewer winner wards than this in a position -> use every position
COMMON_SHARE = 0.5
SMOOTH_CELLS = 1.0

# Schematic map on the same grid, read off where deaths cluster in our matches (lanes) and
# where observers line up (river). Drawn by us; no game art.
LANES = (
    ((80, 82), (80, 176), (174, 176)),  # top
    ((82, 80), (176, 80), (176, 174)),  # bottom
    ((84, 84), (172, 172)),  # middle
)
RIVER = ((66, 160), (124, 125), (186, 90))
BASES = {"Radiant": (62, 62, 94, 94), "Dire": (162, 162, 194, 194)}
WARD_COLOURS = {"obs": "#e8a400", "sen": "#0090c0"}


def phase_expr(time_s: pl.Expr) -> pl.Expr:
    """0 = before 10:00 (pre-game included), 1 = 10:00 to 20:00, 2 = after 20:00."""
    return pl.when(time_s < 600).then(0).when(time_s < 1200).then(1).otherwise(2).cast(pl.Int8)


def cell_expr(v: pl.Expr) -> pl.Expr:
    return ((v - LO) // CELL).clip(0, N - 1).cast(pl.Int16)


def ward_events(events: pl.DataFrame) -> pl.DataFrame:
    """Observer and sentry placements with stage and grid square."""
    return events.filter(
        pl.col("kind").is_in(list(KINDS)) & pl.col("x").is_not_null()
    ).with_columns(
        phase_expr(pl.col("time_s")).alias("phase"),
        cell_expr(pl.col("x")).alias("cx"),
        cell_expr(pl.col("y")).alias("cy"),
    )


def ward_spots(events: pl.DataFrame, winners: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Winners' ward counts per (is_radiant, pos, kind, phase, cx, cy), and winning player-games
    per (is_radiant, pos, phase) that lasted into that stage. `winners` has match_id, slot,
    is_radiant, pos and duration_s: one row per winning player-game."""
    w = winners.filter(pl.col("pos").is_not_null()).select(
        "match_id", "slot", "is_radiant", "pos", "duration_s"
    )
    games = pl.concat(
        [
            w.filter(pl.col("duration_s") > (start or 0))
            .group_by("is_radiant", "pos")
            .agg(pl.len().cast(pl.Int32).alias("games"))
            .with_columns(pl.lit(ph, dtype=pl.Int8).alias("phase"))
            for ph, start in enumerate(PHASE_START_S)
        ]
    ).sort("is_radiant", "pos", "phase")
    spots = (
        ward_events(events)
        .join(w.select("match_id", "slot", "pos"), on=["match_id", "slot"])
        .group_by("is_radiant", "pos", "kind", "phase", "cx", "cy")
        .agg(pl.len().cast(pl.Int32).alias("n"))
        .sort("is_radiant", "pos", "kind", "phase", "cx", "cy")
    )
    return spots, games


def common_mask(share: np.ndarray, frac: float = COMMON_SHARE) -> np.ndarray:
    """The fewest squares that together hold `frac` of the total."""
    flat = share.ravel()
    mask = np.zeros(flat.shape, dtype=bool)
    if flat.sum() <= 0:
        return mask.reshape(share.shape)
    order = np.argsort(flat)[::-1]
    k = int(np.searchsorted(np.cumsum(flat[order]), frac * flat.sum())) + 1
    mask[order[:k]] = True
    return mask.reshape(share.shape)


@dataclass
class WardView:
    """One ward type in one stage, from one side: winners' spots and this player's wards."""

    share: np.ndarray  # (N, N) [row = y square, col = x square], smoothed, sums to 1
    busy: np.ndarray  # (N, N) bool, the busiest squares holding COMMON_SHARE of the wards
    winner_wards: int  # winners' wards behind `share`
    per_game: float | None  # winners' average per game in this position (None: all positions)
    all_positions: bool  # too few in this position, so every position on this side is used
    mine: pl.DataFrame  # time_s, x, y, busy

    @property
    def n_mine(self) -> int:
        return self.mine.height

    @property
    def n_busy(self) -> int:
        return int(self.mine["busy"].sum()) if self.mine.height else 0


def ward_view(
    spots: pl.DataFrame,
    games: pl.DataFrame,
    mine: pl.DataFrame,
    is_radiant: bool,
    pos: int | None,
    kind: str,
    phase: int,
) -> WardView:
    """`mine` is one player's events (any kinds); spots/games come from `ward_spots`."""
    side = (
        (pl.col("is_radiant") == is_radiant) & (pl.col("kind") == kind) & (pl.col("phase") == phase)
    )
    s = spots.filter(side & (pl.col("pos") == pos)) if pos is not None else spots.clear()
    all_pos = pos is None or int(s["n"].sum()) < MIN_SPOT_WARDS
    if all_pos:
        s = spots.filter(side)
    grid = np.zeros((N, N))
    if s.height:
        np.add.at(grid, (s["cy"].to_numpy(), s["cx"].to_numpy()), s["n"].to_numpy())
    total = int(grid.sum())
    smooth = gaussian_filter(grid, SMOOTH_CELLS, mode="constant")
    share = smooth / smooth.sum() if smooth.sum() > 0 else smooth
    busy = common_mask(share)
    per_game = None
    if not all_pos:
        g = games.filter(
            (pl.col("is_radiant") == is_radiant)
            & (pl.col("pos") == pos)
            & (pl.col("phase") == phase)
        )["games"]
        per_game = total / int(g.sum()) if g.len() and int(g.sum()) else None
    w = ward_events(mine).filter((pl.col("kind") == kind) & (pl.col("phase") == phase))
    in_busy = busy[w["cy"].to_numpy(), w["cx"].to_numpy()] if w.height else np.array([], bool)
    m = w.select("time_s", "x", "y").with_columns(pl.Series("busy", in_busy, dtype=pl.Boolean))
    return WardView(share, busy, total, per_game, all_pos, m.sort("time_s"))


def wards_word(kind: str, n: int = 2) -> str:
    """'observer' / 'observers', 'sentry' / 'sentries'."""
    return KINDS[kind].lower() if n == 1 else PLURAL[kind]


def clock(s: int) -> str:
    sign = "-" if s < 0 else ""
    return f"{sign}{abs(s) // 60}:{abs(s) % 60:02d}"


def phase_words(phase: int) -> str:
    return ("before 10:00", "between 10:00 and 20:00", "after 20:00")[phase]


def ward_sentence(v: WardView, kind: str, phase: int, peer: str, pos: int | None) -> str:
    """Neutral summary, e.g. 'You placed 3 observers before 10:00; winning Archon position 5
    players placed 1.4 on average. 2 of them were in those players' busiest spots, ...'."""
    by_pos = not v.all_positions and pos is not None
    who = f"winning {peer} position {pos} players" if by_pos else f"winning {peer} players"
    n = v.n_mine
    out = f"You placed {n} {wards_word(kind, n)} {phase_words(phase)}"
    if v.per_game is not None:
        late = " in games that lasted that long" if phase else ""
        out += f"; {who} placed {v.per_game:.1f} on average{late}."
    else:
        out += "."
    k = v.n_busy
    busiest = f"in their busiest spots, the squares holding half of their {PLURAL[kind]}"
    if n == 1:
        out += f" It was {busiest}." if k else " It was outside their busiest spots."
    elif n > 1:
        out += f" {'None' if k == 0 else f'{k}'} of them {'was' if k == 1 else 'were'} {busiest}."
    return out


def ward_map_figure(v: WardView, kind: str, is_radiant: bool) -> go.Figure:
    """Winners' spots as a heat layer over a schematic map, this player's wards on top
    (filled = in the busiest spots, open = elsewhere)."""
    fig = go.Figure()
    centres = [LO + CELL * (i + 0.5) for i in range(N)]
    fig.add_trace(
        go.Heatmap(
            x=centres,
            y=centres,
            z=v.share * 100,
            zmin=0,
            colorscale=[
                [0.0, "rgba(190,70,240,0)"],
                [0.04, "rgba(190,70,240,0.18)"],
                [0.3, "rgba(190,70,240,0.55)"],
                [1.0, "rgba(170,40,230,0.95)"],
            ],
            zsmooth="best",
            showscale=False,
            hovertemplate="Winners' wards in this square: %{z:.1f}%<extra></extra>",
            name="Winners' spots",
        )
    )
    if v.busy.any():
        fig.add_trace(
            go.Contour(
                x=centres,
                y=centres,
                z=v.busy.astype(float),
                contours={"start": 0.5, "end": 0.5, "size": 1, "coloring": "lines"},
                line={"color": "rgba(200,140,255,0.9)", "width": 1.5, "dash": "dot"},
                showscale=False,
                hoverinfo="skip",
                name="Busiest spots",
            )
        )
    shapes: list[dict] = [
        {
            "type": "rect",
            "x0": LO + 4,
            "y0": LO + 4,
            "x1": HI - 4,
            "y1": HI - 4,
            "line": {"width": 0},
            "fillcolor": "rgba(128,128,128,0.07)",
            "layer": "below",
        }
    ]
    for name, (x0, y0, x1, y1) in BASES.items():
        colour = "rgba(46,160,67,0.18)" if name == "Radiant" else "rgba(214,39,40,0.18)"
        shapes.append(
            {
                "type": "rect",
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "line": {"width": 0},
                "fillcolor": colour,
                "layer": "below",
            }
        )
    for lane in LANES:
        path = "M " + " L ".join(f"{x},{y}" for x, y in lane)
        shapes.append(
            {
                "type": "path",
                "path": path,
                "line": {"color": "rgba(128,128,128,0.45)", "width": 5},
                "layer": "below",
            }  # fmt: skip
        )
    shapes.append(
        {
            "type": "path",
            "path": "M " + " L ".join(f"{x},{y}" for x, y in RIVER),
            "line": {"color": "rgba(66,133,244,0.30)", "width": 14},
            "layer": "below",
        }
    )
    mine = v.mine
    if mine.height:
        colour = WARD_COLOURS[kind]
        busy = mine["busy"].to_list()
        fig.add_trace(
            go.Scatter(
                x=mine["x"].to_list(),
                y=mine["y"].to_list(),
                mode="markers",
                marker={
                    "size": 13,
                    "color": [colour if b else "rgba(0,0,0,0)" for b in busy],
                    "line": {"color": colour, "width": 2.5},
                    "symbol": "circle" if kind == "obs" else "diamond",
                },
                text=[
                    f"Your {KINDS[kind].lower()} at {clock(t)}"
                    + (" · in winners' busiest spots" if b else " · elsewhere")
                    for t, b in zip(mine["time_s"].to_list(), busy, strict=True)
                ],
                hoverinfo="text",
                name=f"Your {PLURAL[kind]}",
                showlegend=False,
            )
        )
    side = "Radiant" if is_radiant else "Dire"
    fig.update_layout(
        shapes=shapes,
        annotations=[
            {"x": 78, "y": 66, "text": "Radiant", "showarrow": False, "font": {"size": 11}},
            {"x": 178, "y": 190, "text": "Dire", "showarrow": False, "font": {"size": 11}},
            {
                "x": 186,
                "y": 66,
                "text": f"Your side: {side}",
                "showarrow": False,
                "font": {"size": 11},
                "xanchor": "right",
            },
        ],
        xaxis={"range": [LO, HI], "visible": False, "fixedrange": True},
        yaxis={"range": [LO, HI], "visible": False, "scaleanchor": "x", "fixedrange": True},
        height=520,
        margin={"t": 10, "b": 10, "l": 10, "r": 10},
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig
