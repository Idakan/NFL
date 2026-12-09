"""NFL tracking-play visualization with coverage labels and shell context.

The layout follows the notebook's field/scoreboard composition. The title
contains the play description; the scoreboard contains timing, the supplied
Week 1 actual coverage call, and the completed middle-field shell result.
"""

from __future__ import annotations

import ast
import copy

import numpy as np
import pandas as pd

from constants import *
from libraries import *


QB_EVENTS = ["pass_forward", "pass_event", "qb_sack", "qb_strip_sack", "run"]
DOWN_ORDINALS = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}

field = patches.Rectangle(
    (0, 0),
    FIELD_LENGTH * SCALE,
    FIELD_WIDTH * SCALE,
    linewidth=0.1,
    edgecolor="white",
    facecolor="green",
    zorder=0,
)

endzone1 = patches.Rectangle(
    (0, 0),
    10 * SCALE,
    FIELD_WIDTH * SCALE,
    linewidth=0.1,
    edgecolor="white",
    facecolor="orange",
    zorder=1,
)

endzone2 = patches.Rectangle(
    ((FIELD_LENGTH - 10) * SCALE, 0),
    10 * SCALE,
    FIELD_WIDTH * SCALE,
    linewidth=0.1,
    edgecolor="white",
    facecolor="orange",
    zorder=1,
)


def get_event_frames(sample_play):
    """Return ball-snap and first QB-event frame IDs for a one-play DataFrame."""
    snap_frames = sample_play.loc[
        sample_play["event"].eq("ball_snap"),
        "frameId",
    ]

    event_frames = sample_play.loc[
        sample_play["event"].isin(QB_EVENTS),
        "frameId",
    ]

    if snap_frames.empty:
        raise ValueError("sample_play must contain a ball_snap frame.")

    if event_frames.empty:
        raise ValueError("sample_play must contain a QB event frame.")

    return int(snap_frames.min()), int(event_frames.min())


def _seconds_between(t1, t2):
    return round(
        (
            pd.to_datetime(t1, format=TIME_FMT)
            - pd.to_datetime(t2, format=TIME_FMT)
        ).total_seconds(),
        2,
    )


def _teams(sample_play_info):
    possession = sample_play_info["possessionTeam"].iloc[0]
    home = sample_play_info["homeTeamAbbr"].iloc[0]
    away = sample_play_info["visitorTeamAbbr"].iloc[0]
    is_home_offense = possession == home

    return {
        "home": home,
        "away": away,
        "offense_team": home if is_home_offense else away,
        "defense_team": away if is_home_offense else home,
        "offense_tracking_team": "home" if is_home_offense else "away",
        "defense_tracking_team": "away" if is_home_offense else "home",
    }


def _value(sample_play_info, column, default=np.nan):
    if sample_play_info.empty or column not in sample_play_info.columns:
        return default

    value = sample_play_info[column].iloc[0]

    return default if pd.isna(value) else value


def _format_game_clock(value):
    if value is None or pd.isna(value):
        return "—"

    parts = str(value).split(":")

    return ":".join(parts[:2]) if len(parts) >= 2 else str(value)


def _as_id_set(value):
    """Convert tuple/list/CSV-reloaded tuple text into an nflId set."""
    if value is None or (
        isinstance(value, float)
        and np.isnan(value)
    ):
        return set()

    if isinstance(value, (tuple, list, set, np.ndarray, pd.Series)):
        return {
            int(float(player_id))
            for player_id in value
            if pd.notna(player_id)
        }

    if isinstance(value, str):
        text = value.strip()

        if text in {"", "()", "[]", "{}", "nan", "None"}:
            return set()

        try:
            parsed = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            parsed = [
                part.strip()
                for part in text.strip("()[]{}").split(",")
            ]

        if not isinstance(parsed, (tuple, list, set, np.ndarray)):
            parsed = [parsed]

        return {
            int(float(player_id))
            for player_id in parsed
            if pd.notna(player_id)
            and str(player_id).strip()
        }

    return {int(float(value))}


def _shell_dict(shell_result):
    if shell_result is None:
        return None

    if isinstance(shell_result, pd.DataFrame):
        return (
            None
            if shell_result.empty
            else shell_result.iloc[0].to_dict()
        )

    if isinstance(shell_result, pd.Series):
        return shell_result.to_dict()

    return dict(shell_result)


def _shell_text(shell_result):
    """Always show the completed snap-to-QB-event shell result."""
    shell = _shell_dict(shell_result)

    if shell is None:
        return "Shell: unavailable"

    def state(count, label):
        if pd.isna(count) or label in {None, "unknown"}:
            return "Unknown"

        return f"{int(float(count))}-high {label}"

    return (
        "Shell: "
        f"{state(shell.get('pre_snap_shell_count'), shell.get('pre_snap_shell'))}"
        " → "
        f"{state(shell.get('post_snap_shell_count'), shell.get('post_snap_shell'))}"
    )


def build_coverage_lookup(coverage_df):
    """Build nflId-keyed behavioral labels for the selected play."""
    if (
        coverage_df is None
        or coverage_df.empty
        or "nflId" not in coverage_df.columns
    ):
        return {}

    rows = coverage_df.copy()

    if "cluster_confidence" in rows.columns:
        rows = rows.sort_values(
            "cluster_confidence",
            ascending=False,
        )

    rows = rows.drop_duplicates("nflId", keep="first")

    lookup = {}

    for _, row in rows.iterrows():
        if pd.isna(row["nflId"]):
            continue

        coverage = row.get("coverage")

        if pd.isna(coverage) or coverage is None:
            coverage = row.get(
                "coverage_role",
                "not_coverage_candidate",
            )

        target = row.get("dominant_receiver_name")

        lookup[int(row["nflId"])] = {
            "coverage": str(coverage),
            "target": (
                None
                if pd.isna(target)
                else str(target)
            ),
            "confidence": row.get(
                "cluster_confidence",
                np.nan,
            ),
        }

    return lookup


def coverage_annotation(info, show_confidence=False):
    """Format defender labels.

    `vs <receiver>` is intentionally shown only for man-like and hybrid/unknown
    rows. Zone defenders retain a pure `ZONE` label because their dominant
    receiver is a behavioral proximity relationship, not an assignment claim.
    """
    if not info:
        return None

    coverage = info.get(
        "coverage",
        "not_coverage_candidate",
    )

    label = COVERAGE_SHORT_LABELS.get(
        coverage,
        str(coverage).upper(),
    )

    target = info.get("target")

    if target and coverage in {
        "man_like",
        "hybrid_or_unknown",
    }:
        label = f"{label}\nvs {target}"

    confidence = info.get("confidence", np.nan)

    if show_confidence and pd.notna(confidence):
        label = f"{label}\n{confidence:.0%}"

    return label


def _nearest_offense_label(
    sample_frame,
    defender_row,
    offense_tracking_team,
):
    """Return the closest non-QB offensive player at the displayed frame.

    This is display-only fallback context. It is used only when the behavioral
    model has no dominant receiver label, so no defender is visually left
    unexplained merely because its clustering row was unavailable.
    """
    offense = sample_frame.loc[
        sample_frame["team"].eq(offense_tracking_team)
        & sample_frame["position"].ne("QB")
        & sample_frame["nflId"].notna(),
        ["displayName", "x", "y"],
    ].copy()

    if offense.empty:
        return None

    distance = np.hypot(
        offense["x"] - defender_row["x"],
        offense["y"] - defender_row["y"],
    )

    nearest = offense.loc[
        distance.idxmin(),
        "displayName",
    ]

    return (
        None
        if pd.isna(nearest)
        else str(nearest)
    )


def _frame_elapsed_seconds(sample_frame, snap_time):
    football_time = sample_frame.loc[
        sample_frame["team"].eq("football"),
        "time",
    ]

    return (
        0.0
        if football_time.empty
        else _seconds_between(
            football_time.iloc[0],
            snap_time,
        )
    )


def _qb_event_elapsed_seconds(
    sample_play,
    qb_event_frame,
    snap_time,
):
    event_time = sample_play.loc[
        sample_play["frameId"].eq(qb_event_frame)
        & sample_play["team"].eq("football"),
        "time",
    ]

    return (
        np.nan
        if event_time.empty
        else _seconds_between(
            event_time.iloc[0],
            snap_time,
        )
    )


def _scoreboard_text(
    sample_play_info,
    teams,
    frame_elapsed,
    qb_event_elapsed,
    frame_id,
    qb_event_frame,
    actual_coverage,
    shell_result,
):
    quarter = _value(
        sample_play_info,
        "quarter",
        "—",
    )

    down = _value(
        sample_play_info,
        "down",
        np.nan,
    )

    yards_to_go = _value(
        sample_play_info,
        "yardsToGo",
        np.nan,
    )

    visitor_score = _value(
        sample_play_info,
        "preSnapVisitorScore",
        "—",
    )

    home_score = _value(
        sample_play_info,
        "preSnapHomeScore",
        "—",
    )

    game_clock = _format_game_clock(
        _value(
            sample_play_info,
            "gameClock",
            "—",
        )
    )

    if (
        pd.notna(down)
        and int(down) in DOWN_ORDINALS
        and pd.notna(yards_to_go)
    ):
        down_distance = (
            f"{DOWN_ORDINALS[int(down)]} "
            f"& {int(yards_to_go)}"
        )
    else:
        down_distance = "Down/distance unavailable"

    event_line = (
        f"QB event: {qb_event_elapsed:.2f}s"
        if (
            frame_id >= qb_event_frame
            and pd.notna(qb_event_elapsed)
        )
        else "QB event: pending"
    )

    actual_line = (
        f"Actual Coverage: {actual_coverage}"
        if (
            actual_coverage is not None
            and pd.notna(actual_coverage)
            and str(actual_coverage).strip()
        )
        else "Actual Coverage: unavailable"
    )

    return "\n".join(
        [
            f"{teams['away']} vs {teams['home']}",
            f"{visitor_score} - {home_score}",
            f"Q{quarter}  {game_clock}",
            down_distance,
            "",
            f"Since snap: {frame_elapsed:.2f}s",
            event_line,
            "",
            actual_line,
            _shell_text(shell_result),
        ]
    )


def _draw_field(ax):
    ax.add_patch(copy.copy(field))
    ax.add_patch(copy.copy(endzone1))
    ax.add_patch(copy.copy(endzone2))

    ax.set_xlim(0, FIELD_LENGTH * SCALE)
    ax.set_ylim(0, FIELD_WIDTH * SCALE)
    ax.set_xticks([])
    ax.set_yticks([])

    for yard_line in range(10, FIELD_LENGTH - 9):
        if yard_line % 5 != 0:
            for hash_y in (
                HASH_DIST * SCALE,
                (FIELD_WIDTH - HASH_DIST) * SCALE,
            ):
                ax.add_patch(
                    patches.Rectangle(
                        (
                            yard_line * SCALE,
                            hash_y,
                        ),
                        SCALE / 9.0,
                        2 * SCALE / 3.0,
                        linewidth=0.1,
                        edgecolor="white",
                        facecolor="white",
                        zorder=1,
                    )
                )
        else:
            ax.axvline(
                x=yard_line * SCALE,
                linestyle="--",
                color="white",
                linewidth=1 * SCALE,
                zorder=1,
            )

        if (
            yard_line % 10 == 0
            and 10 < yard_line < 110
        ):
            label = str(
                min(
                    yard_line - 10,
                    110 - yard_line,
                )
            )

            ax.text(
                yard_line * SCALE,
                0,
                label,
                color="white",
                fontsize=24 * SCALE,
                ha="center",
                va="bottom",
            )

            ax.text(
                yard_line * SCALE,
                FIELD_WIDTH * 0.9 * SCALE,
                label,
                color="white",
                fontsize=24 * SCALE,
                ha="center",
                va="bottom",
            )


def draw_play(
    frame_id,
    fig,
    ax,
    sample_play,
    sample_play_info,
    coverage_df=None,
    shell_result=None,
    show_coverage_labels=True,
    show_confidence=False,
    actual_coverage=None,
):
    """Draw one tracking frame in the notebook's field/scoreboard layout."""
    ax.cla()

    sample_frame = sample_play.loc[
        sample_play["frameId"].eq(frame_id)
    ].copy()

    if sample_frame.empty:
        raise ValueError(
            f"frame_id={frame_id} "
            "is not present in sample_play."
        )

    snap_frame, qb_event_frame = get_event_frames(
        sample_play
    )

    teams = _teams(sample_play_info)

    play_direction = sample_frame[
        "playDirection"
    ].iloc[0]

    direction = -1 if play_direction == "left" else 1

    snap_time_rows = sample_play.loc[
        sample_play["frameId"].eq(snap_frame)
        & sample_play["team"].eq("football"),
        "time",
    ]

    if snap_time_rows.empty:
        raise ValueError(
            "Could not find football timestamp "
            "at ball_snap."
        )

    snap_time = snap_time_rows.iloc[0]

    frame_elapsed = _frame_elapsed_seconds(
        sample_frame,
        snap_time,
    )

    qb_event_elapsed = _qb_event_elapsed_seconds(
        sample_play,
        qb_event_frame,
        snap_time,
    )

    shell = _shell_dict(shell_result)

    pre_shell_ids = _as_id_set(
        None
        if shell is None
        else shell.get("pre_snap_deep_defender_ids")
    )

    post_shell_ids = _as_id_set(
        None
        if shell is None
        else shell.get("post_snap_deep_defender_ids")
    )

    coverage_lookup = build_coverage_lookup(
        coverage_df
    )

    _draw_field(ax)

    play_description = _value(
        sample_play_info,
        "playDescription",
        "",
    )

    if play_description:
        ax.set_title(
            play_description,
            wrap=True,
            fontsize=12 * SCALE,
            pad=12,
        )

    left_endzone_team = (
        teams["defense_team"]
        if play_direction == "left"
        else teams["offense_team"]
    )

    right_endzone_team = (
        teams["offense_team"]
        if play_direction == "left"
        else teams["defense_team"]
    )

    ax.text(
        5 * SCALE,
        FIELD_WIDTH * 0.5 * SCALE,
        left_endzone_team,
        color="black",
        fontsize=24 * SCALE,
        ha="center",
        va="center",
        rotation=90,
    )

    ax.text(
        (FIELD_LENGTH - 5) * SCALE,
        FIELD_WIDTH * 0.5 * SCALE,
        right_endzone_team,
        color="black",
        fontsize=24 * SCALE,
        ha="center",
        va="center",
        rotation=-90,
    )

    football = sample_frame.loc[
        sample_frame["team"].eq("football")
    ]

    football_x = (
        football["x"].median()
        if not football.empty
        else np.nan
    )

    snap_football = sample_play.loc[
        sample_play["frameId"].eq(snap_frame)
        & sample_play["team"].eq("football"),
        "x",
    ]

    line_of_scrimmage = (
        snap_football.median()
        if not snap_football.empty
        else football_x
    )

    yards_to_go = _value(
        sample_play_info,
        "yardsToGo",
        np.nan,
    )

    if pd.notna(line_of_scrimmage):
        ax.axvline(
            x=line_of_scrimmage * SCALE,
            color="black",
            linewidth=2 * SCALE,
            zorder=2,
        )

    if (
        pd.notna(line_of_scrimmage)
        and pd.notna(yards_to_go)
    ):
        ax.axvline(
            x=(
                line_of_scrimmage
                + direction * float(yards_to_go)
            ) * SCALE,
            color="yellow",
            linewidth=2 * SCALE,
            zorder=2,
        )

    scoreboard_x = (
        0
        if play_direction == "right"
        else (FIELD_LENGTH - 10) * SCALE
    )

    scoreboard_alignment = (
        "left"
        if play_direction == "right"
        else "right"
    )

    ax.text(
        scoreboard_x,
        FIELD_WIDTH * SCALE,
        _scoreboard_text(
            sample_play_info=sample_play_info,
            teams=teams,
            frame_elapsed=frame_elapsed,
            qb_event_elapsed=qb_event_elapsed,
            frame_id=frame_id,
            qb_event_frame=qb_event_frame,
            actual_coverage=actual_coverage,
            shell_result=shell,
        ),
        color="black",
        fontsize=6 * SCALE,
        ha=scoreboard_alignment,
        va="top",
        zorder=20,
        bbox={
            "facecolor": "white",
            "alpha": 0.88,
            "edgecolor": "black",
            "pad": 0.45,
        },
    )

    for _, entry in sample_frame.iterrows():
        x_pos = entry["x"] * SCALE
        y_pos = entry["y"] * SCALE

        nfl_id = entry["nflId"]
        jersey_number = entry.get(
            "jerseyNumber",
            np.nan,
        )

        orientation = entry.get("o", np.nan)
        player_direction = entry.get("dir", np.nan)

        if (
            entry["team"] == "football"
            or pd.isna(nfl_id)
            or pd.isna(jersey_number)
        ):
            angle = (
                0
                if pd.isna(orientation)
                else orientation - 90
            )

            ax.add_patch(
                patches.Ellipse(
                    (x_pos, y_pos),
                    width=1 * SCALE,
                    height=0.5 * SCALE,
                    color="brown",
                    angle=angle,
                    lw=1,
                    zorder=5,
                )
            )

            continue

        player_id = int(nfl_id)

        is_offense = (
            entry["team"]
            == teams["offense_tracking_team"]
        )

        info = (
            coverage_lookup.get(player_id)
            if not is_offense
            else None
        )

        if is_offense:
            circle_color = "red"
            text_color = "black"
            circle_text = str(int(jersey_number))
        else:
            circle_color = (
                COVERAGE_COLORS.get(
                    info.get("coverage"),
                    "blue",
                )
                if info
                else "blue"
            )

            text_color = "white"
            circle_text = str(entry["position"])

        ax.add_patch(
            patches.Circle(
                (x_pos, y_pos),
                radius=1.2 * SCALE,
                color=circle_color,
                ec="black",
                lw=1,
                zorder=5,
            )
        )

        if (
            not is_offense
            and frame_id == snap_frame
            and player_id in pre_shell_ids
        ):
            ax.add_patch(
                patches.Circle(
                    (x_pos, y_pos),
                    radius=1.63 * SCALE,
                    fill=False,
                    edgecolor="gold",
                    linewidth=2.4,
                    zorder=9,
                )
            )

        if (
            not is_offense
            and frame_id == qb_event_frame
            and player_id in post_shell_ids
        ):
            ax.add_patch(
                patches.Circle(
                    (x_pos, y_pos),
                    radius=1.63 * SCALE,
                    fill=False,
                    edgecolor="purple",
                    linewidth=2.4,
                    zorder=9,
                )
            )

        if pd.notna(orientation):
            cone_length = 4 * SCALE
            cone_width = 2.4 * SCALE

            dx = cone_length * np.cos(
                np.radians(90 - orientation)
            )

            dy = cone_length * np.sin(
                np.radians(90 - orientation)
            )

            ax.add_patch(
                patches.FancyArrow(
                    x_pos + dx,
                    y_pos + dy,
                    -dx,
                    -dy,
                    width=0.01,
                    head_width=cone_width,
                    head_length=cone_length,
                    length_includes_head=True,
                    color=circle_color,
                    alpha=0.6,
                    zorder=3,
                    ec=None,
                )
            )

        if pd.notna(player_direction):
            ax.arrow(
                x_pos,
                y_pos,
                2 * SCALE * np.cos(
                    np.radians(90 - player_direction)
                ),
                2 * SCALE * np.sin(
                    np.radians(90 - player_direction)
                ),
                head_width=0.5 * SCALE,
                head_length=0.5 * SCALE,
                fc=circle_color,
                ec=circle_color,
                zorder=6,
            )

        ax.text(
            x_pos,
            y_pos,
            circle_text,
            color=text_color,
            fontsize=8 * SCALE,
            ha="center",
            va="center",
            zorder=7,
        )

        if (
            not is_offense
            and show_coverage_labels
        ):
            annotation = coverage_annotation(
                info,
                show_confidence=show_confidence,
            )

            # A missing model row should not make an obvious nearby
            # alignment appear unguarded in the display. This fallback
            # is not a model prediction and is explicitly labeled as
            # proximity only.
            if annotation is None:
                nearest = _nearest_offense_label(
                    sample_frame=sample_frame,
                    defender_row=entry,
                    offense_tracking_team=teams[
                        "offense_tracking_team"
                    ],
                )

                annotation = (
                    f"UNLABELED\nnear {nearest}"
                    if nearest
                    else "UNLABELED"
                )

            ax.text(
                x_pos + (5 * SCALE * -direction),
                y_pos,
                annotation,
                color="black",
                fontsize=6 * SCALE,
                ha="center",
                va="center",
                zorder=10,
                bbox={
                    "facecolor": "white",
                    "alpha": 0.80,
                    "edgecolor": circle_color,
                    "pad": 0.25,
                },
            )

    legend_items = [
        ("MAN", MAN_COLOR),
        ("ZONE", ZONE_COLOR),
        ("HYBRID", HYBRID_COLOR),
        ("RUSH", RUSH_COLOR),
    ]

    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=color,
            label=label,
        )
        for label, color in legend_items
    ]

    ax.legend(
        handles=handles,
        loc="lower right",
        fontsize=6 * SCALE,
        framealpha=0.85,
        markerscale=1,
        handlelength=1,
    )

    fig.tight_layout()

    return copy.deepcopy(
        FigureCanvasAgg(fig)
    )
