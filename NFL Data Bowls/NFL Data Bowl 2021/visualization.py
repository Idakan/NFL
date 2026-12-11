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
from matplotlib.collections import LineCollection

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
    offense_frame,
    defender_row,
):
    """Return the closest non-QB offensive player at the displayed frame.

    This is display-only fallback context. It is used only when the behavioral
    model has no dominant receiver label, so no defender is visually left
    unexplained merely because its clustering row was unavailable.
    """
    if offense_frame.empty:
        return None

    distance = np.hypot(
        offense_frame["x"].to_numpy() - defender_row["x"],
        offense_frame["y"].to_numpy() - defender_row["y"],
    )

    nearest = offense_frame["displayName"].iloc[distance.argmin()]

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


def _transform_point(x, y, orientation, play_direction):
    if orientation == "horizontal":
        return x * SCALE, y * SCALE

    field_y = (
        FIELD_LENGTH - x
        if play_direction == "right"
        else x
    )
    return y * SCALE, field_y * SCALE


def _transform_vector(dx, dy, orientation, play_direction):
    if orientation == "horizontal":
        return dx, dy

    return (
        dy,
        -dx if play_direction == "right" else dx,
    )


def _draw_field(ax, orientation="horizontal", play_direction="right"):
    if orientation == "horizontal":
        ax.add_patch(copy.copy(field))
        ax.add_patch(copy.copy(endzone1))
        ax.add_patch(copy.copy(endzone2))
        field_width = FIELD_LENGTH
        field_height = FIELD_WIDTH
    else:
        ax.add_patch(
            patches.Rectangle(
                (0, 0),
                FIELD_WIDTH * SCALE,
                FIELD_LENGTH * SCALE,
                linewidth=0.1,
                edgecolor="white",
                facecolor="green",
                zorder=0,
            )
        )
        ax.add_patch(
            patches.Rectangle(
                (0, 0),
                FIELD_WIDTH * SCALE,
                10 * SCALE,
                linewidth=0.1,
                edgecolor="white",
                facecolor="orange",
                zorder=1,
            )
        )
        ax.add_patch(
            patches.Rectangle(
                (0, (FIELD_LENGTH - 10) * SCALE),
                FIELD_WIDTH * SCALE,
                10 * SCALE,
                linewidth=0.1,
                edgecolor="white",
                facecolor="orange",
                zorder=1,
            )
        )
        field_width = FIELD_WIDTH
        field_height = FIELD_LENGTH

    ax.set_xlim(0, field_width * SCALE)
    ax.set_ylim(0, field_height * SCALE)
    ax.set_aspect(
        "auto" if orientation == "horizontal" else 0.9,
        adjustable="box",
    )
    ax.set_xticks([])
    ax.set_yticks([])

    yard_lines = []
    hash_marks = []
    for yard_line in range(10, FIELD_LENGTH - 9):
        if yard_line % 5 != 0:
            for hash_y in (
                HASH_DIST,
                FIELD_WIDTH - HASH_DIST,
            ):
                if orientation == "horizontal":
                    hash_marks.append(
                        [
                            (yard_line * SCALE, hash_y * SCALE),
                            (
                                yard_line * SCALE,
                                (hash_y + 2 / 3) * SCALE,
                            ),
                        ]
                    )
                else:
                    _, mark_y = _transform_point(
                        yard_line + 1 / 18,
                        hash_y,
                        orientation,
                        play_direction,
                    )
                    hash_marks.append(
                        [
                            (hash_y * SCALE, mark_y),
                            (
                                (hash_y + 2 / 3) * SCALE,
                                mark_y,
                            ),
                        ]
                    )
        else:
            if orientation == "horizontal":
                yard_lines.append(
                    [
                        (yard_line * SCALE, 0),
                        (
                            yard_line * SCALE,
                            FIELD_WIDTH * SCALE,
                        ),
                    ]
                )
            else:
                _, line_y = _transform_point(
                    yard_line,
                    0,
                    orientation,
                    play_direction,
                )
                yard_lines.append(
                    [
                        (0, line_y),
                        (FIELD_WIDTH * SCALE, line_y),
                    ]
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

            if orientation == "horizontal":
                label_positions = (
                    (yard_line * SCALE, 0),
                    (
                        yard_line * SCALE,
                        FIELD_WIDTH * 0.9 * SCALE,
                    ),
                )
                for label_x, label_y in label_positions:
                    ax.text(
                        label_x,
                        label_y,
                        label,
                        color="white",
                        fontsize=24 * SCALE,
                        ha="center",
                        va="bottom",
                    )
            else:
                _, label_y = _transform_point(
                    yard_line,
                    0,
                    orientation,
                    play_direction,
                )
                for label_x in (
                    FIELD_WIDTH * 0.1 * SCALE,
                    FIELD_WIDTH * 0.9 * SCALE,
                ):
                    ax.text(
                        label_x,
                        label_y,
                        label,
                        color="white",
                        fontsize=24 * SCALE,
                        ha="center",
                        va="center",
                    )

    ax.add_collection(
        LineCollection(
            hash_marks,
            colors="white",
            linewidths=1 * SCALE,
            zorder=1,
        )
    )
    ax.add_collection(
        LineCollection(
            yard_lines,
            colors="white",
            linestyles="dashed",
            linewidths=1 * SCALE,
            zorder=1,
        )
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
    orientation="horizontal",
):
    """Draw one frame horizontally or with the offense at the top."""
    if orientation not in {"horizontal", "topdown"}:
        raise ValueError(
            "orientation must be 'horizontal' or 'topdown'."
        )

    ax.cla()

    sample_frame = sample_play.loc[
        sample_play["frameId"].eq(frame_id)
    ]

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
    if orientation == "topdown":
        width, height = fig.get_size_inches()
        if width > height:
            fig.set_size_inches(height, width)
    elif fig.get_figheight() > fig.get_figwidth():
        fig.set_size_inches(
            fig.get_figheight(),
            fig.get_figwidth(),
        )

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
    offense_frame = sample_frame.loc[
        sample_frame["team"].eq(teams["offense_tracking_team"])
        & sample_frame["position"].ne("QB")
        & sample_frame["nflId"].notna(),
        ["displayName", "x", "y"],
    ]

    _draw_field(
        ax,
        orientation=orientation,
        play_direction=play_direction,
    )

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

    if orientation == "horizontal":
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
    else:
        ax.text(
            FIELD_WIDTH * 0.5 * SCALE,
            (FIELD_LENGTH - 5) * SCALE,
            teams["offense_team"],
            color="black",
            fontsize=24 * SCALE,
            ha="center",
            va="center",
        )

        ax.text(
            FIELD_WIDTH * 0.5 * SCALE,
            5 * SCALE,
            teams["defense_team"],
            color="black",
            fontsize=24 * SCALE,
            ha="center",
            va="center",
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
        los_x, los_y = _transform_point(
            line_of_scrimmage,
            0,
            orientation,
            play_direction,
        )
        if orientation == "horizontal":
            ax.axvline(
                x=los_x,
                color="black",
                linewidth=2 * SCALE,
                zorder=2,
            )
        else:
            ax.axhline(
                y=los_y,
                color="black",
                linewidth=2 * SCALE,
                zorder=2,
            )

    if (
        pd.notna(line_of_scrimmage)
        and pd.notna(yards_to_go)
    ):
        first_down_x, first_down_y = _transform_point(
            line_of_scrimmage + direction * float(yards_to_go),
            0,
            orientation,
            play_direction,
        )
        if orientation == "horizontal":
            ax.axvline(
                x=first_down_x,
                color="yellow",
                linewidth=2 * SCALE,
                zorder=2,
            )
        else:
            ax.axhline(
                y=first_down_y,
                color="yellow",
                linewidth=2 * SCALE,
                zorder=2,
            )

    if orientation == "horizontal":
        scoreboard_x = (
            0
            if play_direction == "right"
            else (FIELD_LENGTH - 10) * SCALE
        )
        scoreboard_y = FIELD_WIDTH * SCALE
        scoreboard_alignment = (
            "left"
            if play_direction == "right"
            else "right"
        )
    else:
        scoreboard_x = 0
        scoreboard_y = FIELD_LENGTH * SCALE
        scoreboard_alignment = "left"

    ax.text(
        scoreboard_x,
        scoreboard_y,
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
        x_pos, y_pos = _transform_point(
            entry["x"],
            entry["y"],
            orientation,
            play_direction,
        )

        nfl_id = entry["nflId"]
        jersey_number = entry.get(
            "jerseyNumber",
            np.nan,
        )

        player_orientation = entry.get("o", np.nan)
        player_direction = entry.get("dir", np.nan)

        if (
            entry["team"] == "football"
            or pd.isna(nfl_id)
            or pd.isna(jersey_number)
        ):
            angle = 0
            if pd.notna(player_orientation):
                if orientation == "horizontal":
                    angle = player_orientation - 90
                else:
                    dx, dy = _transform_vector(
                        np.cos(np.radians(90 - player_orientation)),
                        np.sin(np.radians(90 - player_orientation)),
                        orientation,
                        play_direction,
                    )
                    angle = np.degrees(np.arctan2(dy, dx))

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

        if pd.notna(player_orientation):
            cone_length = 4 * SCALE
            cone_width = 2.4 * SCALE

            dx, dy = _transform_vector(
                cone_length * np.cos(
                    np.radians(90 - player_orientation)
                ),
                cone_length * np.sin(
                    np.radians(90 - player_orientation)
                ),
                orientation,
                play_direction,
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
                *_transform_vector(
                    2 * SCALE * np.cos(
                        np.radians(90 - player_direction)
                    ),
                    2 * SCALE * np.sin(
                        np.radians(90 - player_direction)
                    ),
                    orientation,
                    play_direction,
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
                    offense_frame=offense_frame,
                    defender_row=entry,
                )

                annotation = (
                    f"UNLABELED\nnear {nearest}"
                    if nearest
                    else "UNLABELED"
                )

            ax.text(
                *_transform_point(
                    entry["x"] + (5 * -direction),
                    entry["y"],
                    orientation,
                    play_direction,
                ),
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


def update_animation_frame(i, frames, image_artist, canvas):
    image_artist.set_data(frames[i])
    canvas.draw_idle()
