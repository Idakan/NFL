"""Play-level middle-field shell classification for NFL tracking data.

This module intentionally answers a narrow structural question:

* Is the middle of the field closed (MOFC / 1-high) or open (MOFO / 2-high)
  at ball snap and by the pass event?

Only central deep defenders count toward the high-safety shell. Outside deep
corner defenders are retained separately for audit and visualization but never
change the MOFC/MOFO count. The output is play-level context; it is not an
input to the defender-level coverage GMM.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from constants import DEFENSIVE_POSITIONS, FIELD_WIDTH


MIDDLE_FIELD_MIN_Y = FIELD_WIDTH * 0.25
MIDDLE_FIELD_MAX_Y = FIELD_WIDTH * 0.75

# The largest separation between ordered central defender depths must meet this
# threshold before a 1- or 2-high shell is assigned.
MIN_PRE_SNAP_DEPTH_GAP = 2.0
MIN_POST_SNAP_DEPTH_GAP = 1.5

# At the pass event, a central defender must still be at least this far beyond
# the snap LOS to be eligible as a deep-shell defender.
MIN_POST_SNAP_DEEP_DEPTH = 4.0

# Shell classification is deliberately restricted to the conventional 1-high
# vs 2-high distinction. Any split implying 3+ central deep defenders remains
# unclassified rather than being forced into MOFO.
MAX_SHELL_DEEP_DEFENDERS = 2


@dataclass(frozen=True)
class DeepShellResult:
    shell_count: float
    shell: str
    deep_ids: tuple[int, ...]
    deep_names: tuple[str, ...]
    outside_ids: tuple[int, ...]
    outside_names: tuple[str, ...]
    max_gap: float
    quality_flag: str


def _empty_shell_result(quality_flag: str) -> DeepShellResult:
    return DeepShellResult(
        shell_count=np.nan,
        shell="unknown",
        deep_ids=(),
        deep_names=(),
        outside_ids=(),
        outside_names=(),
        max_gap=np.nan,
        quality_flag=quality_flag,
    )


def _event_frame(play_df: pd.DataFrame, event_name: str) -> int | None:
    frames = play_df.loc[play_df["event"].eq(event_name), "frameId"]
    return None if frames.empty else int(frames.min())


def _football_x(frame_df: pd.DataFrame) -> float | None:
    football = frame_df.loc[frame_df["team"].eq("football")]

    if football.empty and "position" in frame_df:
        football = frame_df.loc[
            frame_df["position"].astype(str).str.lower().eq("football")
        ]

    if football.empty and "displayName" in frame_df:
        football = frame_df.loc[
            frame_df["displayName"].astype(str).str.lower().eq("football")
        ]

    if football.empty:
        football = frame_df.loc[frame_df["nflId"].isna()]

    return None if football.empty else float(football["x"].median())


def _defenders(frame_df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "gameId",
        "playId",
        "nflId",
        "displayName",
        "position",
        "playDirection",
        "x",
        "y",
    ]

    return (
        frame_df.loc[
            frame_df["position"].isin(DEFENSIVE_POSITIONS)
            & frame_df["nflId"].notna(),
            columns,
        ]
        .drop_duplicates("nflId")
        .copy()
    )


def _format_names(names: tuple[str, ...]) -> str:
    return ", ".join(names)


def _sorted_player_tuple(defenders: pd.DataFrame) -> tuple[tuple[int, ...], tuple[str, ...]]:
    if defenders.empty:
        return (), ()

    players = defenders.sort_values("displayName", kind="stable")
    return (
        tuple(players["nflId"].astype(int)),
        tuple(players["displayName"].astype(str)),
    )


def _central_and_outside(defenders: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split defenders by field width without deleting positional information.

    Central defenders are the only candidates for the 1-high/2-high shell.
    Outside defenders are returned for auditing and visualization, where they
    represent deep corners or other boundary defenders that may be structurally
    deep but should not alter the middle-field-open/closed decision.
    """
    central = defenders.loc[
        defenders["y"].between(MIDDLE_FIELD_MIN_Y, MIDDLE_FIELD_MAX_Y)
    ].copy()
    outside = defenders.loc[
        ~defenders["y"].between(MIDDLE_FIELD_MIN_Y, MIDDLE_FIELD_MAX_Y)
    ].copy()
    return central, outside


def _sort_deepest_first(
    defenders: pd.DataFrame,
    depth_column: str,
) -> pd.DataFrame:
    """Sort raw x by play direction and normalized depth descending."""
    if defenders.empty:
        return defenders.copy()

    if depth_column == "x":
        ascending = defenders["playDirection"].iloc[0] == "left"
    else:
        # depth_from_los is already direction-normalized:
        # larger values always mean deeper into the defensive field.
        ascending = False

    return (
        defenders
        .sort_values(
            depth_column,
            ascending=ascending,
            kind="stable",
        )
        .reset_index(drop=True)
    )


def _classify_deep_shell(
    central_defenders: pd.DataFrame,
    outside_defenders: pd.DataFrame,
    depth_column: str,
    min_gap: float,
) -> DeepShellResult:
    outside_ids, outside_names = _sorted_player_tuple(outside_defenders)

    if len(central_defenders) < 2:
        result = _empty_shell_result("insufficient_central_defenders")
        return DeepShellResult(
            shell_count=result.shell_count,
            shell=result.shell,
            deep_ids=result.deep_ids,
            deep_names=result.deep_names,
            outside_ids=outside_ids,
            outside_names=outside_names,
            max_gap=result.max_gap,
            quality_flag=result.quality_flag,
        )

    ordered = _sort_deepest_first(central_defenders, depth_column)
    gaps = ordered[depth_column].diff().abs().iloc[1:]

    if gaps.empty:
        result = _empty_shell_result("no_depth_gap")
        return DeepShellResult(
            shell_count=result.shell_count,
            shell=result.shell,
            deep_ids=result.deep_ids,
            deep_names=result.deep_names,
            outside_ids=outside_ids,
            outside_names=outside_names,
            max_gap=result.max_gap,
            quality_flag=result.quality_flag,
        )

    max_gap = float(gaps.max())
    split_index = int(gaps.idxmax())
    deep_count = split_index

    if max_gap < min_gap:
        return DeepShellResult(
            shell_count=np.nan,
            shell="unknown",
            deep_ids=(),
            deep_names=(),
            outside_ids=outside_ids,
            outside_names=outside_names,
            max_gap=max_gap,
            quality_flag="no_meaningful_depth_split",
        )

    if deep_count not in {1, 2}:
        return DeepShellResult(
            shell_count=np.nan,
            shell="unknown",
            deep_ids=(),
            deep_names=(),
            outside_ids=outside_ids,
            outside_names=outside_names,
            max_gap=max_gap,
            quality_flag="nonstandard_deep_count",
        )

    deep = ordered.iloc[:deep_count].copy()
    deep_ids, deep_names = _sorted_player_tuple(deep)

    return DeepShellResult(
        shell_count=float(deep_count),
        shell="MOFC" if deep_count == 1 else "MOFO",
        deep_ids=deep_ids,
        deep_names=deep_names,
        outside_ids=outside_ids,
        outside_names=outside_names,
        max_gap=max_gap,
        quality_flag="ok",
    )


def _pre_snap_shell(snap_df: pd.DataFrame) -> DeepShellResult:
    defenders = _defenders(snap_df)
    central, outside = _central_and_outside(defenders)
    return _classify_deep_shell(
        central_defenders=central,
        outside_defenders=outside,
        depth_column="x",
        min_gap=MIN_PRE_SNAP_DEPTH_GAP,
    )


def _post_snap_shell(snap_df: pd.DataFrame, pass_df: pd.DataFrame) -> DeepShellResult:
    snap_defenders = _defenders(snap_df)
    los_x = _football_x(snap_df)

    if snap_defenders.empty:
        return _empty_shell_result("no_snap_defenders")

    if los_x is None:
        return _empty_shell_result("missing_snap_los")

    pass_locations = (
        pass_df.loc[
            pass_df["nflId"].isin(snap_defenders["nflId"]),
            ["nflId", "x", "y"],
        ]
        .drop_duplicates("nflId")
        .rename(columns={"x": "pass_event_x", "y": "pass_event_y"})
    )

    defenders = snap_defenders.merge(pass_locations, on="nflId", how="inner")

    if defenders.empty:
        return _empty_shell_result("missing_pass_event_defenders")

    defenders["depth_from_los"] = np.where(
        defenders["playDirection"].eq("right"),
        defenders["pass_event_x"] - los_x,
        los_x - defenders["pass_event_x"],
    )

    # Identify who is physically outside at the post-snap reference frame.
    central = defenders.loc[
        defenders["pass_event_y"].between(MIDDLE_FIELD_MIN_Y, MIDDLE_FIELD_MAX_Y)
        & defenders["depth_from_los"].ge(MIN_POST_SNAP_DEEP_DEPTH)
    ].copy()

    outside = defenders.loc[
        ~defenders["pass_event_y"].between(MIDDLE_FIELD_MIN_Y, MIDDLE_FIELD_MAX_Y)
        & defenders["depth_from_los"].ge(MIN_POST_SNAP_DEEP_DEPTH)
    ].copy()

    return _classify_deep_shell(
        central_defenders=central,
        outside_defenders=outside,
        depth_column="depth_from_los",
        min_gap=MIN_POST_SNAP_DEPTH_GAP,
    )


def _transition_label(pre: DeepShellResult, post: DeepShellResult) -> str:
    if pre.shell == "unknown" or post.shell == "unknown":
        return "unknown"
    return f"{int(pre.shell_count)}-high → {int(post.shell_count)}-high"


def classify_play_shell(play_df: pd.DataFrame) -> dict:
    """Classify one play at snap and first pass-event frame."""
    game_id = play_df["gameId"].iloc[0]
    play_id = play_df["playId"].iloc[0]
    snap_frame = _event_frame(play_df, "ball_snap")
    pass_frame = _event_frame(play_df, "pass_event")

    base = {
        "gameId": game_id,
        "playId": play_id,
        "ball_snap_frame": snap_frame,
        "pass_event_frame": pass_frame,
    }

    if snap_frame is None:
        return {
            **base,
            "pre_snap_shell_count": np.nan,
            "pre_snap_shell": "unknown",
            "pre_snap_deep_defender_ids": (),
            "pre_snap_deep_defenders": "",
            "pre_snap_outside_deep_defender_ids": (),
            "pre_snap_outside_deep_defenders": "",
            "pre_snap_max_gap": np.nan,
            "pre_snap_shell_quality_flag": "missing_ball_snap",
            "post_snap_shell_count": np.nan,
            "post_snap_shell": "unknown",
            "post_snap_deep_defender_ids": (),
            "post_snap_deep_defenders": "",
            "post_snap_outside_deep_defender_ids": (),
            "post_snap_outside_deep_defenders": "",
            "post_snap_max_gap": np.nan,
            "post_snap_shell_quality_flag": "missing_ball_snap",
            "shell_transition": "unknown",
        }

    snap_df = play_df.loc[play_df["frameId"].eq(snap_frame)].copy()
    pre = _pre_snap_shell(snap_df)

    if pass_frame is None:
        post = _empty_shell_result("missing_pass_event")
    else:
        pass_df = play_df.loc[play_df["frameId"].eq(pass_frame)].copy()
        post = _post_snap_shell(snap_df, pass_df)

    return {
        **base,
        "pre_snap_shell_count": pre.shell_count,
        "pre_snap_shell": pre.shell,
        "pre_snap_deep_defender_ids": pre.deep_ids,
        "pre_snap_deep_defenders": _format_names(pre.deep_names),
        "pre_snap_outside_deep_defender_ids": pre.outside_ids,
        "pre_snap_outside_deep_defenders": _format_names(pre.outside_names),
        "pre_snap_max_gap": pre.max_gap,
        "pre_snap_shell_quality_flag": pre.quality_flag,
        "post_snap_shell_count": post.shell_count,
        "post_snap_shell": post.shell,
        "post_snap_deep_defender_ids": post.deep_ids,
        "post_snap_deep_defenders": _format_names(post.deep_names),
        "post_snap_outside_deep_defender_ids": post.outside_ids,
        "post_snap_outside_deep_defenders": _format_names(post.outside_names),
        "post_snap_max_gap": post.max_gap,
        "post_snap_shell_quality_flag": post.quality_flag,
        "shell_transition": _transition_label(pre, post),
    }


def build_shell_summary(tracking_df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Return one MOFC/MOFO shell row per play.

    `post_snap_shell_count` is the core output: 1 means MOFC / 1-high and 2
    means MOFO / 2-high. Boundary defenders at depth are reported separately
    and do not affect this middle-field count.
    """
    rows = []
    grouped = tracking_df.groupby(["gameId", "playId"], sort=False)

    for index, (_, play_df) in enumerate(grouped):
        if verbose and index % 250 == 0:
            print(f"{index:,}/{grouped.ngroups:,} plays processed")
        rows.append(classify_play_shell(play_df))

    return pd.DataFrame(rows)
