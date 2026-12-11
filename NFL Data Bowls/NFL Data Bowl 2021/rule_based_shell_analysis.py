"""Rule-based pre- and post-snap defensive shell analysis."""

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from constants import FIELD_WIDTH


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

# Assumes FIELD_WIDTH is defined elsewhere, e.g. FIELD_WIDTH = 53.3
MIDDLE_FIELD_MIN = FIELD_WIDTH * 0.25
MIDDLE_FIELD_MAX = FIELD_WIDTH * 0.75

DEFENSIVE_POSITIONS = {
    "CB", "FS", "SS", "DB", "S",
    "LB", "ILB", "OLB", "MLB", "DL"
}

MAX_DEEP_DEFENDERS = 3
MIN_GAP_FOR_SHELL = 2.0


# ---------------------------------------------------------------------
# Shared pre-snap helpers
# ---------------------------------------------------------------------

def empty_deep_result():
    """
    Standard result format for no credible deep-shell defenders.

    Returns
    -------
    tuple
        (deep_defender_names, intermediate_defender_names)
    """
    return (), ()


def format_deep_results(deep_defenders, intermediate_defenders):
    """
    Return standardized sorted player-name tuples.

    Returns
    -------
    tuple
        (
            tuple of deep defender names,
            tuple of intermediate defender names
        )
    """
    deep_names = tuple(sorted(deep_defenders["displayName"].tolist()))
    intermediate_names = tuple(
        sorted(intermediate_defenders["displayName"].tolist())
    )

    return deep_names, intermediate_names


def prepare_presnap_defenders(snap_frame, use_middle_filter=True):
    """
    Prepare defensive players for pre-snap shell classification.

    Unlike the post-snap function, this applies your boundary-player
    handling logic:
      - If a defender is outside the middle-field band, remove them.
      - If nobody is outside the top/bottom boundary, remove the
        outermost defender at that sideline.

    The resulting defenders are sorted deepest-to-shallowest.

    Parameters
    ----------
    snap_frame : pd.DataFrame
        All player and football rows at the selected ball_snap frame.

    use_middle_filter : bool, default=True
        Whether to apply the boundary / middle-field logic.

    Returns
    -------
    pd.DataFrame
        Eligible defenders sorted deepest-to-shallowest.
    """
    defenders = snap_frame.loc[
        snap_frame["position"].isin(DEFENSIVE_POSITIONS)
    ].copy()

    if defenders.empty:
        return defenders

    direction = defenders["playDirection"].iloc[0]

    if use_middle_filter:
        defenders = defenders.sort_values(
            "y",
            ascending=True
        ).reset_index(drop=True)

        # Remove defenders beyond upper middle-field boundary.
        above_middle = defenders["y"] > MIDDLE_FIELD_MAX

        if above_middle.any():
            defenders = defenders.loc[~above_middle].copy()
        elif len(defenders) > 1:
            # No defender outside upper boundary:
            # remove the highest-y defender.
            defenders = defenders.iloc[:-1].copy()

        # Remove defenders beyond lower middle-field boundary.
        below_middle = defenders["y"] < MIDDLE_FIELD_MIN

        if below_middle.any():
            defenders = defenders.loc[~below_middle].copy()
        elif len(defenders) > 1:
            # No defender outside lower boundary:
            # remove the lowest-y defender.
            defenders = defenders.iloc[1:].copy()

    if defenders.empty:
        return defenders

    # Deepest first:
    # - playDirection == right: largest x is deepest.
    # - playDirection == left: smallest x is deepest.
    return (
        defenders
        .sort_values(
            "x",
            ascending=(direction == "left"),
            kind="stable"
        )
        .reset_index(drop=True)
    )


def largest_depth_gap(defenders):
    """
    Find the largest absolute gap in x between consecutive defenders.

    Input must already be sorted deepest-to-shallowest.

    Returns
    -------
    tuple
        (max_gap, split_idx)

        split_idx is the index of the final defender above the split.
    """
    if len(defenders) < 2:
        return 0.0, None

    gaps = defenders["x"].diff().abs().iloc[1:]

    if gaps.empty:
        return 0.0, None

    max_gap = gaps.max()

    # A difference at index i is between defender i-1 and defender i.
    split_idx = gaps.idxmax() - 1

    return max_gap, split_idx


def has_meaningful_depth_split(defenders, min_gap=MIN_GAP_FOR_SHELL):
    """
    Determine whether defenders have a meaningful depth separation.

    Returns
    -------
    tuple
        (has_split, max_gap, split_idx)
    """
    max_gap, split_idx = largest_depth_gap(defenders)

    return max_gap >= min_gap, max_gap, split_idx


# ---------------------------------------------------------------------
# Pre-snap deep-shell methods
# ---------------------------------------------------------------------

def get_deep_defenders_gap_method(snap_frame, use_middle_filter=True):
    """
    Pre-snap method 1:
    Split defenders at the largest depth gap.
    """
    defenders = prepare_presnap_defenders(
        snap_frame,
        use_middle_filter=use_middle_filter
    )

    if len(defenders) < 2:
        return empty_deep_result()

    has_split, _, split_idx = has_meaningful_depth_split(defenders)

    if not has_split:
        return empty_deep_result()

    deep_count = min(split_idx + 1, MAX_DEEP_DEFENDERS)

    deep_defenders = defenders.iloc[:deep_count]
    intermediate_defenders = defenders.iloc[deep_count:]

    return format_deep_results(
        deep_defenders,
        intermediate_defenders
    )


def get_deep_defenders_percentile_method(snap_frame, use_middle_filter=True):
    """
    Pre-snap method 2:
    Select defenders beyond mean depth +/- 0.5 standard deviations.

    Despite the historical function name, this is a mean/SD method,
    rather than a literal percentile method.
    """
    defenders = prepare_presnap_defenders(
        snap_frame,
        use_middle_filter=use_middle_filter
    )

    if len(defenders) < 2:
        return empty_deep_result()

    has_split, _, _ = has_meaningful_depth_split(defenders)

    if not has_split:
        return empty_deep_result()

    direction = defenders["playDirection"].iloc[0]
    mean_x = defenders["x"].mean()
    std_x = defenders["x"].std()

    if pd.isna(std_x) or std_x == 0:
        return empty_deep_result()

    if direction == "right":
        is_deep = defenders["x"] > mean_x + 0.5 * std_x
    else:
        is_deep = defenders["x"] < mean_x - 0.5 * std_x

    deep_defenders = defenders.loc[is_deep].head(MAX_DEEP_DEFENDERS)
    intermediate_defenders = defenders.loc[~is_deep]

    if deep_defenders.empty:
        return empty_deep_result()

    return format_deep_results(
        deep_defenders,
        intermediate_defenders
    )


def get_deep_defenders_kmeans_method(snap_frame, use_middle_filter=True):
    """
    Pre-snap method 3:
    Cluster defender x coordinates into shallow and deep groups.
    """
    defenders = prepare_presnap_defenders(
        snap_frame,
        use_middle_filter=use_middle_filter
    )

    if len(defenders) < 2:
        return empty_deep_result()

    has_split, _, _ = has_meaningful_depth_split(defenders)

    if not has_split:
        return empty_deep_result()

    direction = defenders["playDirection"].iloc[0]
    depths = defenders[["x"]].to_numpy()

    try:
        kmeans = KMeans(
            n_clusters=2,
            random_state=0,
            n_init=10
        ).fit(depths)

        cluster_means = kmeans.cluster_centers_.ravel()

        # Larger x is deep when offense moves right.
        # Smaller x is deep when offense moves left.
        if direction == "right":
            deep_cluster = cluster_means.argmax()
        else:
            deep_cluster = cluster_means.argmin()

        deep_defenders = (
            defenders
            .loc[kmeans.labels_ == deep_cluster]
            .head(MAX_DEEP_DEFENDERS)
        )

        intermediate_defenders = defenders.loc[
            kmeans.labels_ != deep_cluster
        ]

        if deep_defenders.empty:
            return empty_deep_result()

        return format_deep_results(
            deep_defenders,
            intermediate_defenders
        )

    except ValueError:
        return get_deep_defenders_gap_method(
            snap_frame,
            use_middle_filter=use_middle_filter
        )


METHOD_FUNCTIONS = {
    "gap": get_deep_defenders_gap_method,
    "percentile": get_deep_defenders_percentile_method,
    "kmeans": get_deep_defenders_kmeans_method
}


def classify_pre_snap_look(
    snap_frame,
    methods=("gap", "percentile", "kmeans"),
    use_middle_filter=True
):
    """
    Run one or more pre-snap deep-shell methods for one play.
    """
    unknown_methods = set(methods) - set(METHOD_FUNCTIONS)

    if unknown_methods:
        raise ValueError(
            f"Unknown method(s): {sorted(unknown_methods)}"
        )

    return {
        f"{method}_method": METHOD_FUNCTIONS[method](
            snap_frame,
            use_middle_filter=use_middle_filter
        )
        for method in methods
    }


def get_consensus(results):
    """
    Return the most common deep/intermediate assignment across methods.

    If methods tie, choose the most conservative result:
    the result with fewer deep defenders.
    """
    values = list(results.values())

    if not values:
        return empty_deep_result()

    counts = Counter(values)
    highest_count = max(counts.values())

    candidates = [
        result
        for result, count in counts.items()
        if count == highest_count
    ]

    if len(candidates) == 1:
        return candidates[0]

    return min(
        candidates,
        key=lambda result: (
            len(result[0]),  # Fewer deep defenders first.
            result[0]        # Deterministic player-name tie-break.
        )
    )


def get_pre_snap_deep_defenders(
    df,
    methods=("gap", "percentile", "kmeans"),
    use_middle_filter=True
):
    """
    Apply pre-snap deep-shell classification to every play.

    Parameters
    ----------
    df : pd.DataFrame
        Full tracking data.

    Returns
    -------
    pd.DataFrame
        One row per play containing method-level and consensus results.
    """
    results = []

    for (game_id, play_id), play_data in df.groupby(
        ["gameId", "playId"],
        sort=False
    ):
        snap_frame = play_data.loc[
            play_data["event"].eq("ball_snap")
        ].copy()

        if snap_frame.empty:
            continue

        method_results = classify_pre_snap_look(
            snap_frame,
            methods=methods,
            use_middle_filter=use_middle_filter
        )

        result_row = {
            "gameId": game_id,
            "playId": play_id,
            **{
                f"presnap_{method}_method":
                    method_results[f"{method}_method"]
                for method in methods
            },
            "presnap_consensus": get_consensus(method_results)
        }

        results.append(result_row)

    return pd.DataFrame(results)

def get_ball_snap_frame(play_data):
    """
    Return all rows at the canonical ball-snap frame for one play.
    """
    snap_frame_ids = play_data.loc[
        play_data["event"].eq("ball_snap"),
        "frameId"
    ]

    if snap_frame_ids.empty:
        return play_data.iloc[0:0].copy()

    snap_frame_id = snap_frame_ids.min()

    return play_data.loc[
        play_data["frameId"].eq(snap_frame_id)
    ].copy()


def get_pass_event_frame(play_data):
    """
    Return all rows at the earliest pass-event frame for one play.
    """
    pass_event_frame_ids = play_data.loc[
        play_data["event"].eq("pass_event"),
        "frameId"
    ]

    if pass_event_frame_ids.empty:
        return play_data.iloc[0:0].copy()

    pass_event_frame_id = pass_event_frame_ids.min()

    return play_data.loc[
        play_data["frameId"].eq(pass_event_frame_id)
    ].copy()


def get_defender_depths_postsnap(play_data, use_middle_filter=True):
    """
    For one play:

    1. Identify eligible defenders at ball_snap.
    2. Optionally retain only defenders whose ball_snap y coordinate is
       in the middle-field interval.
    3. Find those exact defenders at the first pass_event frame.
    4. Calculate pass-event depth relative to the football.
    5. Rank the eligible defenders by pass-event depth.

    Parameters
    ----------
    play_data : pd.DataFrame
        Full tracking rows for one (gameId, playId).

    Returns
    -------
    pd.DataFrame
        Eligible defenders at pass_event with:
        - snapY
        - passEventX
        - passEventY
        - postSnapDepth
        - postSnapDepthRank
    """

    ball_snap_frame = get_ball_snap_frame(play_data)
    pass_event_frame = get_pass_event_frame(play_data)

    if ball_snap_frame.empty or pass_event_frame.empty:
        return pd.DataFrame()

    # Select defenders at snap.
    snap_defenders = ball_snap_frame.loc[
        ball_snap_frame["position"].isin(DEFENSIVE_POSITIONS),
        [
            "gameId",
            "playId",
            "nflId",
            "displayName",
            "position",
            "playDirection",
            "x",
            "y"
        ]
    ].copy()

    if snap_defenders.empty:
        return pd.DataFrame()

    snap_defenders = snap_defenders.rename(columns={
        "x": "snapX",
        "y": "snapY"
    })

    # Apply middle-field eligibility using ball-snap Y position.
    if use_middle_filter:
        snap_defenders = snap_defenders.loc[
            snap_defenders["snapY"].between(
                MIDDLE_FIELD_MIN,
                MIDDLE_FIELD_MAX,
                inclusive="both"
            )
        ].copy()

    if snap_defenders.empty:
        return pd.DataFrame()

    # Get the same players at the pass-event frame.
    pass_event_players = pass_event_frame.loc[
        :,
        [
            "gameId",
            "playId",
            "nflId",
            "x",
            "y"
        ]
    ].copy()

    pass_event_players = pass_event_players.rename(columns={
        "x": "passEventX",
        "y": "passEventY"
    })

    # Get football position at pass event.
    football = (
        pass_event_frame
        .loc[
            pass_event_frame["team"].eq("football"),
            ["gameId", "playId", "x", "y"]
        ]
        .drop_duplicates(["gameId", "playId"])
        .rename(columns={
            "x": "footballX",
            "y": "footballY"
        })
    )

    # Match snap-eligible defenders to their pass-event locations.
    defenders = (
        snap_defenders
        .merge(
            pass_event_players,
            on=["gameId", "playId", "nflId"],
            how="inner"
        )
        .merge(
            football,
            on=["gameId", "playId"],
            how="inner"
        )
    )

    if defenders.empty:
        return pd.DataFrame()

    # Direction-normalized pass-event depth relative to the ball.
    defenders["postSnapDepth"] = np.where(
        defenders["playDirection"].eq("right"),
        defenders["passEventX"] - defenders["footballX"],
        defenders["footballX"] - defenders["passEventX"]
    )

    # Highest normalized depth = deepest defender.
    defenders = (
        defenders
        .sort_values(
            "postSnapDepth",
            ascending=False,
            kind="stable"
        )
        .reset_index(drop=True)
    )

    defenders["postSnapDepthRank"] = np.arange(
        1,
        len(defenders) + 1
    )

    return defenders


def get_defender_depth_values_postsnap(
    tracking_info_df,
    use_middle_filter=True
):
    """
    Return all post-snap eligible defenders across all plays.

    Eligibility is determined at ball_snap.
    Depth and rank are determined at pass_event.

    Returns
    -------
    pd.DataFrame
        Columns:
        - gameId
        - playId
        - playerName
        - depth
        - depthRank
    """

    results = []

    for _, play_data in tracking_info_df.groupby(
        ["gameId", "playId"],
        sort=False
    ):
        defenders = get_defender_depths_postsnap(
            play_data,
            use_middle_filter=use_middle_filter
        )

        if defenders.empty:
            continue

        results.append(
            defenders[
                [
                    "gameId",
                    "playId",
                    "displayName",
                    "postSnapDepth",
                    "postSnapDepthRank"
                ]
            ]
            .rename(columns={
                "displayName": "playerName",
                "postSnapDepth": "depth",
                "postSnapDepthRank": "depthRank"
            })
        )

    if not results:
        return pd.DataFrame(columns=[
            "gameId",
            "playId",
            "playerName",
            "depth",
            "depthRank"
        ])

    return (
        pd.concat(results, ignore_index=True)
        .sort_values(["gameId", "playId", "depthRank"])
        .reset_index(drop=True)
    )

def prepare_presnap_defender_candidates(
    snap_defenders,
    use_middle_filter=True
):
    """
    Apply pre-snap boundary / middle-field logic to one play's
    defensive players at ball snap.

    Input must contain exactly one (gameId, playId), but it retains
    the identifying columns so it can be merged later.
    """

    defenders = snap_defenders.copy()

    if defenders.empty or not use_middle_filter:
        return defenders

    defenders = (
        defenders
        .sort_values(
            "y",
            ascending=True,
            kind="stable"
        )
        .reset_index(drop=True)
    )

    # Upper side of field.
    above_middle = defenders["y"] > MIDDLE_FIELD_MAX

    if above_middle.any():
        defenders = defenders.loc[~above_middle].copy()
    elif len(defenders) > 1:
        defenders = defenders.iloc[:-1].copy()

    # Lower side of field.
    below_middle = defenders["y"] < MIDDLE_FIELD_MIN

    if below_middle.any():
        defenders = defenders.loc[~below_middle].copy()
    elif len(defenders) > 1:
        defenders = defenders.iloc[1:].copy()
    return defenders

# =====================================================================
# Configuration
# =====================================================================

MAX_POSTSNAP_DEEP_DEFENDERS = 2
MIN_POSTSNAP_GAP = 0.1


# =====================================================================
# Individual post-snap methods
# =====================================================================

def empty_postsnap_result():
    """
    Standard result for no identified post-snap deep defenders.
    """
    return ()


def get_postsnap_gap_method(
    defender_depths,
    max_deep=MAX_POSTSNAP_DEEP_DEFENDERS,
    min_gap=MIN_POSTSNAP_GAP
):
    """
    Select post-snap deep defenders using the largest depth gap.

    Parameters
    ----------
    defender_depths : pd.DataFrame
        One play's eligible defenders with:
        - playerName
        - depth
        - depthRank

        depthRank == 1 means deepest.

    Returns
    -------
    tuple
        Player names above the largest meaningful depth gap.
    """
    if len(defender_depths) < 2:
        return empty_postsnap_result()

    defenders = (
        defender_depths
        .sort_values("depthRank")
        .reset_index(drop=True)
    )

    gaps = defenders["depth"].diff().abs().iloc[1:]

    if gaps.empty:
        return empty_postsnap_result()

    max_gap_found = gaps.max()

    if max_gap_found < min_gap:
        return empty_postsnap_result()

    # gap at row i is between row i - 1 and row i
    split_idx = gaps.idxmax() - 1

    deep_count = min(split_idx + 1, max_deep)

    return tuple(
        defenders
        .iloc[:deep_count]["playerName"]
        .tolist()
    )


def get_postsnap_percentile_method(
    defender_depths,
    max_deep=MAX_POSTSNAP_DEEP_DEFENDERS,
    sd_multiplier=0.5
):
    """
    Select post-snap deep defenders using mean(depth) + multiplier * SD.

    Despite the function name, this is a mean/standard-deviation method,
    not a literal percentile cutoff.
    """
    if len(defender_depths) < 2:
        return empty_postsnap_result()

    defenders = (
        defender_depths
        .sort_values("depthRank")
        .reset_index(drop=True)
    )

    mean_depth = defenders["depth"].mean()
    std_depth = defenders["depth"].std()

    if pd.isna(std_depth) or std_depth == 0:
        return empty_postsnap_result()

    deep_defenders = (
        defenders
        .loc[
            defenders["depth"] >
            mean_depth + sd_multiplier * std_depth
        ]
        .head(max_deep)
    )

    return tuple(deep_defenders["playerName"].tolist())


def get_postsnap_kmeans_method(
    defender_depths,
    max_deep=MAX_POSTSNAP_DEEP_DEFENDERS
):
    """
    Select post-snap deep defenders by clustering player depth into
    two groups and using the deeper cluster.

    The deeper cluster is the cluster with the greater mean normalized
    post-snap depth.
    """
    if len(defender_depths) < 2:
        return empty_postsnap_result()

    defenders = (
        defender_depths
        .sort_values("depthRank")
        .reset_index(drop=True)
        .copy()
    )

    try:
        kmeans = KMeans(
            n_clusters=2,
            random_state=0,
            n_init=10
        ).fit(defenders[["depth"]])

        defenders["cluster"] = kmeans.labels_

        cluster_means = (
            defenders
            .groupby("cluster")["depth"]
            .mean()
        )

        deep_cluster = cluster_means.idxmax()

        deep_defenders = (
            defenders
            .loc[defenders["cluster"].eq(deep_cluster)]
            .sort_values("depthRank")
            .head(max_deep)
        )

        return tuple(deep_defenders["playerName"].tolist())

    except ValueError:
        # Fallback if clustering cannot split the play.
        return get_postsnap_gap_method(
            defender_depths,
            max_deep=max_deep
        )


# =====================================================================
# Consensus / classification helpers
# =====================================================================

POSTSNAP_METHODS = {
    "gap": get_postsnap_gap_method,
    "percentile": get_postsnap_percentile_method,
    "kmeans": get_postsnap_kmeans_method
}


def get_postsnap_consensus(method_results):
    """
    Select the most common exact player tuple across methods.

    If there is no unique modal tuple:
      1. prefer fewer deep defenders;
      2. use tuple order as deterministic final tie-break.

    Parameters
    ----------
    method_results : dict
        Example:
        {
            "gap_method": ("Player A", "Player B"),
            "percentile_method": ("Player A",),
            "kmeans_method": ("Player A", "Player B")
        }

    Returns
    -------
    tuple
        Final selected post-snap candidate tuple.
    """
    values = [
        result
        for result in method_results.values()
        if result is not None
    ]

    if not values:
        return empty_postsnap_result()

    counts = Counter(values)
    max_count = max(counts.values())

    candidates = [
        result
        for result, count in counts.items()
        if count == max_count
    ]

    return min(
        candidates,
        key=lambda result: (
            len(result),  # Conservative tie-break: fewer deep players.
            result
        )
    )


def classify_postsnap_look(
    defender_depths,
    methods=("gap", "percentile", "kmeans"),
    max_deep=MAX_POSTSNAP_DEEP_DEFENDERS
):
    """
    Run selected post-snap deep-defender methods for one play.

    Parameters
    ----------
    defender_depths : pd.DataFrame
        One play's eligible defenders, with playerName, depth, depthRank.

    methods : tuple/list
        Any subset of:
        - "gap"
        - "percentile"
        - "kmeans"

    max_deep : int
        Maximum returned deep defenders. Use 2 for 0/1/2-high logic.

    Returns
    -------
    dict
        Example:
        {
            "gap_method": ("Rodney McLeod",),
            "percentile_method": ("Rodney McLeod",),
            "kmeans_method": ("Rodney McLeod", "Ronald Darby"),
            "postSnapCandidates": ("Rodney McLeod",)
        }
    """
    unknown_methods = set(methods) - set(POSTSNAP_METHODS)

    if unknown_methods:
        raise ValueError(
            f"Unknown post-snap method(s): {sorted(unknown_methods)}"
        )

    method_results = {
        f"{method}_method": POSTSNAP_METHODS[method](
            defender_depths,
            max_deep=max_deep
        )
        for method in methods
    }

    method_results["postSnapCandidates"] = get_postsnap_consensus(
        method_results
    )

    return method_results


# =====================================================================
# All-play wrapper
# =====================================================================

def get_postsnap_defender_tuples(
    tracking_info_df,
    use_middle_filter=True,
    methods=("gap", "percentile", "kmeans"),
    max_deep=MAX_POSTSNAP_DEEP_DEFENDERS
):
    """
    Identify post-snap deep-shell candidates for every play.

    Requires your existing function:

        get_defender_depth_values_postsnap(
            tracking_info_df,
            use_middle_filter=True
        )

    That function must return one row per eligible defender with:

        gameId
        playId
        playerName
        depth
        depthRank

    Returns
    -------
    pd.DataFrame
        One row per play, including one tuple per method and a final
        consensus player tuple:

        - gameId
        - playId
        - postsnap_gap_method
        - postsnap_percentile_method
        - postsnap_kmeans_method
        - postSnapCandidates
    """

    defender_depths = get_defender_depth_values_postsnap(
        tracking_info_df,
        use_middle_filter=use_middle_filter
    ).copy()

    output_columns = (
        ["gameId", "playId"] +
        [f"postsnap_{method}_method" for method in methods] +
        ["postSnapCandidates"]
    )

    if defender_depths.empty:
        return pd.DataFrame(columns=output_columns)

    results = []

    for (game_id, play_id), play_depths in defender_depths.groupby(
        ["gameId", "playId"],
        sort=False
    ):
        predictions = classify_postsnap_look(
            play_depths,
            methods=methods,
            max_deep=max_deep
        )

        result_row = {
            "gameId": game_id,
            "playId": play_id,
            **{
                f"postsnap_{method}_method":
                    predictions[f"{method}_method"]
                for method in methods
            },
            "postSnapCandidates": predictions["postSnapCandidates"]
        }

        results.append(result_row)

    return pd.DataFrame(results)