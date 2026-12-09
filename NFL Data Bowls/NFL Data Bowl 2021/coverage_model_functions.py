"""Post-snap defender behavior clustering for actual coverage analysis.

The model estimates man-like, zone-like, and hybrid/unknown behavior from the
period after ball_snap through pass_event. It deliberately does not use pre-snap
alignment as a model input. Likely rushers are retained as probable_rusher rows
but are excluded from coverage clustering.

Main entry point:
    results = run_actual_coverage_pipeline(tracking_info_df)
"""

from constants import *
from libraries import *


def _angle_diff(a, b):
    """Return absolute angular differences in [0, 180] degrees."""
    diff = np.abs(np.asarray(a) - np.asarray(b)) % 360
    return np.where(diff <= 180, diff, 360 - diff)


def _event_frame(play_df, event):
    """Return the first frame id for an event, or None when absent."""
    frames = play_df.loc[play_df["event"].eq(event), "frameId"]
    return None if frames.empty else int(frames.min())


def _football_x(frame_df):
    """Return football x-coordinate from a frame using common BDB labels."""
    football = frame_df.loc[frame_df["team"].eq("football")]

    if football.empty:
        football = frame_df.loc[
            frame_df["position"].astype(str).str.lower().eq("football")
        ]

    if football.empty:
        football = frame_df.loc[frame_df["nflId"].isna()]

    return None if football.empty else float(football["x"].median())


def _coverage_window(
    play_df,
    start_offset=COVERAGE_WINDOW_START_OFFSET,
    max_frames=COVERAGE_WINDOW_MAX_FRAMES,
):
    """Return post-snap rows through the earlier of pass_event or frame cap.

    The coverage window begins `start_offset` frames after ball_snap and ends at
    min(first pass_event frame, ball_snap + max_frames). With 10 Hz tracking,
    max_frames=20 means the final possible observation is 2.0 seconds after the
    snap. The selected endpoint is inclusive.
    """
    snap = _event_frame(play_df, "ball_snap")
    pass_event = _event_frame(play_df, "pass_event")

    if snap is None or pass_event is None or pass_event <= snap:
        return None, None

    snap_df = play_df.loc[play_df["frameId"].eq(snap)]
    los_x = _football_x(snap_df)

    if los_x is None:
        return None, None

    start = snap + start_offset
    end = (
    pass_event
    if max_frames is None
    else min(pass_event, snap + max_frames))

    if end < start:
        return None, None

    window = play_df.loc[
        play_df["frameId"].between(start, end, inclusive="both")
    ].copy()

    if window.empty:
        return None, None

    return window, {
        "snap_frame": snap,
        "start_frame": start,
        "end_frame": end,
        "los_x": los_x,
    }


def _zscore_by_frame(df, column):
    """Standardize a pairwise metric within each frame, treating ties as zero."""
    mean = df.groupby("frameId")[column].transform("mean")
    std = df.groupby("frameId")[column].transform("std")

    return ((df[column] - mean) / std.replace(0, np.nan)).fillna(0.0)


def _entropy(shares):
    """Return normalized assignment entropy; zero means one receiver dominates."""
    shares = shares.loc[shares.gt(0)]

    if len(shares) <= 1:
        return 0.0

    return float(-(shares * np.log(shares)).sum() / np.log(len(shares)))

def _finite_variance(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    # Sample variance requires at least two observations.
    return float(np.var(values, ddof=1)) if values.size >= 2 else np.nan




def _lag_features(pair_df):
    """Return each receiver's best lagged defender-follow velocity error."""
    rows = []

    for receiver_id, group in pair_df.groupby("receiverId"):
        group = group.sort_values("frameId").copy()
        best_error, best_lag = np.inf, np.nan

        for lag in LAG_FRAMES:
            speed_lag = group["s_o"].shift(lag)
            dir_lag = group["dir_o"].shift(lag)

            valid = (
                speed_lag.notna()
                & dir_lag.notna()
                & group["s_d"].notna()
                & group["dir_d"].notna()
            )

            if valid.sum() < 3:
                continue

            speed_error = (
                group.loc[valid, "s_d"]
                - speed_lag.loc[valid]
            ).abs()

            direction_error = _angle_diff(
                group.loc[valid, "dir_d"],
                dir_lag.loc[valid],
            ) / 180.0

            error = (speed_error + 2.0 * direction_error).median()

            if error < best_error:
                best_error, best_lag = error, lag

        if np.isfinite(best_error):
            rows.append(
                {
                    "receiverId": receiver_id,
                    "best_lagged_velocity_error": best_error,
                    "best_follow_lag": best_lag,
                }
            )

    return pd.DataFrame(rows)


def _rusher_features(
    defender_df,
    los_x,
    max_backfield_yards=MAX_BACKFIELD_YARDS,
):
    """Measure whether a defender behaves like a rusher in the coverage window."""
    if defender_df.empty:
        return {
            "backfield_share": np.nan,
            "min_depth_from_los": np.nan,
            "is_probable_rusher": True,
        }

    depth_from_los = np.where(
        defender_df["playDirection"].eq("right"),
        defender_df["x"] - los_x,
        los_x - defender_df["x"],
    )

    backfield_share = float(
        pd.Series(depth_from_los).lt(-max_backfield_yards).mean()
    )

    return {
        "backfield_share": backfield_share,
        "min_depth_from_los": float(np.nanmin(depth_from_los)),
        "is_probable_rusher": (
            backfield_share >= MIN_BACKFIELD_SHARE_FOR_RUSHER
        ),
    }


def _defender_features(
    window_df,
    defender_id,
    receiver_ids,
    teammate_ids,
    return_pair_trace=False,

):
    """Compute post-snap assignment-stability features for one defender-play.

    The best receiver is selected independently at each post-snap frame using
    standardized distance, speed mismatch, movement-direction mismatch, and
    lagged velocity-follow error. No pre-snap alignment prior is included.
    """
    defender = (
        window_df.loc[
            window_df["nflId"].eq(defender_id),
            [
                "frameId",
                "x",
                "y",
                "s",
                "a",
                "dir",
                "o",
                "playDirection",
            ],
        ]
        .rename(
            columns={
                "x": "x_d",
                "y": "y_d",
                "s": "s_d",
                "a": "a_d",
                "dir": "dir_d",
                "o": "o_d",
            }
        )
        .sort_values("frameId")
        .copy()
    )

    receivers = (
        window_df.loc[
            window_df["nflId"].isin(receiver_ids)
            & window_df["position"].ne("QB"),
            [
                "frameId",
                "nflId",
                "displayName",
                "x",
                "y",
                "s",
                "dir",
            ],
        ]
        .rename(
            columns={
                "nflId": "receiverId",
                "displayName": "receiverName",
                "x": "x_o",
                "y": "y_o",
                "s": "s_o",
                "dir": "dir_o",
            }
        )
        .copy()
    )

    if (
        len(defender) < MIN_VALID_WINDOW_FRAMES
        or receivers.empty
        or defender["o_d"].isna().any()
    ):
        return None

    pair = defender.merge(receivers, on="frameId", how="inner")

    if pair.empty:
        return None

    pair["distance"] = np.hypot(
        pair["x_d"] - pair["x_o"],
        pair["y_d"] - pair["y_o"],
    )

    pair["speed_diff"] = (pair["s_d"] - pair["s_o"]).abs()
    pair["dir_diff"] = _angle_diff(pair["dir_d"], pair["dir_o"])

    pair["angle_to_receiver"] = (
        90
        - np.degrees(
            np.arctan2(
                pair["y_o"] - pair["y_d"],
                pair["x_o"] - pair["x_d"],
            )
        )
    ) % 360

    pair["orient_to_receiver_diff"] = _angle_diff(
        pair["o_d"],
        pair["angle_to_receiver"],
    )

    lag = _lag_features(pair)

    if lag.empty:
        pair["best_lagged_velocity_error"] = np.nan
        pair["best_follow_lag"] = np.nan
    else:
        pair = pair.merge(lag, on="receiverId", how="left")

    pair["distance_z"] = _zscore_by_frame(pair, "distance")
    pair["speed_diff_z"] = _zscore_by_frame(pair, "speed_diff")
    pair["dir_diff_z"] = _zscore_by_frame(pair, "dir_diff")

    lag_fill = pair["best_lagged_velocity_error"].median()

    pair["lag_error_z"] = _zscore_by_frame(
        pair.assign(
            best_lagged_velocity_error=pair[
                "best_lagged_velocity_error"
            ].fillna(lag_fill)
        ),
        "best_lagged_velocity_error",
    )

    pair["assignment_cost"] = (
        PAIR_WEIGHT_DISTANCE * pair["distance_z"]
        + PAIR_WEIGHT_SPEED * pair["speed_diff_z"]
        + PAIR_WEIGHT_DIRECTION * pair["dir_diff_z"]
        + PAIR_WEIGHT_LAGGED_VELOCITY * pair["lag_error_z"]
    )

    pair = pair.sort_values(
        ["frameId", "assignment_cost"],
        kind="stable",
    ).copy()

    pair["assignment_rank"] = pair.groupby("frameId").cumcount() + 1

    if return_pair_trace:
        return pair.copy()

    best = pair.loc[pair["assignment_rank"].eq(1)].copy()

    if len(best) < MIN_VALID_WINDOW_FRAMES:
        return None

    second = (
        pair.loc[
            pair["assignment_rank"].eq(2),
            ["frameId", "assignment_cost"],
        ]
        .rename(columns={"assignment_cost": "second_assignment_cost"})
    )

    best = best.merge(second, on="frameId", how="left")

    best["assignment_margin"] = (
        best["second_assignment_cost"]
        - best["assignment_cost"]
    )

    receiver_shares = best["receiverId"].value_counts(normalize=True)
    dominant_receiver_id = receiver_shares.index[0]

    dominant_name = best.loc[
        best["receiverId"].eq(dominant_receiver_id),
        "receiverName",
    ].mode()

    switch_count = max(
        int(
            best["receiverId"]
            .ne(best["receiverId"].shift())
            .sum()
        )
        - 1,
        0,
    )

    teammates = (
        window_df.loc[
            window_df["nflId"].isin(teammate_ids),
            ["frameId", "x", "y"],
        ]
        .rename(columns={"x": "x_t", "y": "y_t"})
    )

    nearest_teammate_distance = np.nan

    if not teammates.empty:
        teammate_pairs = defender.merge(
            teammates,
            on="frameId",
            how="inner",
        )

        teammate_pairs["teammate_distance"] = np.hypot(
            teammate_pairs["x_d"] - teammate_pairs["x_t"],
            teammate_pairs["y_d"] - teammate_pairs["y_t"],
        )

        nearest_teammate_distance = (
            teammate_pairs.groupby("frameId")["teammate_distance"]
            .min()
            .median()
        )

    qb = (
        window_df.loc[
            window_df["position"].eq("QB"),
            ["frameId", "x", "y"],
        ]
        .rename(columns={"x": "x_qb", "y": "y_qb"})
        .drop_duplicates("frameId")
    )

    orient_to_qb_diff = np.nan
    dir_to_qb_diff = np.nan

    if not qb.empty:
        defender_qb = defender.merge(qb, on="frameId", how="inner")

        if not defender_qb.empty:
            defender_qb["angle_to_qb"] = (
                90
                - np.degrees(
                    np.arctan2(
                        defender_qb["y_qb"] - defender_qb["y_d"],
                        defender_qb["x_qb"] - defender_qb["x_d"],
                    )
                )
            ) % 360

            orient_to_qb_diff = float(
                np.median(
                    _angle_diff(
                        defender_qb["o_d"],
                        defender_qb["angle_to_qb"],
                    )
                )
            )

            dir_to_qb_diff = float(
                np.median(
                    _angle_diff(
                        defender_qb["dir_d"],
                        defender_qb["angle_to_qb"],
                    )
                )
            )

    play_direction = defender["playDirection"].iloc[0]

    orient_adjustment = np.where(
        play_direction == "left",
        np.deg2rad(defender["o_d"] - 90),
        np.deg2rad(defender["o_d"] - 270),
    )

    extra_features = {
    "distance_to_best_receiver_var": _finite_variance(
        best["distance"]
    ),
    "speed_diff_to_best_receiver_var": _finite_variance(
        best["speed_diff"]
    ),
    "dir_diff_to_best_receiver_var": _finite_variance(
        best["dir_diff"]
    ),
    "dir_vs_orient_diff_var": _finite_variance(
        _angle_diff(defender["dir_d"], defender["o_d"])
    ),
}
    return {
        "dominant_receiver_share": float(receiver_shares.iloc[0]),
        "receiver_assignment_entropy": _entropy(receiver_shares),
        "receiver_assignment_switch_rate": (
            switch_count / max(len(best) - 1, 1)
        ),
        "assignment_cost_median": best["assignment_cost"].median(),
        "assignment_margin_median": best["assignment_margin"].median(),
        "distance_to_best_receiver_median": best["distance"].median(),
        "speed_diff_to_best_receiver_median": best["speed_diff"].median(),
        "dir_diff_to_best_receiver_median": best["dir_diff"].median(),
        "best_lagged_velocity_error_median": best[
            "best_lagged_velocity_error"
        ].median(),
        "orient_to_best_receiver_diff_median": best[
            "orient_to_receiver_diff"
        ].median(),
        "orient_to_qb_diff_median": orient_to_qb_diff,
        "dir_to_qb_diff_median": dir_to_qb_diff,
        "o_front_mean": float(np.cos(orient_adjustment).mean()),
        "dir_vs_orient_diff_median": float(
            np.median(_angle_diff(defender["dir_d"], defender["o_d"]))
        ),
        "nearest_teammate_distance_median": nearest_teammate_distance,
        "dominant_receiver_id": dominant_receiver_id,
        "dominant_receiver_name": (
            dominant_name.iloc[0]
            if not dominant_name.empty
            else None
        ),
        "window_frame_count": int(len(best)),
        **extra_features
    }


def build_actual_coverage_features(
    tracking_df,
    verbose=True,
    start_offset=COVERAGE_WINDOW_START_OFFSET,
    max_frames=COVERAGE_WINDOW_MAX_FRAMES,
    max_backfield_yards=MAX_BACKFIELD_YARDS,
    min_backfield_share=MIN_BACKFIELD_SHARE_FOR_RUSHER,
):
    """Build one post-snap behavioral feature row per defender-play.

    coverage_role is one of coverage_candidate, probable_rusher, or
    insufficient_tracking. Only coverage candidates enter clustering.
    """
    rows = []
    grouped = tracking_df.groupby(["gameId", "playId"], sort=False)

    for i, ((game_id, play_id), play_df) in enumerate(grouped):
        if verbose and i % 50 == 0:
            print(f"{i:,}/{grouped.ngroups:,} plays processed...")

        window, meta = _coverage_window(
            play_df,
            start_offset=start_offset,
            max_frames=max_frames,
        )

        if window is None:
            continue

        players = play_df.loc[
            play_df["team"].ne("football")
            & play_df["nflId"].notna()
        ].copy()

        offense_ids = set(
            players.loc[
                players["position"].isin(OFFENSIVE_POSITIONS),
                "nflId",
            ]
        )

        defense_ids = set(
            players.loc[
                players["position"].isin(DEFENSIVE_POSITIONS),
                "nflId",
            ]
        )

        if not offense_ids or not defense_ids:
            continue

        defender_info = (
            players.loc[
                players["nflId"].isin(defense_ids),
                ["nflId", "displayName", "position"],
            ]
            .drop_duplicates("nflId")
        )

        for defender_id in defense_ids:
            defender_window = window.loc[
                window["nflId"].eq(defender_id)
            ].copy()

            info = defender_info.loc[
                defender_info["nflId"].eq(defender_id)
            ]

            row = {
                "gameId": game_id,
                "playId": play_id,
                "nflId": defender_id,
                "displayName": (
                    info["displayName"].iloc[0]
                    if not info.empty
                    else None
                ),
                "position": (
                    info["position"].iloc[0]
                    if not info.empty
                    else None
                ),
                "ball_snap_frame": meta["snap_frame"],
                "window_start_frame": meta["start_frame"],
                "window_end_frame": meta["end_frame"],
            }

            rusher = _rusher_features(
                defender_df=defender_window,
                los_x=meta["los_x"],
                max_backfield_yards=max_backfield_yards,
            )

            row.update(rusher)

            if len(defender_window) < MIN_VALID_WINDOW_FRAMES:
                row["coverage_role"] = "insufficient_tracking"

            elif rusher["backfield_share"] >= min_backfield_share:
                row["coverage_role"] = "probable_rusher"

            else:
                features = _defender_features(
                    window_df=window,
                    defender_id=defender_id,
                    receiver_ids=offense_ids,
                    teammate_ids=defense_ids - {defender_id},
                )

                if features is None:
                    row["coverage_role"] = "insufficient_tracking"
                else:
                    row["coverage_role"] = "coverage_candidate"
                    row.update(features)

            rows.append(row)

    output = pd.DataFrame(rows)

    if not output.empty and "week" in tracking_df.columns:
        weeks = tracking_df[["gameId", "week"]].drop_duplicates("gameId")
        output = output.merge(weeks, on="gameId", how="left")

    return output


def prepare_actual_coverage_features(
    feature_df,
    feature_cols=COVERAGE_FEATURE_COLS,
    max_missing_fraction=0.35,
):
    """Filter candidates, impute training medians, and standardize data."""
    df = feature_df.loc[
        feature_df["coverage_role"].eq("coverage_candidate")
    ].copy()

    feature_cols = [
        column
        for column in feature_cols
        if column in df.columns
    ]

    if not feature_cols:
        raise ValueError("No requested coverage feature columns are present.")

    df[feature_cols] = df[feature_cols].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    df = df.loc[
        df[feature_cols]
        .isna()
        .mean(axis=1)
        .le(max_missing_fraction)
    ].copy()

    if df.empty:
        raise ValueError("No rows remained after missing-value filtering.")

    medians = df[feature_cols].median()
    df[feature_cols] = df[feature_cols].fillna(medians)

    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])

    return df, feature_cols, medians, scaler


def fit_actual_coverage_gmm(
    prepared_df,
    feature_cols,
    n_clusters=DEFAULT_COVERAGE_CLUSTERS,
    n_init=DEFAULT_COVERAGE_N_INIT,
    random_state=DEFAULT_COVERAGE_RANDOM_STATE,
):
    """Fit a GMM and append cluster id, probabilities, and confidence."""
    model = GaussianMixture(
        n_components=n_clusters,
        covariance_type="full",
        n_init=n_init,
        random_state=random_state,
    )

    output = prepared_df.copy()
    X = output[feature_cols].to_numpy()

    output["cluster"] = model.fit_predict(X)
    probabilities = model.predict_proba(X)

    for cluster_id in range(n_clusters):
        output[f"prob_cluster_{cluster_id}"] = probabilities[:, cluster_id]

    output["cluster_confidence"] = probabilities.max(axis=1)

    return model, output


def infer_actual_coverage_labels(raw_clustered_df):
    """Map raw GMM components to provisional man/zone/hybrid labels."""
    required = [
        "dominant_receiver_share",
        "receiver_assignment_entropy",
        "receiver_assignment_switch_rate",
        "best_lagged_velocity_error_median",
    ]

    missing = [
        column
        for column in required
        if column not in raw_clustered_df.columns
    ]

    if missing:
        raise ValueError(
            f"Cannot infer labels; missing columns: {missing}"
        )

    profile = raw_clustered_df.groupby("cluster")[required].median()

    standardized = (
        profile - profile.mean()
    ) / profile.std().replace(0, 1)

    profile["man_likeness"] = (
        standardized["dominant_receiver_share"]
        - standardized["receiver_assignment_entropy"]
        - standardized["receiver_assignment_switch_rate"]
        - standardized["best_lagged_velocity_error_median"]
    )

    ranked = profile["man_likeness"].sort_values().index.tolist()
    labels = {
        cluster_id: "hybrid_or_unknown"
        for cluster_id in ranked
    }

    if len(ranked) >= 2:
        labels[ranked[0]] = "zone_like"
        labels[ranked[-1]] = "man_like"
    elif ranked:
        labels[ranked[0]] = "unknown"

    return labels, profile


def run_actual_coverage_pipeline(
    tracking_df,
    n_clusters=DEFAULT_COVERAGE_CLUSTERS,
    n_init=DEFAULT_COVERAGE_N_INIT,
    random_state=DEFAULT_COVERAGE_RANDOM_STATE,
    min_confidence=0.55,
    verbose=True,
):
    """Run feature construction, GMM clustering, labels, and PCA diagnostics."""
    print("Step 1: Building post-snap coverage features")

    feature_df = build_actual_coverage_features(
        tracking_df,
        verbose=verbose,
    )

    if feature_df.empty:
        raise ValueError("No coverage feature rows were created.")

    print("Step 2: Preparing coverage candidates")

    prepared_df, feature_cols, medians, scaler = (
        prepare_actual_coverage_features(feature_df)
    )

    print(f"Step 3: Fitting GMM with {n_clusters} clusters")

    model, clustered_df = fit_actual_coverage_gmm(
        prepared_df,
        feature_cols,
        n_clusters=n_clusters,
        n_init=n_init,
        random_state=random_state,
    )

    raw_clustered_df = clustered_df.copy()
    raw_clustered_df[feature_cols] = scaler.inverse_transform(
        clustered_df[feature_cols]
    )

    cluster_labels, cluster_profile = infer_actual_coverage_labels(
        raw_clustered_df
    )

    clustered_df["coverage"] = clustered_df["cluster"].map(
        cluster_labels
    )

    clustered_df.loc[
        clustered_df["cluster_confidence"].lt(min_confidence),
        "coverage",
    ] = "hybrid_or_unknown"

    pca = PCA(n_components=2)
    components = pca.fit_transform(clustered_df[feature_cols])

    clustered_df["PC1"] = components[:, 0]
    clustered_df["PC2"] = components[:, 1]

    result_columns = [
        "gameId",
        "playId",
        "week",
        "nflId",
        "displayName",
        "position",
        "cluster",
        "coverage",
        "cluster_confidence",
        "dominant_receiver_name",
        "dominant_receiver_share",
        "receiver_assignment_entropy",
        "receiver_assignment_switch_rate",
        "backfield_share",
        "min_depth_from_los",
    ]

    # Keep clustered_df standardized for model/PCA diagnostics.
    # Use original-scale behavioral features in the compact review table.
    review_df = clustered_df.copy()

    review_df[feature_cols] = scaler.inverse_transform(
        clustered_df[feature_cols]
    )

    cluster_results = review_df[
        [
            column
            for column in result_columns
            if column in review_df.columns
        ]
    ].copy()

    return {
        "feature_df": feature_df,
        "prepared_df": prepared_df,
        "clustered_df": clustered_df,
        "cluster_results": cluster_results,
        "non_coverage_df": feature_df.loc[
            ~feature_df["coverage_role"].eq("coverage_candidate")
        ].copy(),
        "model": model,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "feature_medians": medians,
        "pca": pca,
        "cluster_labels": cluster_labels,
        "cluster_profile": cluster_profile,
        "pca_explained_variance": pca.explained_variance_ratio_,
    }


def predict_actual_coverage(
    tracking_df,
    fitted_result,
    min_confidence=0.55,
    verbose=False,
):
    """Apply a fitted model using its original feature/scaler configuration."""
    output = build_actual_coverage_features(
        tracking_df,
        verbose=verbose,
    )

    if output.empty:
        return output

    output["coverage"] = "not_coverage_candidate"

    candidates = output.loc[
        output["coverage_role"].eq("coverage_candidate")
    ].copy()

    if candidates.empty:
        return output

    feature_cols = fitted_result["feature_cols"]

    for column in feature_cols:
        if column not in candidates.columns:
            candidates[column] = np.nan

    candidates[feature_cols] = candidates[feature_cols].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    candidates[feature_cols] = candidates[feature_cols].fillna(
        fitted_result["feature_medians"]
    )

    X = fitted_result["scaler"].transform(candidates[feature_cols])
    model = fitted_result["model"]

    candidates["cluster"] = model.predict(X)
    probabilities = model.predict_proba(X)
    candidates["cluster_confidence"] = probabilities.max(axis=1)

    candidates["coverage"] = candidates["cluster"].map(
        fitted_result["cluster_labels"]
    )

    candidates.loc[
        candidates["cluster_confidence"].lt(min_confidence),
        "coverage",
    ] = "hybrid_or_unknown"

    output = output.merge(
        candidates[
            [
                "gameId",
                "playId",
                "nflId",
                "cluster",
                "cluster_confidence",
                "coverage",
            ]
        ],
        on=["gameId", "playId", "nflId"],
        how="left",
        suffixes=("", "_prediction"),
    )

    output["coverage"] = output["coverage_prediction"].fillna(
        output["coverage"]
    )

    return output.drop(columns="coverage_prediction")
