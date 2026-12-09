import pandas as pd
import numpy as np

# ── Position groups ────────────────────────────────────────────────────────────
OFFENSIVE_POSITIONS = {'QB', 'WR', 'TE', 'RB', 'FB'}
DEFENSIVE_POSITIONS = {'CB', 'DB', 'S', 'SS', 'FS', 'LB', 'ILB', 'OLB', 'MLB', 'DE', 'DT', 'NT'}

# ── Single window: snap → pass (matches feature_engineering_JW.R) ─────────────
WINDOWS = {
    'before_pass': ('ball_snap', 'pass_event'),
}

# Feature names — used by the clustering script
METRICS = [
    # Movement / position variance
    'VAR_X', 'VAR_Y', 'SPEED_VAR',
    # Distance to nearest offensive player
    'OFF_MEAN', 'OFF_VAR',
    # Distance to nearest defensive teammate
    'DEF_MEAN', 'DEF_VAR',
    # Difference in *movement direction* between defender and nearest offensive player
    'OFF_DIR_MEAN', 'OFF_DIR_VAR',
    # Ratio: dist(def→nearest_off) / dist(nearest_teammate→same_off)
    'RAT_MEAN', 'RAT_VAR',
    # Defender body orientation vs LOS (high = facing QB/LOS → zone signal)
    'O_FRONT_MEAN',
    # Distance from line of scrimmage at snap
    'LOS_DIST_SNAP',
    # Defender body orientation vs *angle to nearest receiver* (low = facing their man → man signal)
    'ORIENT_OFF_MEAN', 'ORIENT_OFF_VAR',
    # Defender body orientation vs *angle to QB* (low = watching QB → zone signal)
    'ORIENT_QB_MEAN', 'ORIENT_QB_VAR',
    # Difference between nearest receiver's *movement direction* and defender's *body orientation*
    # (distinct from OFF_DIR which compares movement directions; this compares receiver motion to defender body)
    'ORIENT_MEAN', 'ORIENT_VAR',
]
# With a single window the suffix is redundant — drop it to match R output naming
FEATURE_COLS = list(METRICS)


def _angle_diff(a: pd.Series, b: pd.Series) -> pd.Series:
    """Absolute angular difference mapped to [0, 180] degrees."""
    diff = (a - b).abs() % 360
    return diff.where(diff <= 180, 360 - diff)


def _compute_window_features(window_df: pd.DataFrame,
                              def_id: int,
                              off_ids: set,
                              other_def_ids: set,
                              snap_frame: int,
                              play_direction: str,
                              absolute_yardline: float) -> dict | None:
    """
    Compute all features for one defender over one time window.

    Parameters
    ----------
    window_df         : tracking rows for all players in the time window
    def_id            : nflId of the defender being analysed
    off_ids           : nflIds of offensive skill players
    other_def_ids     : nflIds of all other defenders (excluding def_id)
    snap_frame        : frameId of ball_snap (used for LOS_DIST_SNAP)
    play_direction    : 'left' or 'right'
    absolute_yardline : absoluteYardlineNumber from plays.csv
    """
    def_df = (window_df[window_df['nflId'] == def_id]
              [['frameId', 'x', 'y', 's', 'dir', 'o']]
              .rename(columns={'x': 'x_d', 'y': 'y_d', 's': 's_d',
                               'dir': 'dir_d', 'o': 'o_d'})
              .sort_values('frameId'))

    off_df = (window_df[window_df['nflId'].isin(off_ids)]
              [['frameId', 'nflId', 'x', 'y', 'dir']]
              .rename(columns={'x': 'x_o', 'y': 'y_o', 'dir': 'dir_o'}))

    qb_df = (window_df[window_df['position'] == 'QB']
             [['frameId', 'x', 'y']]
             .rename(columns={'x': 'x_qb', 'y': 'y_qb'})
             .drop_duplicates('frameId'))

    tm_df = (window_df[window_df['nflId'].isin(other_def_ids)]
             [['frameId', 'nflId', 'x', 'y']]
             .rename(columns={'x': 'x_t', 'y': 'y_t'}))

    if len(def_df) < 2 or off_df.empty or tm_df.empty:
        return None

    # ── Basic variance features ───────────────────────────────────────────────
    VAR_X     = def_df['x_d'].var()
    VAR_Y     = def_df['y_d'].var()
    SPEED_VAR = def_df['s_d'].var()

    # ── Nearest offensive player per frame ────────────────────────────────────
    cb_off = def_df.merge(off_df, on='frameId')
    cb_off['dist_to_off'] = np.sqrt(
        (cb_off['x_d'] - cb_off['x_o'])**2 +
        (cb_off['y_d'] - cb_off['y_o'])**2
    )
    nearest_off = (cb_off
                   .loc[cb_off.groupby('frameId')['dist_to_off'].idxmin()]
                   .copy()
                   .reset_index(drop=True))
    nearest_off['dir_diff'] = _angle_diff(nearest_off['dir_o'], nearest_off['dir_d'])

    OFF_MEAN     = nearest_off['dist_to_off'].mean()
    OFF_VAR      = nearest_off['dist_to_off'].var()
    OFF_DIR_MEAN = nearest_off['dir_diff'].mean()
    OFF_DIR_VAR  = nearest_off['dir_diff'].var()

    # ── Nearest defensive teammate per frame ──────────────────────────────────
    cb_tm = def_df.merge(tm_df, on='frameId')
    cb_tm['dist_to_tm'] = np.sqrt(
        (cb_tm['x_d'] - cb_tm['x_t'])**2 +
        (cb_tm['y_d'] - cb_tm['y_t'])**2
    )
    nearest_tm = cb_tm.groupby('frameId')['dist_to_tm'].min().reset_index()

    DEF_MEAN = nearest_tm['dist_to_tm'].mean()
    DEF_VAR  = nearest_tm['dist_to_tm'].var()

    # ── RAT: dist(def → nearest_off) / dist(nearest_tm → same_off) ───────────
    tm_to_nearest_off = (
        nearest_off[['frameId', 'x_o', 'y_o', 'dist_to_off']]
        .merge(tm_df, on='frameId')
    )
    tm_to_nearest_off['dist_tm_to_off'] = np.sqrt(
        (tm_to_nearest_off['x_o'] - tm_to_nearest_off['x_t'])**2 +
        (tm_to_nearest_off['y_o'] - tm_to_nearest_off['y_t'])**2
    )
    nearest_tm_to_off = (tm_to_nearest_off
                         .groupby('frameId')['dist_tm_to_off'].min()
                         .reset_index())

    ratio_df = nearest_off[['frameId', 'dist_to_off']].merge(nearest_tm_to_off, on='frameId')
    ratio_df['ratio'] = (ratio_df['dist_to_off'] /
                         ratio_df['dist_tm_to_off'].replace(0, np.nan))

    RAT_MEAN = ratio_df['ratio'].mean()
    RAT_VAR  = ratio_df['ratio'].var()

    # ── ORIENT_OFF: defender body orientation vs geometric angle to nearest receiver ──
    # Low value → defender is facing their man → man coverage signal
    # nearest_off already contains x_d, y_d, x_o, y_o, o_d from the merge above
    nearest_off['angle_to_off'] = (
        np.degrees(np.arctan2(
            nearest_off['y_o'] - nearest_off['y_d'],
            nearest_off['x_o'] - nearest_off['x_d']
        )) % 360
    )
    nearest_off['orient_diff_off'] = _angle_diff(nearest_off['o_d'], nearest_off['angle_to_off'])
    ORIENT_OFF_MEAN = nearest_off['orient_diff_off'].mean()
    ORIENT_OFF_VAR  = nearest_off['orient_diff_off'].var()

    # ── ORIENT_QB: defender body orientation vs geometric angle to QB ─────────
    # Low value → defender is watching the QB → zone coverage signal
    if not qb_df.empty:
        cb_qb = def_df.merge(qb_df, on='frameId', how='inner')
        if not cb_qb.empty:
            cb_qb['angle_to_qb'] = (
                np.degrees(np.arctan2(
                    cb_qb['y_qb'] - cb_qb['y_d'],
                    cb_qb['x_qb'] - cb_qb['x_d']
                )) % 360
            )
            cb_qb['orient_diff_qb'] = _angle_diff(cb_qb['o_d'], cb_qb['angle_to_qb'])
            ORIENT_QB_MEAN = cb_qb['orient_diff_qb'].mean()
            ORIENT_QB_VAR  = cb_qb['orient_diff_qb'].var()
        else:
            ORIENT_QB_MEAN = ORIENT_QB_VAR = np.nan
    else:
        ORIENT_QB_MEAN = ORIENT_QB_VAR = np.nan

    # ── ORIENT: nearest receiver motion direction vs defender body orientation ─
    # Distinct from OFF_DIR (which compares movement directions).
    # This compares where the receiver is *going* to where the defender is *facing*.
    # Low value → defender's body tracks receiver's trajectory → man signal
    nearest_off['orient_diff'] = _angle_diff(nearest_off['dir_o'], nearest_off['o_d'])
    ORIENT_MEAN = nearest_off['orient_diff'].mean()
    ORIENT_VAR  = nearest_off['orient_diff'].var()

    # ── o_front_mean: how much the defender faces the line of scrimmage ───────
    # Matches the R code: o_adj = (o - 90)*pi/180  [right]
    #                              (o - 270)*pi/180 [left]
    # cos(o_adj) = 1  → fully facing LOS (zone behaviour)
    # cos(o_adj) = -1 → facing away from LOS (man, following a receiver)
    o_adj = np.where(
        play_direction == 'left',
        (def_df['o_d'].values - 90)  * np.pi / 180,
        (def_df['o_d'].values - 270) * np.pi / 180
    )
    O_FRONT_MEAN = float(np.cos(o_adj).mean())

    # ── los_dist_snap: distance from line of scrimmage at ball snap ───────────
    snap_row = def_df[def_df['frameId'] == snap_frame]
    if not snap_row.empty and not np.isnan(absolute_yardline):
        LOS_DIST_SNAP = float(abs(snap_row['x_d'].iloc[0] - absolute_yardline))
    else:
        LOS_DIST_SNAP = np.nan

    return dict(
        VAR_X=VAR_X, VAR_Y=VAR_Y, SPEED_VAR=SPEED_VAR,
        OFF_MEAN=OFF_MEAN, OFF_VAR=OFF_VAR,
        DEF_MEAN=DEF_MEAN, DEF_VAR=DEF_VAR,
        OFF_DIR_MEAN=OFF_DIR_MEAN, OFF_DIR_VAR=OFF_DIR_VAR,
        RAT_MEAN=RAT_MEAN, RAT_VAR=RAT_VAR,
        O_FRONT_MEAN=O_FRONT_MEAN,
        LOS_DIST_SNAP=LOS_DIST_SNAP,
        ORIENT_OFF_MEAN=ORIENT_OFF_MEAN, ORIENT_OFF_VAR=ORIENT_OFF_VAR,
        ORIENT_QB_MEAN=ORIENT_QB_MEAN,   ORIENT_QB_VAR=ORIENT_QB_VAR,
        ORIENT_MEAN=ORIENT_MEAN,         ORIENT_VAR=ORIENT_VAR,
    )


def build_coverage_features(tracking_df: pd.DataFrame,
                             plays_df: pd.DataFrame,
                             verbose: bool = True) -> pd.DataFrame:
    """
    Build the feature dataset for all defenders across two time windows.

    Parameters
    ----------
    tracking_df : tracking_info_df — must have columns:
                  gameId, playId, nflId, frameId, x, y, s, dir, o,
                  event, position, team, playDirection, displayName
    plays_df    : plays.csv — must have gameId, playId, absoluteYardlineNumber
    verbose     : print progress every 50 plays

    Returns
    -------
    Wide-format DataFrame, one row per (gameId, playId, nflId) with
    columns: {METRIC}_{window} for each metric/window combination,
    plus gameId, playId, nflId, position, displayName.
    """
    yardline_lookup = (
        plays_df[['gameId', 'playId', 'absoluteYardlineNumber']]
        .drop_duplicates()
        .set_index(['gameId', 'playId'])['absoluteYardlineNumber']
        .to_dict()
    )

    records = []
    grouped = list(tracking_df.groupby(['gameId', 'playId']))

    for i, ((game_id, play_id), play_df) in enumerate(grouped):
        if verbose and i % 50 == 0:
            print(f"  {i}/{len(grouped)} plays processed...")

        # ── Key event frames ──────────────────────────────────────────────────
        snap_rows = play_df[play_df['event'] == 'ball_snap']['frameId']
        pass_rows = play_df[play_df['event'] == 'pass_event']['frameId']

        if snap_rows.empty or pass_rows.empty:
            continue

        snap_frame = int(snap_rows.min())
        pass_frame = int(pass_rows.min())
        max_frame  = int(play_df['frameId'].max())

        if snap_frame >= pass_frame:
            continue

        event_frames = {
            'ball_snap':  snap_frame,
            'pass_event': pass_frame,
            'end':        max_frame,
        }

        play_direction    = str(play_df['playDirection'].iloc[0])
        absolute_yardline = yardline_lookup.get((game_id, play_id), np.nan)

        # ── Player groups ─────────────────────────────────────────────────────
        players = play_df[play_df['team'] != 'football']

        off_ids = set(players[players['position'].isin(OFFENSIVE_POSITIONS)]['nflId'].dropna())
        def_ids = set(players[players['position'].isin(DEFENSIVE_POSITIONS)]['nflId'].dropna())

        if not def_ids or not off_ids:
            continue

        # ── Compute features for each defender × window ───────────────────────
        for def_id in def_ids:
            other_def_ids = def_ids - {def_id}
            row = {'gameId': game_id, 'playId': play_id, 'nflId': def_id}

            for window_name, (start_key, end_key) in WINDOWS.items():
                start_f = event_frames[start_key]
                end_f   = event_frames[end_key]

                if start_f >= end_f:
                    continue

                window_df = players[
                    (players['frameId'] >= start_f) &
                    (players['frameId'] <= end_f)
                ]

                feats = _compute_window_features(
                    window_df, def_id, off_ids, other_def_ids,
                    snap_frame, play_direction, absolute_yardline
                )

                if feats is not None:
                    for feat_name, val in feats.items():
                        row[feat_name] = val

            records.append(row)

    df = pd.DataFrame(records)

    # Attach position and display name
    player_info = (tracking_df[['nflId', 'position', 'displayName']]
                   .dropna(subset=['nflId'])
                   .drop_duplicates('nflId'))
    df = df.merge(player_info, on='nflId', how='left')

    # Attach week from games
    if 'week' in tracking_df.columns:
        week_info = (tracking_df[['gameId', 'week']]
                     .drop_duplicates()
                     .groupby('gameId')['week'].first()
                     .reset_index())
        df = df.merge(week_info, on='gameId', how='left')

    print(f"\nDone. {len(df)} rows | {df['nflId'].nunique()} unique defenders.")
    return df


# ── Usage ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Building coverage features...")
    feature_df = build_coverage_features(tracking_info_df, play_info_df, verbose=True)
    feature_df.to_csv('Datasets/coverage_features.csv', index=False)
    print(feature_df.head())
