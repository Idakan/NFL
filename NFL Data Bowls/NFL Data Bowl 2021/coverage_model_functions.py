from constants import *
from libraries import *

  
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
              [['frameId', 'x', 'y', 's', 'dir', 'o','a']]
              .rename(columns={'x': 'x_d', 'y': 'y_d', 's': 's_d',
                               'dir': 'dir_d', 'o': 'o_d', 'a': 'a_d'})
              .sort_values('frameId'))
 
    off_df = (window_df[window_df['nflId'].isin(off_ids) & (window_df['position'] != 'QB')]
              [['frameId', 'nflId','displayName', 'x', 'y', 's', 'a', 'dir']]
              .rename(columns={'x': 'x_o', 'y': 'y_o', 's': 's_o', 'a': 'a_o', 'dir': 'dir_o'}))
 
    qb_df = (window_df[window_df['position'] == 'QB']
             [['frameId', 'x', 'y']]
             .rename(columns={'x': 'x_qb', 'y': 'y_qb'})
             .drop_duplicates('frameId'))
 
    tm_df = (window_df[window_df['nflId'].isin(other_def_ids)]
             [['frameId', 'nflId', 'x', 'y']]
             .rename(columns={'x': 'x_t', 'y': 'y_t'}))
 
    if len(def_df) < 2 or off_df.empty or tm_df.empty:
        return None
    if any(window_df['o'].isnull()):
       return None
 
    # ── Basic variance features ───────────────────────────────────────────────
    X_VAR     = def_df['x_d'].var()
    Y_VAR     = def_df['y_d'].var()
    SPEED_VAR = def_df['s_d'].var()
    ACCELERATION_VAR = def_df['a_d'].var()

    # Defender's direction vs orientation
    def_df['dir_o_diff'] = _angle_diff(def_df['dir_d'], def_df['o_d'])
    DIR_VS_ORIENT_DIFF_MEDIAN = def_df['dir_o_diff'].median()
    DIR_VS_ORIENT_DIFF_VAR = def_df['dir_o_diff'].var()
    DIR_VS_ORIENT_DIFF_MEAN = def_df['dir_o_diff'].mean()
 
    # ── Nearest offensive player per frame based on y position ────────────────────────────────────
    cb_off = def_df.merge(off_df, on='frameId')
    cb_off['dist_to_off'] = np.sqrt(
        (cb_off['x_d'] - cb_off['x_o'])**2 +
        (cb_off['y_d'] - cb_off['y_o'])**2
    )

    cb_off['angle_to_off'] = (
        90 - np.degrees(np.arctan2(
            cb_off['y_o'] - cb_off['y_d'],
            cb_off['x_o'] - cb_off['x_d']
        )) % 360
    )

    cb_off['orientation_vs_angle_to_off'] = abs(_angle_diff(cb_off['o_d'], cb_off['angle_to_off']))

    #cb_off['dist_to_off'] = (cb_off['y_d'] - cb_off['y_o']).abs()

    
    nearest_off = (cb_off
                   .loc[cb_off.groupby('frameId')['orientation_vs_angle_to_off'].idxmin()]
                   .copy()
                   .reset_index(drop=True)) 
    
    NEAREST_OFF = nearest_off['displayName']

    DIFF_X_VAR = nearest_off['x_o'].var() - nearest_off['x_d'].var()
    DIFF_Y_VAR = nearest_off['y_o'].var() - nearest_off['y_d'].var()
    DIFF_SPEED_VAR = nearest_off['s_o'].var() - nearest_off['s_d'].var()
    DIFF_ACCELERATION_VAR = nearest_off['a_o'].var() - nearest_off['a_d'].var()

    DIFF_X_MEDIAN = nearest_off['x_o'].median() - nearest_off['x_d'].median()
    DIFF_Y_MEDIAN = nearest_off['y_o'].median() - nearest_off['y_d'].median()
    DIFF_SPEED_MEDIAN = nearest_off['s_o'].median() - nearest_off['s_d'].median()
    DIFF_ACCELERATION_MEDIAN = nearest_off['a_o'].median() - nearest_off['a_d'].median()

    DIFF_X_MEAN = nearest_off['x_o'].mean() - nearest_off['x_d'].mean()
    DIFF_Y_MEAN = nearest_off['y_o'].mean() - nearest_off['y_d'].mean()
    DIFF_SPEED_MEAN = nearest_off['s_o'].mean() - nearest_off['s_d'].mean()
    DIFF_ACCELERATION_MEAN = nearest_off['a_o'].mean() - nearest_off['a_d'].mean()

    DIST_OFF_MEDIAN     = nearest_off['dist_to_off'].median()
    DIST_OFF_MEAN     = nearest_off['dist_to_off'].mean()
    DIST_OFF_VAR      = nearest_off['dist_to_off'].var()

    # Difference in movement direction between nearest receiver and defender
    nearest_off['dir_diff'] = _angle_diff(nearest_off['dir_o'], nearest_off['dir_d'])
    DIR_OFF_MEDIAN = nearest_off['dir_diff'].median()
    DIR_OFF_MEAN = nearest_off['dir_diff'].mean()
    DIR_OFF_VAR  = nearest_off['dir_diff'].var()

    # ── ORIENT_OFF: defender body orientation vs geometric angle to nearest receiver ──
    # Low value → defender is facing their man → man coverage signal
    # nearest_off already contains x_d, y_d, x_o, y_o, o_d from the merge above

    nearest_off['orient_diff_off'] = _angle_diff(nearest_off['o_d'], nearest_off['angle_to_off'])
    
    ORIENT_OFF_MEDIAN = nearest_off['orient_diff_off'].median()
    ORIENT_OFF_MEAN = nearest_off['orient_diff_off'].mean()
    ORIENT_OFF_VAR  = nearest_off['orient_diff_off'].var()

    # ── ORIENT: nearest receiver motion direction vs defender body orientation ─
    # Distinct from OFF_DIR (which compares movement directions).
    # This compares where the receiver is *going* to where the defender is *facing*.
    # Low value → defender's body tracks receiver's trajectory → man signal
    # nearest_off['orient_diff'] = _angle_diff(nearest_off['dir_o'], nearest_off['o_d'])
    # ORIENT_MEAN = nearest_off['orient_diff'].mean()
    # ORIENT_VAR  = nearest_off['orient_diff'].var()

 
    # ── Nearest defensive teammate per frame ──────────────────────────────────
    cb_tm = def_df.merge(tm_df, on='frameId')
    cb_tm['dist_to_tm'] = np.sqrt(
        (cb_tm['x_d'] - cb_tm['x_t'])**2 +
        (cb_tm['y_d'] - cb_tm['y_t'])**2
    )

    nearest_tm = cb_tm.groupby('frameId')['dist_to_tm'].min().reset_index()
    DIST_DEF_MEDIAN = nearest_tm['dist_to_tm'].median()
    DIST_DEF_MEAN = nearest_tm['dist_to_tm'].mean()
    DIST_DEF_VAR  = nearest_tm['dist_to_tm'].var()
 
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
 
    RAT_MEDIAN = ratio_df['ratio'].median()
    RAT_MEAN = ratio_df['ratio'].mean()
    RAT_VAR  = ratio_df['ratio'].var()
 
    # ── ORIENT_QB: defender body orientation vs geometric angle to QB ─────────
    # Low value → defender is watching the QB → zone coverage signal
    if not qb_df.empty:
        cb_qb = def_df.merge(qb_df, on='frameId', how='inner')
        if not cb_qb.empty:
            cb_qb['angle_to_qb'] = (
                90 - np.degrees(np.arctan2(
                    cb_qb['y_qb'] - cb_qb['y_d'],
                    cb_qb['x_qb'] - cb_qb['x_d']
                )) % 360
            )
            cb_qb['distance_to_qb'] = np.sqrt(
                (cb_qb['x_d'] - cb_qb['x_qb'])**2 +
                (cb_qb['y_d'] - cb_qb['y_qb'])**2
            )
            cb_qb['orient_diff_qb'] = _angle_diff(cb_qb['o_d'], cb_qb['angle_to_qb'])
            cb_qb['dir_diff_qb'] = _angle_diff(cb_qb['dir_d'], cb_qb['angle_to_qb'])
            DIST_QB_MEDIAN = cb_qb['distance_to_qb'].median()
            DIST_QB_MEAN = cb_qb['distance_to_qb'].mean()
            DIST_QB_VAR  = cb_qb['distance_to_qb'].var()
            ORIENT_QB_MEDIAN = cb_qb['orient_diff_qb'].median()
            ORIENT_QB_MEAN = cb_qb['orient_diff_qb'].mean()
            ORIENT_QB_VAR  = cb_qb['orient_diff_qb'].var()
            DIR_QB_MEDIAN    = cb_qb['dir_diff_qb'].median()
            DIR_QB_MEAN   = cb_qb['dir_diff_qb'].mean()
            DIR_QB_VAR     = cb_qb['dir_diff_qb'].var()

            

        else:
            DIST_QB_MEAN = DIR_QB_MEAN = ORIENT_QB_MEAN = DIST_QB_MEDIAN = DIST_QB_VAR = ORIENT_QB_MEDIAN = ORIENT_QB_VAR = DIR_QB_MEDIAN = DIR_QB_VAR = np.nan
    else:
        DIST_QB_MEAN = DIR_QB_MEAN = ORIENT_QB_MEAN = DIST_QB_MEDIAN = DIST_QB_VAR = ORIENT_QB_MEDIAN = ORIENT_QB_VAR = DIR_QB_MEDIAN = DIR_QB_VAR = np.nan
 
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
    O_FRONT_MEDIAN = float(np.median(np.cos(o_adj)))
    O_FRONT_VAR  = float(np.cos(o_adj).var())
 
    return dict(
        X_VAR=X_VAR, Y_VAR=Y_VAR, SPEED_VAR=SPEED_VAR, ACCELERATION_VAR=ACCELERATION_VAR,
        
        DIR_VS_ORIENT_DIFF_MEDIAN=DIR_VS_ORIENT_DIFF_MEDIAN, DIR_VS_ORIENT_DIFF_VAR=DIR_VS_ORIENT_DIFF_VAR, 
        DIR_VS_ORIENT_DIFF_MEAN=DIR_VS_ORIENT_DIFF_MEAN,
        
        DIFF_SPEED_VAR=DIFF_SPEED_VAR, DIFF_X_VAR=DIFF_X_VAR, 
        DIFF_Y_VAR=DIFF_Y_VAR, DIFF_ACCELERATION_VAR=DIFF_ACCELERATION_VAR,
        
        DIFF_SPEED_MEDIAN=DIFF_SPEED_MEDIAN, DIFF_X_MEDIAN=DIFF_X_MEDIAN, 
        DIFF_Y_MEDIAN=DIFF_Y_MEDIAN, DIFF_ACCELERATION_MEDIAN=DIFF_ACCELERATION_MEDIAN,

        DIFF_X_MEAN=DIFF_X_MEAN, DIFF_Y_MEAN=DIFF_Y_MEAN, DIFF_SPEED_MEAN=DIFF_SPEED_MEAN, 
        DIFF_ACCELERATION_MEAN=DIFF_ACCELERATION_MEAN,
        
        DIST_DEF_MEDIAN=DIST_DEF_MEDIAN, DIST_DEF_VAR=DIST_DEF_VAR,DIST_DEF_MEAN=DIST_DEF_MEAN,
        RAT_MEDIAN=RAT_MEDIAN, RAT_VAR=RAT_VAR,RAT_MEAN=RAT_MEAN,
        
        NEAREST_OFF=NEAREST_OFF,
        DIST_OFF_MEDIAN=DIST_OFF_MEDIAN, DIST_OFF_VAR=DIST_OFF_VAR,DIST_OFF_MEAN=DIST_OFF_MEAN,
        DIR_OFF_MEDIAN=DIR_OFF_MEDIAN, DIR_OFF_VAR=DIR_OFF_VAR,DIR_OFF_MEAN=DIR_OFF_MEAN,
        ORIENT_OFF_MEDIAN=ORIENT_OFF_MEDIAN, ORIENT_OFF_VAR=ORIENT_OFF_VAR,ORIENT_OFF_MEAN=ORIENT_OFF_MEAN,
        
        #LOS_DIST_SNAP=LOS_DIST_SNAP,
        
        DIST_QB_MEDIAN=DIST_QB_MEDIAN,         DIST_QB_VAR=DIST_QB_VAR,DIST_QB_MEAN=DIST_QB_MEAN,
        ORIENT_QB_MEDIAN=ORIENT_QB_MEDIAN,   ORIENT_QB_VAR=ORIENT_QB_VAR,ORIENT_QB_MEAN=ORIENT_QB_MEAN,
        DIR_QB_MEDIAN=DIR_QB_MEDIAN,         DIR_QB_VAR=DIR_QB_VAR,DIR_QB_MEAN=DIR_QB_MEAN,

        O_FRONT_MEAN=O_FRONT_MEAN, O_FRONT_VAR=O_FRONT_VAR,O_FRONT_MEDIAN=O_FRONT_MEDIAN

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
        pre_snap_rows = play_df[play_df['event'] == 'pre_snap']['frameId']
        snap_rows = play_df[play_df['event'] == 'ball_snap']['frameId']
        pass_rows = play_df[play_df['event'] == 'pass_event']['frameId']
 
        if snap_rows.empty or pass_rows.empty or pre_snap_rows.empty:
            continue
 
        pre_snap_frame = int(pre_snap_rows.min())
        snap_frame = int(snap_rows.min())
        pass_frame = int(pass_rows.min())
        max_frame  = int(play_df['frameId'].max())
 
        if snap_frame >= pass_frame:
            continue
 
        event_frames = {
            'pre_snap':   pre_snap_frame,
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
                        row[f'{feat_name}_{window_name}'] = val
 
            records.append(row)
 
    df = pd.DataFrame(records)
 
    # Attach position and display name
    player_info = (tracking_df[['nflId', 'position','jerseyNumber', 'displayName']]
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


def prepare_features(feature_df: pd.DataFrame) -> tuple:
    """
    Clean and scale the feature dataset.
 
    - Drops rows where > 50% of features are NaN (e.g. plays with no after_pass window)
    - Imputes remaining NaN with column median
    - Standardises to zero mean / unit variance
 
    Returns
    -------
    df        : cleaned DataFrame with scaled feature columns in-place
    feat_cols : list of feature columns that were actually present
    scaler    : fitted StandardScaler (save this to transform new data)
    """
    df = feature_df.copy()
    feat_cols = [c for c in FEATURE_COLS if c in df.columns]
 
    # Drop rows that are mostly empty
    df = df[df[feat_cols].isna().mean(axis=1) < 0.5].copy()
 
    # Impute with median — LOS_DIST_SNAP and after_pass features can be NaN
    df[feat_cols] = df[feat_cols].fillna(df[feat_cols].median())
 
    # Remove rows where RAT_MEAN is infinite (can happen if no teammates nearby)
    rat_cols = [c for c in feat_cols if 'RAT_MEAN' in c]
    df = df[~df[rat_cols].isin([np.inf, -np.inf]).any(axis=1)].copy()
 
    scaler = StandardScaler()
    df[feat_cols] = scaler.fit_transform(df[feat_cols])
 
    print(f"  {len(df)} observations, {len(feat_cols)} features")
    return df, feat_cols, scaler
 
 
# ── Step 2: Cluster with K-means ──────────────────────────────────────────────
 
def fit_kmeans(df, feat_cols, n_clusters=2, n_init=20, random_state=42):
    X = df[feat_cols].values
    km = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=random_state)
    df = df.copy()
    df['cluster'] = km.fit_predict(X)
    return km, df
 
 
# ── Step 3: Cluster with GMM (optional) ───────────────────────────────────────
 
def fit_gmm(df: pd.DataFrame,
            feat_cols: list,
            n_clusters: int = 2,
            n_init: int = 20,
            random_state: int = 42) -> tuple:
    """
    Fit a Gaussian Mixture Model (soft assignments).
 
    Returns
    -------
    gmm : fitted GaussianMixture object
    df  : input DataFrame with 'cluster', 'coverage', 'prob_man',
          'prob_zone' columns added
    """
    X = df[feat_cols].values
    gmm = GaussianMixture(n_components=n_clusters,
                          covariance_type='full',
                          n_init=n_init,
                          random_state=random_state)
    gmm.fit(X)
 
    df = df.copy()
    df['cluster'] = gmm.predict(X)
    probs = gmm.predict_proba(X)
    for k in range(n_clusters):
        df[f'prob_cluster_{k}'] = probs[:, k]
        print(f"  cluster {k}: {(df['cluster'] == k).mean():.1%} of plays")
 
    return gmm, df
 
 
# ── Step 4: PCA for visualisation ─────────────────────────────────────────────
 
def add_pca(df: pd.DataFrame, feat_cols: list, n_components: int = 2) -> tuple:
    """
    Fit PCA and append PC columns to df. Mirrors the R script's prcomp step.
 
    Returns
    -------
    pca : fitted PCA object
    df  : DataFrame with PC1, PC2, ... columns appended
    """
    pca = PCA(n_components=n_components)
    pcs = pca.fit_transform(df[feat_cols].values)
    for j in range(n_components):
        df[f'PC{j+1}'] = pcs[:, j]
 
    explained = pca.explained_variance_ratio_
    print(f"  PCA: PC1 {explained[0]:.1%}  PC2 {explained[1]:.1%}  "
          f"({sum(explained):.1%} total variance explained)")
    return pca, df
 
 
# ── Step 5: LOWO CV — choose number of clusters (optional, slow) ──────────────
 
def lowo_ari(df: pd.DataFrame,
             feat_cols: list,
             n_clusters: int,
             method: str = 'kmeans',
             n_init: int = 5) -> float:
    """
    Leave-one-week-out ARI to evaluate cluster stability.
    Requires a 'week' column in df.
 
    method : 'kmeans' or 'gmm'
    """
    if 'week' not in df.columns:
        raise ValueError("df must have a 'week' column for LOWO CV")
 
    weeks = sorted(df['week'].unique())
    ari_scores = []
 
    for week in weeks:
        train = df[df['week'] != week]
        test  = df[df['week'] == week]
 
        if len(test) < n_clusters or len(train) < n_clusters:
            continue
 
        X_train = train[feat_cols].values
        X_test  = test[feat_cols].values
 
        def _predict(X_fit, X_pred):
            if method == 'gmm':
                m = GaussianMixture(n_components=n_clusters, covariance_type='full',
                                    n_init=n_init, random_state=42)
                m.fit(X_fit)
                return m.predict(X_pred)
            else:
                m = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=42)
                m.fit(X_fit)
                return m.predict(X_pred)
 
        labels_from_train = _predict(X_train, X_test)
        labels_from_test  = _predict(X_test,  X_test)
        ari_scores.append(adjusted_rand_score(labels_from_train, labels_from_test))
 
    return float(np.mean(ari_scores)) if ari_scores else np.nan
 
 
def select_n_clusters(df: pd.DataFrame,
                      feat_cols: list,
                      g_range: range = range(2, 7),
                      method: str = 'kmeans',
                      n_init: int = 5) -> pd.DataFrame:
    """Search over G and return a DataFrame of (n_clusters, mean_ARI)."""
    results = []
    for g in g_range:
        print(f"  G={g}...", end=' ', flush=True)
        ari = lowo_ari(df, feat_cols, n_clusters=g, method=method, n_init=n_init)
        print(f"ARI={ari:.4f}")
        results.append({'n_clusters': g, 'mean_ARI': ari})
 
    results_df = pd.DataFrame(results).sort_values('mean_ARI', ascending=False)
    print(f"\nBest G = {int(results_df.iloc[0]['n_clusters'])}  "
          f"(ARI = {results_df.iloc[0]['mean_ARI']:.4f})")
    return results_df
 
 
# ── Full pipeline ──────────────────────────────────────────────────────────────
 
def run_pipeline(feature_df: pd.DataFrame,
                 method: str = 'kmeans',
                 n_clusters: int = 2,
                 find_best_g: bool = False,
                 n_init: int = 20) -> dict:
    """
    End-to-end pipeline.
 
    Parameters
    ----------
    feature_df  : output of build_coverage_features()
    method      : 'kmeans' (default) or 'gmm'
    n_clusters  : number of clusters (2 = man/zone)
    find_best_g : run LOWO CV to search for optimal G (slow, needs 'week' col)
    n_init      : random restarts for the clustering algorithm
 
    Returns
    -------
    dict with keys: df, model, scaler, feat_cols, pca, cluster_results
    """
    print("── Step 1: Preparing features ──────────────────────────────────")
    df, feat_cols, scaler = prepare_features(feature_df)
 
    if find_best_g:
        print(f"\n── Step 2: Selecting G via LOWO CV ({method}) ──────────────────")
        ari_df = select_n_clusters(df, feat_cols, method=method, n_init=5)
        n_clusters = int(ari_df.iloc[0]['n_clusters'])
    else:
        print(f"\n── Step 2: Using G={n_clusters} ────────────────────────────────")
 
    print(f"\n── Step 3: Fitting {method.upper()} (G={n_clusters}) ──────────────────")
    if method == 'gmm':
        model, df = fit_gmm(df, feat_cols, n_clusters=n_clusters, n_init=n_init)
    else:
        model, df = fit_kmeans(df, feat_cols, n_clusters=n_clusters, n_init=n_init)
 
    print("\n── Step 4: PCA ─────────────────────────────────────────────────")
    pca, df = add_pca(df, feat_cols)
 
    # Build output table
    out_cols = ['gameId', 'playId', 'nflId', 'displayName', 'position',
                'cluster', 'coverage']
    if 'prob_man' in df.columns:
        out_cols += ['prob_man', 'prob_zone']
    if 'week' in df.columns:
        out_cols.insert(3, 'week')
 
    cluster_results = df[[c for c in out_cols if c in df.columns]].copy()
 
    return dict(
        df=df,
        model=model,
        scaler=scaler,
        feat_cols=feat_cols,
        pca=pca,
        cluster_results=cluster_results,
    )
 
 
# ── Predict on new data ────────────────────────────────────────────────────────
 
def predict_coverage(new_feature_df: pd.DataFrame,
                     model,
                     scaler: StandardScaler,
                     feat_cols: list,
                     man_cluster: int = 0) -> pd.DataFrame:
    """
    Apply a fitted model (KMeans or GMM) to new feature data.
 
    man_cluster : which cluster index was labelled 'man' during training.
                  Check results['cluster_results'] to confirm.
    """
    df = new_feature_df.copy()
    existing = [c for c in feat_cols if c in df.columns]
    df[existing] = df[existing].fillna(df[existing].median())
    df[existing] = scaler.transform(df[existing])
 
    df['cluster'] = model.predict(df[existing].values)
    df['coverage'] = np.where(df['cluster'] == man_cluster, 'man', 'zone')
 
    if hasattr(model, 'predict_proba'):   # GMM only
        probs = model.predict_proba(df[existing].values)
        zone_cluster = 1 - man_cluster
        df['prob_man']  = probs[:, man_cluster]
        df['prob_zone'] = probs[:, zone_cluster]
 
    keep = ['gameId', 'playId', 'nflId', 'cluster', 'coverage']
    if 'prob_man' in df.columns:
        keep += ['prob_man', 'prob_zone']
    return df[[c for c in keep if c in df.columns]]
 
 