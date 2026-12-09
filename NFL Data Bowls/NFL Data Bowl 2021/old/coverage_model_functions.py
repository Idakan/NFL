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
 

# =====================================================================
# POST-SNAP MAN / ZONE / HYBRID COVERAGE CLUSTERING
#
# Design:
#   1. Uses post-snap tracking behavior, not pre-snap alignment.
#   2. Excludes likely rush/pressure defenders before clustering.
#   3. Measures stable defender-receiver pairing over time.
#   4. Supports 3 clusters by default:
#        - man_like
#        - zone_like
#        - hybrid_or_unknown
#   5. Uses training feature medians at prediction time.
# =====================================================================

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

TIME_FMT = "%Y-%m-%dT%H:%M:%S.%fZ"

# The behavior window begins just after snap, allowing players to
# release from their stance before pairing relationships are evaluated.
POST_SNAP_START_OFFSET = 2

# At NFL tracking frequency (~10 Hz), 25 frames are roughly 2.5 sec.
POST_SNAP_MAX_FRAMES = 25

# Defenders spending this fraction of the window meaningfully inside
# the offensive backfield are classified as rush/pressure candidates.
MAX_BACKFIELD_YARDS = 1.0
MIN_BACKFIELD_SHARE_FOR_RUSHER = 0.40

# Pairing-cost weights.
PAIR_WEIGHT_DISTANCE = 0.45
PAIR_WEIGHT_SPEED = 0.25
PAIR_WEIGHT_DIRECTION = 0.20
PAIR_WEIGHT_LAGGED_VELOCITY = 0.10

# Evaluate receiver-follow behavior under these reaction lags.
LAG_FRAMES = (1, 2, 3, 4, 5)

# Need enough frames to distinguish an actual coverage relationship
# from a one-frame alignment coincidence.
MIN_VALID_WINDOW_FRAMES = 6

# Default model behavior.
DEFAULT_N_CLUSTERS = 3
DEFAULT_N_INIT = 50
DEFAULT_RANDOM_STATE = 42


# ---------------------------------------------------------------------
# Low-level geometry helpers
# ---------------------------------------------------------------------

def _angle_diff(a, b):
    """
    Absolute angle difference in degrees, normalized to [0, 180].

    Supports pandas Series, NumPy arrays, or scalars.
    """
    diff = np.abs(a - b) % 360
    return np.where(diff <= 180, diff, 360 - diff)


def _normalized_depth(x, play_direction):
    """
    Normalize field X such that larger values always mean farther
    downfield in the defensive/deep direction.
    """
    return np.where(
        pd.Series(play_direction).eq("right"),
        x,
        -np.asarray(x),
    )


def _get_frame_id(play_df, event_name):
    """Return the first frameId for an event, or None."""
    frames = play_df.loc[
        play_df["event"].eq(event_name),
        "frameId",
    ]

    return None if frames.empty else int(frames.min())


def _get_frame(play_df, frame_id):
    """Return all tracking rows from a single frame."""
    if frame_id is None:
        return play_df.iloc[0:0].copy()

    return play_df.loc[
        play_df["frameId"].eq(frame_id)
    ].copy()


def _get_football_x(frame_df):
    """
    Return football X coordinate from one frame.

    Supports common BDB forms:
    - team == 'football'
    - displayName == 'football'
    - nflId is null
    """
    football = frame_df.loc[
        frame_df["team"].eq("football")
    ]

    if football.empty:
        football = frame_df.loc[
            frame_df["displayName"]
            .astype(str)
            .str.lower()
            .eq("football")
        ]

    if football.empty:
        football = frame_df.loc[
            frame_df["nflId"].isna()
        ]

    return None if football.empty else float(football["x"].median())


def _safe_std(series):
    """Standard deviation with a safe lower-bound check."""
    std = series.std()

    if pd.isna(std) or std == 0:
        return np.nan

    return std


def _safe_zscore_by_frame(pair_df, column):
    """
    Standardize one pairwise metric within each frame.

    Per-frame standardization prevents one metric's native unit
    (yards vs degrees vs yards/sec) from dominating pairing cost.
    """
    frame_mean = pair_df.groupby("frameId")[column].transform("mean")
    frame_std = pair_df.groupby("frameId")[column].transform("std")

    return (
        (pair_df[column] - frame_mean)
        / frame_std.replace(0, np.nan)
    ).fillna(0.0)


def _entropy_from_shares(shares):
    """
    Normalized entropy of receiver assignment shares.

    Returns:
      0.0 = one receiver dominates every valid frame
      1.0 = relationship evenly distributed across receivers
    """
    shares = shares.loc[shares.gt(0)]

    if len(shares) <= 1:
        return 0.0

    entropy = -(shares * np.log(shares)).sum()

    return float(entropy / np.log(len(shares)))


# ---------------------------------------------------------------------
# Window selection and role filtering
# ---------------------------------------------------------------------

def _get_coverage_window(
    play_df,
    start_offset=POST_SNAP_START_OFFSET,
    max_frames=POST_SNAP_MAX_FRAMES,
):
    """
    Build the post-snap behavioral window for one play.

    Window:
      max(ball_snap + start_offset, first post-snap frame)
      through
      min(pass_event, ball_snap + max_frames)

    Returns
    -------
    tuple
        (window_df, snap_frame_df, metadata)

    `metadata` contains:
        snap_frame
        end_frame
        los_x
        play_direction
    """
    snap_frame = _get_frame_id(play_df, "ball_snap")
    pass_frame = _get_frame_id(play_df, "pass_event")

    if snap_frame is None or pass_frame is None:
        return None, None, None

    if pass_frame <= snap_frame:
        return None, None, None

    snap_df = _get_frame(play_df, snap_frame)
    los_x = _get_football_x(snap_df)

    if los_x is None:
        return None, None, None

    start_frame = snap_frame + start_offset
    end_frame = min(
        pass_frame,
        snap_frame + max_frames,
    )

    if end_frame <= start_frame:
        return None, None, None

    window_df = play_df.loc[
        play_df["frameId"].between(
            start_frame,
            end_frame,
            inclusive="both",
        )
    ].copy()

    if window_df.empty:
        return None, None, None

    metadata = {
        "snap_frame": snap_frame,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "los_x": los_x,
        "play_direction": str(
            play_df["playDirection"].iloc[0]
        ),
    }

    return window_df, snap_df, metadata


def _get_player_groups(play_df):
    """
    Return offense and defense nflId sets for a play.

    Quarterbacks are deliberately excluded from offensive receiver
    candidates later, but remain available for contextual features.
    """
    players = play_df.loc[
        play_df["team"].ne("football")
        & play_df["nflId"].notna()
    ].copy()

    offensive_ids = set(
        players.loc[
            players["position"].isin(OFFENSIVE_POSITIONS),
            "nflId",
        ]
    )

    defensive_ids = set(
        players.loc[
            players["position"].isin(DEFENSIVE_POSITIONS),
            "nflId",
        ]
    )

    return offensive_ids, defensive_ids


def _rusher_diagnostics(
    defender_df,
    los_x,
    play_direction,
    max_backfield_yards=MAX_BACKFIELD_YARDS,
):
    """
    Compute defender backfield behavior.

    Positive normalized LOS depth:
        defender remains at/deeper than LOS.

    Negative normalized LOS depth:
        defender is in the offense's backfield.
    """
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
        pd.Series(depth_from_los)
        .lt(-max_backfield_yards)
        .mean()
    )

    return {
        "backfield_share": backfield_share,
        "min_depth_from_los": float(np.nanmin(depth_from_los)),
        "is_probable_rusher": (
            backfield_share >= MIN_BACKFIELD_SHARE_FOR_RUSHER
        ),
    }


# ---------------------------------------------------------------------
# Receiver pairing features
# ---------------------------------------------------------------------

def _lagged_velocity_error(pair_df, lag_frames=LAG_FRAMES):
    """
    Compute receiver-follow error using multiple reaction lags.

    For every defender-receiver pairing, compare defender velocity at
    frame t with receiver velocity at t-lag. Return the lowest median
    velocity mismatch across allowed lags.

    A smaller best error is man-like: the defender's movement can be
    explained by tracking one receiver with a realistic reaction delay.
    """
    if pair_df.empty:
        return pd.DataFrame(
            columns=[
                "nflId",
                "best_lagged_velocity_error",
                "best_follow_lag",
            ]
        )

    results = []

    for receiver_id, group in pair_df.groupby("nflId"):
        group = group.sort_values("frameId").copy()

        if len(group) < 3:
            continue

        best_error = np.inf
        best_lag = np.nan

        for lag in lag_frames:
            receiver_speed = group["s_o"].shift(lag)
            receiver_dir = group["dir_o"].shift(lag)

            valid = (
                receiver_speed.notna()
                & receiver_dir.notna()
                & group["s_d"].notna()
                & group["dir_d"].notna()
            )

            if valid.sum() < 3:
                continue

            speed_error = (
                group.loc[valid, "s_d"]
                - receiver_speed.loc[valid]
            ).abs()

            direction_error = _angle_diff(
                group.loc[valid, "dir_d"],
                receiver_dir.loc[valid],
            ) / 180.0

            # Direction mismatch is scaled into a roughly compatible
            # range with speed mismatch.
            error = speed_error + 2.0 * direction_error

            median_error = error.median()

            if median_error < best_error:
                best_error = median_error
                best_lag = lag

        if np.isfinite(best_error):
            results.append({
                "nflId": receiver_id,
                "best_lagged_velocity_error": best_error,
                "best_follow_lag": best_lag,
            })

    return pd.DataFrame(results)


def _compute_assignment_features(
    window_df,
    defender_id,
    receiver_ids,
    other_defender_ids,
):
    """
    Build post-snap coverage features for one defender.

    Critical design choice:
    The receiver relationship is selected by a multi-signal pairing
    cost, not by body orientation alone.

    Returns
    -------
    dict or None
        Numeric behavior features plus debug metadata.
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
        .rename(columns={
            "x": "x_d",
            "y": "y_d",
            "s": "s_d",
            "a": "a_d",
            "dir": "dir_d",
            "o": "o_d",
        })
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
                "a",
                "dir",
            ],
        ]
        .rename(columns={
            "nflId": "receiverId",
            "displayName": "receiverName",
            "x": "x_o",
            "y": "y_o",
            "s": "s_o",
            "a": "a_o",
            "dir": "dir_o",
        })
        .copy()
    )

    teammates = (
        window_df.loc[
            window_df["nflId"].isin(other_defender_ids),
            ["frameId", "nflId", "x", "y"],
        ]
        .rename(columns={
            "nflId": "teammateId",
            "x": "x_t",
            "y": "y_t",
        })
        .copy()
    )

    qb = (
        window_df.loc[
            window_df["position"].eq("QB"),
            ["frameId", "x", "y"],
        ]
        .rename(columns={
            "x": "x_qb",
            "y": "y_qb",
        })
        .drop_duplicates("frameId")
        .copy()
    )

    if (
        len(defender) < MIN_VALID_WINDOW_FRAMES
        or receivers.empty
    ):
        return None

    if defender["o_d"].isna().any():
        return None

    # -----------------------------------------------------------------
    # Pair every defender frame to every eligible receiver frame.
    # -----------------------------------------------------------------

    pair = defender.merge(
        receivers,
        on="frameId",
        how="inner",
    )

    if pair.empty:
        return None

    pair["distance"] = np.hypot(
        pair["x_d"] - pair["x_o"],
        pair["y_d"] - pair["y_o"],
    )

    pair["speed_diff"] = (
        pair["s_d"] - pair["s_o"]
    ).abs()

    pair["dir_diff"] = _angle_diff(
        pair["dir_d"],
        pair["dir_o"],
    )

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

    # Add lagged velocity-follow error for every receiver pairing.
    lag_error = _lagged_velocity_error(
        pair.rename(columns={"receiverId": "nflId"})
    ).rename(columns={"nflId": "receiverId"})

    pair = pair.merge(
        lag_error,
        on="receiverId",
        how="left",
    )

    # Standardize pair metrics within frame before combining them.
    pair["distance_z"] = _safe_zscore_by_frame(
        pair,
        "distance",
    )

    pair["speed_diff_z"] = _safe_zscore_by_frame(
        pair,
        "speed_diff",
    )

    pair["dir_diff_z"] = _safe_zscore_by_frame(
        pair,
        "dir_diff",
    )

    pair["lag_error_z"] = _safe_zscore_by_frame(
        pair.fillna({
            "best_lagged_velocity_error":
            pair["best_lagged_velocity_error"].median()
        }),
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

    pair["assignment_rank"] = (
        pair.groupby("frameId").cumcount() + 1
    )

    best = pair.loc[
        pair["assignment_rank"].eq(1)
    ].copy()

    second = (
        pair.loc[
            pair["assignment_rank"].eq(2),
            ["frameId", "assignment_cost"],
        ]
        .rename(columns={
            "assignment_cost": "second_assignment_cost"
        })
    )

    best = best.merge(
        second,
        on="frameId",
        how="left",
    )

    best["assignment_margin"] = (
        best["second_assignment_cost"]
        - best["assignment_cost"]
    )

    if len(best) < MIN_VALID_WINDOW_FRAMES:
        return None

    # -----------------------------------------------------------------
    # Stable receiver identity: central man-versus-zone evidence.
    # -----------------------------------------------------------------

    receiver_shares = best["receiverId"].value_counts(
        normalize=True
    )

    dominant_receiver_id = receiver_shares.index[0]
    dominant_receiver_share = float(receiver_shares.iloc[0])

    dominant_receiver_name = (
        best.loc[
            best["receiverId"].eq(dominant_receiver_id),
            "receiverName",
        ]
        .mode()
    )

    dominant_receiver_name = (
        dominant_receiver_name.iloc[0]
        if not dominant_receiver_name.empty
        else None
    )

    switches = max(
        int(best["receiverId"].ne(
            best["receiverId"].shift()
        ).sum()) - 1,
        0,
    )

    switch_rate = switches / max(len(best) - 1, 1)

    # -----------------------------------------------------------------
    # Defender relationship to teammates.
    # This is context only; it is not the primary assignment signal.
    # -----------------------------------------------------------------

    if teammates.empty:
        teammate_features = {
            "nearest_teammate_distance_median": np.nan,
            "nearest_teammate_distance_mean": np.nan,
        }
    else:
        defender_teammate = defender.merge(
            teammates,
            on="frameId",
            how="inner",
        )

        defender_teammate["teammate_distance"] = np.hypot(
            defender_teammate["x_d"]
            - defender_teammate["x_t"],
            defender_teammate["y_d"]
            - defender_teammate["y_t"],
        )

        nearest_teammate = (
            defender_teammate
            .groupby("frameId")["teammate_distance"]
            .min()
        )

        teammate_features = {
            "nearest_teammate_distance_median":
            nearest_teammate.median(),
            "nearest_teammate_distance_mean":
            nearest_teammate.mean(),
        }

    # -----------------------------------------------------------------
    # Defender orientation / quarterback context.
    # These remain secondary signals, not receiver-assignment rules.
    # -----------------------------------------------------------------

    defender["dir_orient_diff"] = _angle_diff(
        defender["dir_d"],
        defender["o_d"],
    )

    if qb.empty:
        qb_features = {
            "distance_to_qb_median": np.nan,
            "orient_to_qb_diff_median": np.nan,
            "dir_to_qb_diff_median": np.nan,
        }
    else:
        defender_qb = defender.merge(
            qb,
            on="frameId",
            how="inner",
        )

        defender_qb["distance_to_qb"] = np.hypot(
            defender_qb["x_d"] - defender_qb["x_qb"],
            defender_qb["y_d"] - defender_qb["y_qb"],
        )

        defender_qb["angle_to_qb"] = (
            90
            - np.degrees(
                np.arctan2(
                    defender_qb["y_qb"]
                    - defender_qb["y_d"],
                    defender_qb["x_qb"]
                    - defender_qb["x_d"],
                )
            )
        ) % 360

        defender_qb["orient_to_qb_diff"] = _angle_diff(
            defender_qb["o_d"],
            defender_qb["angle_to_qb"],
        )

        defender_qb["dir_to_qb_diff"] = _angle_diff(
            defender_qb["dir_d"],
            defender_qb["angle_to_qb"],
        )

        qb_features = {
            "distance_to_qb_median":
            defender_qb["distance_to_qb"].median(),

            "orient_to_qb_diff_median":
            defender_qb["orient_to_qb_diff"].median(),

            "dir_to_qb_diff_median":
            defender_qb["dir_to_qb_diff"].median(),
        }

    # Defender's body orientation relative to the LOS.
    # Positive near 1: faces LOS / QB side.
    # Negative near -1: faces downfield / receiver route direction.
    direction = defender["playDirection"].iloc[0]

    orient_adjustment = np.where(
        direction == "left",
        np.deg2rad(defender["o_d"] - 90),
        np.deg2rad(defender["o_d"] - 270),
    )

    o_front = np.cos(orient_adjustment)

    # -----------------------------------------------------------------
    # Numeric-only features. Receiver identity is debug information.
    # -----------------------------------------------------------------

    return {
        # Stable one-receiver pairing: core coverage evidence.
        "dominant_receiver_share":
        dominant_receiver_share,

        "receiver_assignment_entropy":
        _entropy_from_shares(receiver_shares),

        "receiver_assignment_switches":
        switches,

        "receiver_assignment_switch_rate":
        switch_rate,

        "assignment_cost_median":
        best["assignment_cost"].median(),

        "assignment_cost_mean":
        best["assignment_cost"].mean(),

        "assignment_margin_median":
        best["assignment_margin"].median(),

        "assignment_margin_mean":
        best["assignment_margin"].mean(),

        "distance_to_best_receiver_median":
        best["distance"].median(),

        "distance_to_best_receiver_mean":
        best["distance"].mean(),

        "distance_to_best_receiver_var":
        best["distance"].var(),

        "speed_diff_to_best_receiver_median":
        best["speed_diff"].median(),

        "dir_diff_to_best_receiver_median":
        best["dir_diff"].median(),

        "orient_to_best_receiver_diff_median":
        best["orient_to_receiver_diff"].median(),

        "best_lagged_velocity_error_median":
        best["best_lagged_velocity_error"].median(),

        "best_follow_lag_median":
        best["best_follow_lag"].median(),

        # Movement and body-orientation context.
        "defender_speed_var":
        defender["s_d"].var(),

        "defender_acceleration_var":
        defender["a_d"].var(),

        "dir_vs_orient_diff_median":
        defender["dir_orient_diff"].median(),

        "dir_vs_orient_diff_var":
        defender["dir_orient_diff"].var(),

        "o_front_mean":
        float(o_front.mean()),

        "o_front_median":
        float(np.median(o_front)),

        # Teammate / structure context.
        **teammate_features,

        # QB-read context.
        **qb_features,

        # Debug metadata: never include in clustering feature columns.
        "dominant_receiver_id":
        dominant_receiver_id,

        "dominant_receiver_name":
        dominant_receiver_name,

        "window_frame_count":
        int(len(best)),
    }


# ---------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------

def build_post_snap_coverage_features(
    tracking_df,
    verbose=True,
    start_offset=POST_SNAP_START_OFFSET,
    max_frames=POST_SNAP_MAX_FRAMES,
    max_backfield_yards=MAX_BACKFIELD_YARDS,
    min_backfield_share=MIN_BACKFIELD_SHARE_FOR_RUSHER,
):
    """
    Build one row per defender-play using post-snap behavior only.

    Output includes `coverage_role`:
        coverage_candidate
        probable_rusher
        insufficient_tracking

    Do not cluster `probable_rusher` rows with man/zone coverage rows.
    """

    records = []

    grouped = tracking_df.groupby(
        ["gameId", "playId"],
        sort=False,
    )

    total_plays = grouped.ngroups

    for index, ((game_id, play_id), play_df) in enumerate(grouped):

        if verbose and index % 50 == 0:
            print(
                f"  {index:,}/{total_plays:,} plays processed..."
            )

        window_df, snap_df, metadata = _get_coverage_window(
            play_df,
            start_offset=start_offset,
            max_frames=max_frames,
        )

        if window_df is None:
            continue

        offensive_ids, defensive_ids = _get_player_groups(play_df)

        if not offensive_ids or not defensive_ids:
            continue

        player_info = (
            play_df.loc[
                play_df["nflId"].isin(defensive_ids),
                ["nflId", "displayName", "position"],
            ]
            .drop_duplicates("nflId")
        )

        for defender_id in defensive_ids:
            defender_window = window_df.loc[
                window_df["nflId"].eq(defender_id)
            ].copy()

            info = player_info.loc[
                player_info["nflId"].eq(defender_id)
            ]

            display_name = (
                info["displayName"].iloc[0]
                if not info.empty
                else None
            )

            position = (
                info["position"].iloc[0]
                if not info.empty
                else None
            )

            row = {
                "gameId": game_id,
                "playId": play_id,
                "nflId": defender_id,
                "displayName": display_name,
                "position": position,
                "window_start_frame":
                metadata["start_frame"],
                "window_end_frame":
                metadata["end_frame"],
                "ball_snap_frame":
                metadata["snap_frame"],
            }

            rusher = _rusher_diagnostics(
                defender_df=defender_window,
                los_x=metadata["los_x"],
                play_direction=metadata["play_direction"],
                max_backfield_yards=max_backfield_yards,
            )

            row.update(rusher)

            if (
                len(defender_window)
                < MIN_VALID_WINDOW_FRAMES
            ):
                row["coverage_role"] = (
                    "insufficient_tracking"
                )

                records.append(row)
                continue

            if (
                rusher["backfield_share"]
                >= min_backfield_share
            ):
                row["coverage_role"] = "probable_rusher"

                records.append(row)
                continue

            features = _compute_assignment_features(
                window_df=window_df,
                defender_id=defender_id,
                receiver_ids=offensive_ids,
                other_defender_ids=(
                    defensive_ids - {defender_id}
                ),
            )

            if features is None:
                row["coverage_role"] = (
                    "insufficient_tracking"
                )
            else:
                row["coverage_role"] = (
                    "coverage_candidate"
                )
                row.update(features)

            records.append(row)

    features_df = pd.DataFrame(records)

    if features_df.empty:
        return features_df

    if "week" in tracking_df.columns:
        week_lookup = (
            tracking_df[
                ["gameId", "week"]
            ]
            .drop_duplicates("gameId")
        )

        features_df = features_df.merge(
            week_lookup,
            on="gameId",
            how="left",
        )

    print(
        f"\nDone. {len(features_df):,} defender-play rows."
    )

    print(
        features_df["coverage_role"]
        .value_counts(dropna=False)
        .to_string()
    )

    return features_df


# ---------------------------------------------------------------------
# Feature preparation
# ---------------------------------------------------------------------

CORE_FEATURES = [
    # Receiver-assignment persistence: strongest evidence.
    "dominant_receiver_share",
    "receiver_assignment_entropy",
    "receiver_assignment_switch_rate",
    "assignment_cost_median",
    "assignment_margin_median",
    "distance_to_best_receiver_median",
    "speed_diff_to_best_receiver_median",
    "dir_diff_to_best_receiver_median",
    "best_lagged_velocity_error_median",

    # Secondary behavior and QB-read context.
    "orient_to_best_receiver_diff_median",
    "orient_to_qb_diff_median",
    "dir_to_qb_diff_median",
    "o_front_mean",
    "dir_vs_orient_diff_median",

    # Structure context.
    "nearest_teammate_distance_median",
]


def prepare_coverage_features(
    feature_df,
    feature_columns=CORE_FEATURES,
    coverage_role="coverage_candidate",
    max_missing_fraction=0.35,
):
    """
    Prepare coverage-candidate rows for unsupervised learning.

    - Excludes likely rushers and insufficient-tracking rows.
    - Keeps only deliberately chosen post-snap behavior features.
    - Converts infinite values to NaN.
    - Drops excessively incomplete rows.
    - Fits median imputation and a StandardScaler.

    Returns
    -------
    tuple
        prepared_df
        feature_columns
        feature_medians
        scaler
    """

    df = feature_df.loc[
        feature_df["coverage_role"].eq(coverage_role)
    ].copy()

    feature_columns = [
        column
        for column in feature_columns
        if column in df.columns
    ]

    if not feature_columns:
        raise ValueError(
            "None of the requested feature columns exist."
        )

    df[feature_columns] = (
        df[feature_columns]
        .replace([np.inf, -np.inf], np.nan)
    )

    df = df.loc[
        df[feature_columns]
        .isna()
        .mean(axis=1)
        .le(max_missing_fraction)
    ].copy()

    if df.empty:
        raise ValueError(
            "No rows remain after feature-quality filtering."
        )

    feature_medians = df[feature_columns].median()

    df[feature_columns] = df[
        feature_columns
    ].fillna(feature_medians)

    scaler = StandardScaler()

    df[feature_columns] = scaler.fit_transform(
        df[feature_columns]
    )

    print(
        f"  {len(df):,} coverage candidates | "
        f"{len(feature_columns)} behavioral features"
    )

    return (
        df,
        feature_columns,
        feature_medians,
        scaler,
    )


# ---------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------

def fit_coverage_gmm(
    prepared_df,
    feature_columns,
    n_clusters=DEFAULT_N_CLUSTERS,
    n_init=DEFAULT_N_INIT,
    random_state=DEFAULT_RANDOM_STATE,
):
    """
    Fit GMM to coverage behavior.

    GMM is preferred over K-means because:
    - assignment behavior often overlaps;
    - uncertainty is useful;
    - hybrid/pattern-match behavior may not be spherical.
    """

    X = prepared_df[feature_columns].to_numpy()

    model = GaussianMixture(
        n_components=n_clusters,
        covariance_type="full",
        n_init=n_init,
        random_state=random_state,
    )

    output = prepared_df.copy()

    output["cluster"] = model.fit_predict(X)

    probabilities = model.predict_proba(X)

    for cluster_id in range(n_clusters):
        output[f"prob_cluster_{cluster_id}"] = (
            probabilities[:, cluster_id]
        )

    output["cluster_confidence"] = probabilities.max(axis=1)

    return model, output


def fit_coverage_kmeans(
    prepared_df,
    feature_columns,
    n_clusters=DEFAULT_N_CLUSTERS,
    n_init=DEFAULT_N_INIT,
    random_state=DEFAULT_RANDOM_STATE,
):
    """
    Optional K-means baseline.

    Use GMM as the default; retain K-means primarily to compare
    whether your behavioral feature space forms robust clusters.
    """

    X = prepared_df[feature_columns].to_numpy()

    model = KMeans(
        n_clusters=n_clusters,
        n_init=n_init,
        random_state=random_state,
    )

    output = prepared_df.copy()
    output["cluster"] = model.fit_predict(X)

    # Distance-derived confidence is not a probability, but it can
    # identify highly ambiguous points near cluster boundaries.
    distances = model.transform(X)

    output["cluster_confidence"] = (
        1.0
        - distances.min(axis=1)
        / np.maximum(distances.sum(axis=1), 1e-9)
    )

    return model, output


# ---------------------------------------------------------------------
# Cluster interpretation
# ---------------------------------------------------------------------

def describe_coverage_clusters(
    clustered_df,
    feature_columns,
):
    """
    Return raw-scale cluster profiles.

    Important:
    Call this on an unscaled copy when possible. The function still
    works on standardized values, but unscaled medians are easier to
    interpret.

    Man-like cluster profile should generally show:
      - higher dominant_receiver_share
      - lower entropy
      - lower switch rate
      - lower pairing cost
      - lower lagged velocity-follow error

    Zone-like cluster profile should generally show the opposite.
    """

    available = [
        col
        for col in feature_columns
        if col in clustered_df.columns
    ]

    profile = (
        clustered_df
        .groupby("cluster")[available]
        .median()
        .T
    )

    counts = (
        clustered_df["cluster"]
        .value_counts()
        .sort_index()
        .rename("n_rows")
        .to_frame()
    )

    return profile, counts


def infer_cluster_labels(clustered_df):
    """
    Assign semantic labels using unscaled behavioral features.

    This is a heuristic starting point, not ground truth. Man-like
    behavior gets a high score for:
      - dominant receiver share
      - low entropy
      - low switching
      - low lagged follow error

    For 3+ clusters:
      highest score -> man_like
      lowest score  -> zone_like
      remaining     -> hybrid_or_unknown

    Returns
    -------
    dict
        {cluster_id: label}
    """

    required = [
        "dominant_receiver_share",
        "receiver_assignment_entropy",
        "receiver_assignment_switch_rate",
        "best_lagged_velocity_error_median",
    ]

    missing = [
        col
        for col in required
        if col not in clustered_df.columns
    ]

    if missing:
        raise ValueError(
            "Cannot infer labels; missing: "
            f"{missing}"
        )

    profile = (
        clustered_df
        .groupby("cluster")[required]
        .median()
        .copy()
    )

    standardized = (
        profile - profile.mean()
    ) / profile.std().replace(0, 1)

    profile["man_likeness_score"] = (
        standardized["dominant_receiver_share"]
        - standardized["receiver_assignment_entropy"]
        - standardized[
            "receiver_assignment_switch_rate"
        ]
        - standardized[
            "best_lagged_velocity_error_median"
        ]
    )

    ranked = profile[
        "man_likeness_score"
    ].sort_values()

    labels = {
        cluster_id: "hybrid_or_unknown"
        for cluster_id in ranked.index
    }

    if len(ranked) == 1:
        labels[ranked.index[0]] = "unknown"

    elif len(ranked) == 2:
        labels[ranked.index[0]] = "zone_like"
        labels[ranked.index[-1]] = "man_like"

    else:
        labels[ranked.index[0]] = "zone_like"
        labels[ranked.index[-1]] = "man_like"

    return labels


def apply_cluster_labels(
    clustered_df,
    cluster_labels,
    min_confidence=0.55,
):
    """
    Add coverage labels.

    Low-confidence cluster assignments become `hybrid_or_unknown`,
    even if their parent cluster has a man/zone semantic label.
    """

    output = clustered_df.copy()

    output["coverage"] = output["cluster"].map(
        cluster_labels
    ).fillna("hybrid_or_unknown")

    if "cluster_confidence" in output.columns:
        output.loc[
            output["cluster_confidence"].lt(
                min_confidence
            ),
            "coverage",
        ] = "hybrid_or_unknown"

    return output


# ---------------------------------------------------------------------
# PCA diagnostics
# ---------------------------------------------------------------------

def add_coverage_pca(
    clustered_df,
    feature_columns,
    n_components=2,
):
    """
    Add PCA components for inspection / plotting.

    PCA is diagnostic only. Do not use it as a replacement for the
    full behavioral feature space in clustering.
    """

    pca = PCA(n_components=n_components)

    output = clustered_df.copy()

    components = pca.fit_transform(
        output[feature_columns].to_numpy()
    )

    for component_id in range(n_components):
        output[f"PC{component_id + 1}"] = (
            components[:, component_id]
        )

    explained = pca.explained_variance_ratio_

    print(
        "  PCA explained variance: "
        + ", ".join(
            f"PC{i + 1}={value:.1%}"
            for i, value in enumerate(explained)
        )
    )

    return pca, output


# ---------------------------------------------------------------------
# Full training pipeline
# ---------------------------------------------------------------------

def run_post_snap_coverage_pipeline(
    tracking_df,
    method="gmm",
    n_clusters=DEFAULT_N_CLUSTERS,
    n_init=DEFAULT_N_INIT,
    random_state=DEFAULT_RANDOM_STATE,
    start_offset=POST_SNAP_START_OFFSET,
    max_frames=POST_SNAP_MAX_FRAMES,
    max_backfield_yards=MAX_BACKFIELD_YARDS,
    min_backfield_share=MIN_BACKFIELD_SHARE_FOR_RUSHER,
    min_confidence=0.55,
    verbose=True,
):
    """
    Train an unsupervised actual-coverage classifier.

    Returns
    -------
    dict containing:
        feature_df              all defenders, including rushers
        prepared_df             scaled coverage-candidate inputs
        clustered_df            coverage candidates with labels
        non_coverage_df         probable rushers / insufficient rows
        model                   fitted GMM or K-means model
        scaler                  fitted StandardScaler
        feature_columns         exact fitted feature list
        feature_medians         training medians for inference
        pca                     fitted PCA
        cluster_labels          cluster-id -> semantic label mapping
        cluster_profile         diagnostic feature medians by cluster
        cluster_counts          observation count by cluster
    """

    print(
        "── Step 1: Building post-snap behavior features "
        "────────────────"
    )

    feature_df = build_post_snap_coverage_features(
        tracking_df=tracking_df,
        verbose=verbose,
        start_offset=start_offset,
        max_frames=max_frames,
        max_backfield_yards=max_backfield_yards,
        min_backfield_share=min_backfield_share,
    )

    if feature_df.empty:
        raise ValueError(
            "No defender features were created."
        )

    print(
        "\n── Step 2: Preparing coverage candidates "
        "────────────────────"
    )

    prepared_df, feature_columns, feature_medians, scaler = (
        prepare_coverage_features(feature_df)
    )

    print(
        f"\n── Step 3: Fitting {method.upper()} "
        f"with G={n_clusters} ───────────────────"
    )

    if method.lower() == "gmm":
        model, clustered_df = fit_coverage_gmm(
            prepared_df=prepared_df,
            feature_columns=feature_columns,
            n_clusters=n_clusters,
            n_init=n_init,
            random_state=random_state,
        )

    elif method.lower() == "kmeans":
        model, clustered_df = fit_coverage_kmeans(
            prepared_df=prepared_df,
            feature_columns=feature_columns,
            n_clusters=n_clusters,
            n_init=n_init,
            random_state=random_state,
        )

    else:
        raise ValueError(
            "method must be either 'gmm' or 'kmeans'"
        )

    # The data inside clustered_df are scaled. Reconstruct a raw-scale
    # version for readable cluster interpretation.
    raw_for_profiles = clustered_df.copy()

    raw_for_profiles[feature_columns] = scaler.inverse_transform(
        clustered_df[feature_columns]
    )

    cluster_labels = infer_cluster_labels(
        raw_for_profiles
    )

    clustered_df = apply_cluster_labels(
        clustered_df=clustered_df,
        cluster_labels=cluster_labels,
        min_confidence=min_confidence,
    )

    raw_for_profiles["coverage"] = (
        clustered_df["coverage"].values
    )

    print("\n── Step 4: Cluster labels ─────────────────────────────────")

    for cluster_id in sorted(cluster_labels):
        cluster_size = int(
            clustered_df["cluster"].eq(cluster_id).sum()
        )

        print(
            f"  Cluster {cluster_id}: "
            f"{cluster_labels[cluster_id]} "
            f"({cluster_size:,} defender-plays)"
        )

    print("\n── Step 5: PCA diagnostics ───────────────────────────────")

    pca, clustered_df = add_coverage_pca(
        clustered_df=clustered_df,
        feature_columns=feature_columns,
    )

    cluster_profile, cluster_counts = (
        describe_coverage_clusters(
            raw_for_profiles,
            feature_columns,
        )
    )

    non_coverage_df = feature_df.loc[
        ~feature_df["coverage_role"].eq(
            "coverage_candidate"
        )
    ].copy()

    result_columns = [
        "gameId",
        "playId",
        "nflId",
        "displayName",
        "position",
        "coverage_role",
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

    cluster_results = clustered_df[
        [
            column
            for column in result_columns
            if column in clustered_df.columns
        ]
    ].copy()

    return {
        "feature_df": feature_df,
        "prepared_df": prepared_df,
        "clustered_df": clustered_df,
        "cluster_results": cluster_results,
        "non_coverage_df": non_coverage_df,
        "model": model,
        "scaler": scaler,
        "feature_columns": feature_columns,
        "feature_medians": feature_medians,
        "pca": pca,
        "cluster_labels": cluster_labels,
        "cluster_profile": cluster_profile,
        "cluster_counts": cluster_counts,
    }


# ---------------------------------------------------------------------
# Prediction on new tracking data
# ---------------------------------------------------------------------

def predict_post_snap_coverage(
    tracking_df,
    fitted_result,
    min_confidence=0.55,
    verbose=False,
):
    """
    Apply a previously fitted model to new tracking data.

    Uses exactly:
      - the saved feature list;
      - the saved training medians;
      - the saved scaler;
      - the saved semantic cluster mapping.

    This prevents batch-dependent imputation and feature mismatch.
    """

    feature_df = build_post_snap_coverage_features(
        tracking_df=tracking_df,
        verbose=verbose,
    )

    if feature_df.empty:
        return feature_df

    output = feature_df.copy()

    candidate_mask = output["coverage_role"].eq(
        "coverage_candidate"
    )

    candidate_df = output.loc[candidate_mask].copy()

    if candidate_df.empty:
        output["coverage"] = "not_coverage_candidate"
        return output

    feature_columns = fitted_result["feature_columns"]
    feature_medians = fitted_result["feature_medians"]
    scaler = fitted_result["scaler"]
    model = fitted_result["model"]

    for column in feature_columns:
        if column not in candidate_df.columns:
            candidate_df[column] = np.nan

    candidate_df[feature_columns] = (
        candidate_df[feature_columns]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(feature_medians)
    )

    X = scaler.transform(
        candidate_df[feature_columns]
    )

    candidate_df["cluster"] = model.predict(X)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)

        for cluster_id in range(
            probabilities.shape[1]
        ):
            candidate_df[f"prob_cluster_{cluster_id}"] = (
                probabilities[:, cluster_id]
            )

        candidate_df["cluster_confidence"] = (
            probabilities.max(axis=1)
        )

    else:
        distances = model.transform(X)

        candidate_df["cluster_confidence"] = (
            1.0
            - distances.min(axis=1)
            / np.maximum(distances.sum(axis=1), 1e-9)
        )

    candidate_df = apply_cluster_labels(
        clustered_df=candidate_df,
        cluster_labels=fitted_result["cluster_labels"],
        min_confidence=min_confidence,
    )

    output["coverage"] = "not_coverage_candidate"

    output = output.merge(
        candidate_df[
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

    if "coverage_prediction" in output.columns:
        output["coverage"] = output[
            "coverage_prediction"
        ].fillna(output["coverage"])

        output = output.drop(
            columns="coverage_prediction"
        )

    return output


# =====================================================================
# Example training usage
# =====================================================================

# results = run_post_snap_coverage_pipeline(
#     tracking_df=tracking_info_df,
#     method="gmm",
#     n_clusters=3,
#     start_offset=2,
#     max_frames=25,
#     max_backfield_yards=1.0,
#     min_backfield_share=0.40,
#     min_confidence=0.55,
#     verbose=True,
# )
#
# results["cluster_results"].head()
# results["cluster_profile"]
# results["cluster_counts"]


# =====================================================================
# Example prediction usage
# =====================================================================

# predicted = predict_post_snap_coverage(
#     tracking_df=new_tracking_info_df,
#     fitted_result=results,
# )
#
# predicted[
#     [
#         "gameId",
#         "playId",
#         "displayName",
#         "position",
#         "coverage_role",
#         "coverage",
#         "cluster_confidence",
#     ]
# ].head()


 