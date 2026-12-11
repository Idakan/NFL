import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
import warnings
warnings.filterwarnings('ignore')

try:
    from .coverage_features import FEATURE_COLS, METRICS, WINDOWS
except ImportError:
    from coverage_features import FEATURE_COLS, METRICS, WINDOWS


# ── Step 1: Prepare features ───────────────────────────────────────────────────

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

    # Support both the legacy unsuffixed feature names and the
    # before_pass/after_pass names emitted by coverage_features.py.
    feature_aliases = {
        'VAR_X': 'X_VAR',
        'VAR_Y': 'Y_VAR',
        'SPEED_VAR': 'SPEED_VAR',
        'OFF_MEAN': 'DIST_OFF_MEAN',
        'OFF_VAR': 'DIST_OFF_VAR',
        'DEF_MEAN': 'DIST_DEF_MEAN',
        'DEF_VAR': 'DIST_DEF_VAR',
        'OFF_DIR_MEAN': 'DIR_OFF_MEAN',
        'OFF_DIR_VAR': 'DIR_OFF_VAR',
        'RAT_MEAN': 'RAT_MEAN',
        'RAT_VAR': 'RAT_VAR',
        'O_FRONT_MEAN': 'O_FRONT_MEAN',
        'LOS_DIST_SNAP': 'LOS_DIST_SNAP',
        'ORIENT_OFF_MEAN': 'ORIENT_OFF_MEAN',
        'ORIENT_OFF_VAR': 'ORIENT_OFF_VAR',
        'ORIENT_QB_MEAN': 'ORIENT_QB_MEAN',
        'ORIENT_QB_VAR': 'ORIENT_QB_VAR',
        'ORIENT_MEAN': 'DIR_VS_ORIENT_DIFF_MEAN',
        'ORIENT_VAR': 'DIR_VS_ORIENT_DIFF_VAR',
    }

    canonical_cols = {}
    for legacy_name in FEATURE_COLS:
        candidates = [
            legacy_name,
            feature_aliases.get(legacy_name, legacy_name),
            f"{feature_aliases.get(legacy_name, legacy_name)}_before_pass",
        ]
        source = next((name for name in candidates if name in df.columns), None)
        if source is not None:
            canonical_cols[legacy_name] = source

    if not canonical_cols:
        raise ValueError(
            "No clustering features were found. Expected legacy names or "
            "*_before_pass columns in coverage feature data."
        )

    df = df.copy()
    for canonical_name, source_name in canonical_cols.items():
        df[canonical_name] = df[source_name]

    feat_cols = list(canonical_cols)

    # Drop rows that are mostly empty
    df = df[df[feat_cols].isna().mean(axis=1) < 0.5].copy()
    if df.empty:
        raise ValueError("No feature rows remain after removing mostly-empty observations.")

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

def fit_kmeans(df: pd.DataFrame,
               feat_cols: list,
               n_clusters: int = 2,
               n_init: int = 20,
               random_state: int = 42) -> tuple:
    """
    Fit K-means and return cluster labels (0, 1, ...).
    With a fixed random_state the labelling is deterministic — inspect
    cluster means after the first run to decide which is man vs zone.

    Returns
    -------
    km : fitted KMeans object
    df : input DataFrame with 'cluster' column added
    """
    X = df[feat_cols].values
    km = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=random_state)
    df = df.copy()
    df['cluster'] = km.fit_predict(X)

    for k in range(n_clusters):
        print(f"  cluster {k}: {(df['cluster'] == k).mean():.1%} of plays")

    return km, df


# ── Step 3: Cluster with GMM (optional) ───────────────────────────────────────

def fit_gmm(df: pd.DataFrame,
            feat_cols: list,
            n_clusters: int = 2,
            n_init: int = 20,
            random_state: int = 42) -> tuple:
    """
    Fit a GMM and return hard cluster labels plus soft probabilities (0, 1, ...).
    With a fixed random_state the labelling is deterministic — inspect
    cluster means after the first run to decide which is man vs zone.

    Returns
    -------
    gmm : fitted GaussianMixture object
    df  : input DataFrame with 'cluster' and 'prob_cluster_k' columns added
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
    n_components = min(n_components, len(feat_cols), len(df))
    if n_components < 1:
        raise ValueError("PCA requires at least one feature and one observation.")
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
    if method not in {'kmeans', 'gmm'}:
        raise ValueError("method must be 'kmeans' or 'gmm'")
    if n_clusters < 2:
        raise ValueError("n_clusters must be at least 2")

    print("── Step 1: Preparing features ──────────────────────────────────")
    df, feat_cols, scaler = prepare_features(feature_df)
    if n_clusters > len(df):
        raise ValueError(
            f"n_clusters={n_clusters} exceeds the {len(df)} prepared observations"
        )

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

    if n_clusters == 2:
        if 'ORIENT_OFF_MEAN' in feat_cols:
            cluster_means = df.groupby('cluster')['ORIENT_OFF_MEAN'].mean()
            man_cluster = int(cluster_means.idxmin())
        else:
            man_cluster = 0

        df['coverage'] = df['cluster'].map(
            lambda cluster: 'man' if cluster == man_cluster else 'zone'
        )

        if 'prob_cluster_0' in df.columns:
            zone_cluster = 1 - man_cluster
            df['prob_man'] = df[f'prob_cluster_{man_cluster}']
            df['prob_zone'] = df[f'prob_cluster_{zone_cluster}']
    else:
        df['coverage'] = df['cluster'].astype(str)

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

    print("\n── Coverage breakdown by position ──────────────────────────────")
    breakdown = (cluster_results
                 .groupby(['position', 'coverage'])
                 .size()
                 .unstack(fill_value=0)
                 .assign(pct_man=lambda x: x.get('man', 0) /
                                           (x.get('man', 0) + x.get('zone', 0)))
                 .sort_values('pct_man', ascending=False))
    print(breakdown.to_string())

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


# ── Usage ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import pandas as pd

    feature_df = pd.read_csv('data/features_all.csv')

    # ── K-means (default) ────────────────────────────────────────────────────
    results = run_pipeline(feature_df, method='kmeans', n_clusters=2)

    cluster_results = results['cluster_results']
    print(cluster_results.head(10))
    cluster_results.to_csv('data/coverage_labels.csv', index=False)

    # ── GMM instead (uncomment to use) ───────────────────────────────────────
    # results_gmm = run_pipeline(feature_df, method='gmm', n_clusters=2)
    # cluster_results_gmm = results_gmm['cluster_results']

    # ── Search for optimal G (slow — needs 'week' column) ────────────────────
    # results = run_pipeline(feature_df, method='kmeans', find_best_g=True)
