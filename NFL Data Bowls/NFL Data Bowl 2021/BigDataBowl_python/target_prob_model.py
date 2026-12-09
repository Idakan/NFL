"""
target_prob_model.py
--------------------
Converts Target_Prob_Model.R

Predicts which of up to 5 receivers (sorted by distance from QB) will be
targeted on each pass play at each frame. Multi-class XGBoost.

Outputs
-------
target_probs.csv : gameId, playId, frameId, nflId, target_prob
"""

import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ── Features ───────────────────────────────────────────────────────────────────
# Per-receiver features (replicated across 5 receiver slots)
REC_FEATURES = [
    'x', 'y', 'dir', 'o', 's',
    'dist_def1', 'x_def1', 'y_def1', 'o_def1', 'dir_def1', 's_def1',
    'dist_def2', 'x_def2', 'y_def2', 'o_def2', 'dir_def2', 's_def2',
    'dist_def3', 'x_def3', 'y_def3', 'o_def3', 'dir_def3', 's_def3',
    'pass_dist', 'pass_x', 'pass_y',
]
# QB features shared across receivers (kept once, from rec_1 slot)
QB_FEATURES = ['pass_x', 'pass_y']

TARGET_PARAMS = dict(
    objective='multi:softprob',
    eval_metric='mlogloss',
    num_class=5,
    max_depth=7,
    learning_rate=0.225,
    gamma=0.142,
    subsample=0.624,
    colsample_bytree=0.563,
    min_child_weight=23,
    max_delta_step=7,
    n_estimators=1000,
    random_state=42,
    n_jobs=-1,
    use_label_encoder=False,
)


def _build_wide(frame_df: pd.DataFrame,
                targeted_df: pd.DataFrame,
                for_training: bool) -> tuple:
    """
    Pivot from long (one row per receiver) to wide (one row per play-frame,
    up to 5 receiver slots sorted by pass_dist ascending).
    Mirrors the pivot_wider logic in Target_Prob_Model.R.
    """
    if for_training:
        # Training: only pass_event frames
        df = frame_df[frame_df['is_pass_frame'] == 1].copy()
        tgt = targeted_df.rename(columns={'targetNflId': 'nflId'}).assign(targeted=1)
        df = df.merge(tgt, on=['gameId', 'playId', 'nflId'], how='left')
        df['targeted'] = df['targeted'].fillna(0).astype(int)
    else:
        df = frame_df.copy()
        df['targeted'] = 0

    # Sort by pass_dist, take top 5 receivers per frame
    df = (df.sort_values(['gameId', 'playId', 'frameId', 'pass_dist'])
            .groupby(['gameId', 'playId', 'frameId'])
            .head(5)
            .copy())
    df['rec_slot'] = (df.groupby(['gameId', 'playId', 'frameId'])
                        .cumcount() + 1)

    # Who is targeted? → which slot number
    if for_training:
        targeted_slot = (
            df[df['targeted'] == 1]
            .groupby(['gameId', 'playId', 'frameId'])['rec_slot']
            .first()
            .reset_index()
            .rename(columns={'rec_slot': 'target_slot'})
        )

    # Pivot wide
    feature_cols = [c for c in REC_FEATURES if c in df.columns]
    wide = df.pivot_table(
        index=['gameId', 'playId', 'frameId'],
        columns='rec_slot',
        values=feature_cols + ['nflId'],
        aggfunc='first'
    )
    wide.columns = [f'{col}_rec{slot}' for col, slot in wide.columns]
    wide = wide.reset_index()

    # Drop duplicated QB features (keep only from rec_1)
    for feat in QB_FEATURES:
        for slot in range(2, 6):
            col = f'{feat}_rec{slot}'
            if col in wide.columns:
                wide = wide.drop(columns=[col])

    if for_training:
        wide = wide.merge(targeted_slot, on=['gameId', 'playId', 'frameId'], how='inner')
        # Only keep rows where a target slot exists and it's 1-5
        wide = wide[wide['target_slot'].between(1, 5)].copy()
        wide['target_slot'] = wide['target_slot'] - 1   # 0-indexed for XGBoost

    return wide, df[['gameId', 'playId', 'frameId', 'nflId', 'pass_dist']].copy()


def train_target_model(frame_df: pd.DataFrame,
                       targeted_df: pd.DataFrame) -> tuple:
    """
    Train target probability model.

    Returns
    -------
    model   : fitted XGBClassifier
    scaler  : fitted StandardScaler
    """
    print("Building wide training matrix...")
    wide, _ = _build_wide(frame_df, targeted_df, for_training=True)

    id_cols = ['gameId', 'playId', 'frameId', 'target_slot']
    nfl_cols = [c for c in wide.columns if 'nflId' in c]
    feat_cols = [c for c in wide.columns
                 if c not in id_cols + nfl_cols and not c.startswith('Unnamed')]

    train = wide.dropna(subset=feat_cols + ['target_slot'])
    X = train[feat_cols].values
    y = train['target_slot'].astype(int).values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"  Training rows: {len(train)}")
    print(f"  Target distribution: {pd.Series(y).value_counts().sort_index().to_dict()}")

    model = XGBClassifier(**TARGET_PARAMS)
    model.fit(X_scaled, y)

    train_acc = (model.predict(X_scaled) == y).mean()
    print(f"  Training accuracy: {train_acc:.3f}")

    return model, scaler, feat_cols


def score_target_probs(frame_df: pd.DataFrame,
                       targeted_df: pd.DataFrame,
                       model: XGBClassifier,
                       scaler: StandardScaler,
                       feat_cols: list) -> pd.DataFrame:
    """
    Score target probability for every receiver at every frame.
    Returns long-format DataFrame with 'target_prob' column.
    """
    print("Building wide scoring matrix...")
    wide, long_ref = _build_wide(frame_df, targeted_df, for_training=False)

    nfl_cols = [c for c in wide.columns if 'nflId' in c]
    id_cols  = ['gameId', 'playId', 'frameId']

    score_df = wide.dropna(subset=[c for c in feat_cols if c in wide.columns])
    X = scaler.transform(score_df[[c for c in feat_cols if c in score_df.columns]].values)
    probs = model.predict_proba(X)    # shape (n_rows, 5)

    # Map probabilities back to individual receivers
    # Each row has 5 receiver slots; match each nflId to its slot probability
    results = []
    for row_idx, (_, row) in enumerate(score_df.iterrows()):
        for slot in range(1, 6):
            nfl_col = f'nflId_rec{slot}'
            if nfl_col in row and not pd.isna(row[nfl_col]):
                results.append({
                    'gameId':      row['gameId'],
                    'playId':      row['playId'],
                    'frameId':     row['frameId'],
                    'nflId':       row[nfl_col],
                    'target_prob': probs[row_idx, slot - 1],
                })

    out = pd.DataFrame(results)
    print(f"  Scored {len(out):,} receiver-frame rows.")
    return out


def run_target_model(frame_df: pd.DataFrame,
                     targeted_df: pd.DataFrame) -> tuple:
    """Full pipeline: train → score → save."""
    model, scaler, feat_cols = train_target_model(frame_df, targeted_df)
    target_probs = score_target_probs(frame_df, targeted_df, model, scaler, feat_cols)
    target_probs.to_csv('data/target_probs.csv', index=False)
    print("Saved: target_probs.csv")
    return target_probs, model, scaler


if __name__ == '__main__':
    frame_df     = pd.read_csv('data/frame_features.csv')
    targeted_df  = targeted_receiver_df   # targetedReceiver.csv
    target_probs, model, scaler = run_target_model(frame_df, targeted_df)
