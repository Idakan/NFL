"""
completion_yards_models.py
--------------------------
Converts Completed_Pass_Model.R and Yards_Gained_Model.R

Model 1 — Completion probability (binary:logistic)
  Trained on: targeted receivers at pass_event frame
  Scored on:  all receivers at all frames

Model 2 — Expected yards gained (reg:squarederror)
  Trained on: targeted, completed passes at pass_event frame
  Scored on:  all receivers at all frames

Both models require target_probs.csv from target_prob_model.py.

Outputs
-------
completion_probs_atpass.csv  : exp_comp_prob for each targeted receiver at pass_event
completion_probs.csv         : completion_prob for every receiver at every frame
exp_yards_gained.csv         : expected yards for every receiver at every frame
pred_epa.csv                 : predicted EPA for every receiver at every frame
"""

import pandas as pd
import numpy as np
from xgboost import XGBClassifier, XGBRegressor
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ── Feature sets ───────────────────────────────────────────────────────────────
COMP_FEATURES = [
    'x', 'y', 's', 'dir',
    'dist_def1', 'x_def1', 'dist_def2', 'x_def2', 'dist_def3', 'x_def3',
    'pass_x', 'pass_y',
    'target_prob',
]

YARDS_FEATURES = COMP_FEATURES + [
    'receiver_dist_los',
    'yardsToGo',
    'first_down', 'second_down', 'third_down', 'fourth_down',
    'first_quarter', 'second_quarter', 'third_quarter', 'fourth_quarter', 'ot',
    'completion_prob',
]

COMP_PARAMS = dict(
    objective='binary:logistic', eval_metric='logloss',
    max_depth=8, learning_rate=0.043, gamma=0.185,
    subsample=0.72, colsample_bytree=0.515,
    min_child_weight=19, max_delta_step=2,
    n_estimators=1000, random_state=42, n_jobs=-1,
)

YARDS_PARAMS = dict(
    objective='reg:squarederror', eval_metric='rmse',
    max_depth=9, learning_rate=0.137, gamma=0.162,
    subsample=0.649, colsample_bytree=0.526,
    min_child_weight=33, max_delta_step=6,
    n_estimators=1000, random_state=42, n_jobs=-1,
)


def _merge_inputs(frame_df, targeted_df, plays_df, target_probs_df):
    """Merge all inputs into a single enriched frame-level DataFrame."""
    df = frame_df.copy()

    # Merge target probs
    df = df.merge(
        target_probs_df[['gameId', 'playId', 'frameId', 'nflId', 'target_prob']],
        on=['gameId', 'playId', 'frameId', 'nflId'], how='left'
    )

    # Merge play-level info (situation + outcome)
    play_info = plays_df[[
        'gameId', 'playId', 'absoluteYardlineNumber', 'yardsToGo',
        'down', 'quarter', 'passResult', 'offensePlayResult', 'epa', 'isDefensivePI'
    ]].drop_duplicates()
    df = df.merge(play_info, on=['gameId', 'playId'], how='left')

    df['completed']    = (df['passResult'] == 'C').astype(int)
    df['yards_gained'] = df['offensePlayResult']

    # Receiver distance from line of scrimmage
    df['receiver_dist_los'] = np.where(
        df.get('playDirection', 'right') == 'left',
        df['x'] - (120 - df['absoluteYardlineNumber']),
        df['x'] - df['absoluteYardlineNumber']
    )

    # Down / quarter dummies
    for d in range(1, 5):
        df[f'{"first second third fourth".split()[d-1]}_down'] = (df['down'] == d).astype(int)
    for q in range(1, 5):
        df[f'{"first second third fourth".split()[q-1]}_quarter'] = (df['quarter'] == q).astype(int)
    df['ot'] = (df['quarter'] == 5).astype(int)

    # Mark targeted receivers
    tgt = targeted_df.rename(columns={'targetNflId': 'nflId'}).assign(is_targeted=1)
    df = df.merge(tgt, on=['gameId', 'playId', 'nflId'], how='left')
    df['is_targeted'] = df['is_targeted'].fillna(0).astype(int)

    return df


# ── Completion probability model ───────────────────────────────────────────────

def train_completion_model(df: pd.DataFrame) -> tuple:
    """Train on targeted receivers at pass_event frame."""
    train = df[
        (df['is_pass_frame'] == 1) &
        (df['is_targeted'] == 1)
    ].dropna(subset=COMP_FEATURES + ['completed'])

    print(f"  Completion model: {len(train)} training rows  "
          f"(completion rate {train['completed'].mean():.3f})")

    X = train[COMP_FEATURES].values
    y = train['completed'].values

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)

    model = XGBClassifier(**COMP_PARAMS)
    model.fit(X_sc, y)
    return model, scaler


def score_completion_probs(df: pd.DataFrame,
                            model: XGBClassifier,
                            scaler: StandardScaler) -> pd.DataFrame:
    valid = df.dropna(subset=COMP_FEATURES).copy()
    valid['completion_prob'] = model.predict_proba(
        scaler.transform(valid[COMP_FEATURES].values)
    )[:, 1]
    return df.merge(
        valid[['gameId', 'playId', 'frameId', 'nflId', 'completion_prob']],
        on=['gameId', 'playId', 'frameId', 'nflId'], how='left'
    )


# ── Yards gained model ─────────────────────────────────────────────────────────

def train_yards_model(df: pd.DataFrame) -> tuple:
    """Train on targeted, completed passes at pass_event frame."""
    train = df[
        (df['is_pass_frame'] == 1) &
        (df['is_targeted'] == 1) &
        (df['completed'] == 1)
    ].dropna(subset=YARDS_FEATURES + ['yards_gained'])

    print(f"  Yards model: {len(train)} training rows  "
          f"(mean yards {train['yards_gained'].mean():.1f})")

    X = train[YARDS_FEATURES].values
    y = train['yards_gained'].values

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)

    model = XGBRegressor(**YARDS_PARAMS)
    model.fit(X_sc, y)
    return model, scaler


def score_yards(df: pd.DataFrame,
                model: XGBRegressor,
                scaler: StandardScaler) -> pd.DataFrame:
    valid = df.dropna(subset=YARDS_FEATURES).copy()
    valid['exp_yards_gained'] = model.predict(
        scaler.transform(valid[YARDS_FEATURES].values)
    )
    return df.merge(
        valid[['gameId', 'playId', 'frameId', 'nflId', 'exp_yards_gained']],
        on=['gameId', 'playId', 'frameId', 'nflId'], how='left'
    )


# ── Full pipeline ──────────────────────────────────────────────────────────────

def run_models(frame_df: pd.DataFrame,
               targeted_df: pd.DataFrame,
               plays_df: pd.DataFrame,
               target_probs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Train completion + yards models and score all frames.

    Parameters
    ----------
    frame_df       : output of build_frame_features.py
    targeted_df    : targetedReceiver.csv
    plays_df       : plays.csv
    target_probs_df: output of target_prob_model.py

    Returns
    -------
    Scored DataFrame with completion_prob, exp_yards_gained, pred_epa columns
    """
    print("── Merging inputs ──────────────────────────────────────────────")
    df = _merge_inputs(frame_df, targeted_df, plays_df, target_probs_df)

    print("\n── Completion probability model ────────────────────────────────")
    comp_model, comp_scaler = train_completion_model(df)
    df = score_completion_probs(df, comp_model, comp_scaler)

    print("\n── Expected yards model ────────────────────────────────────────")
    yards_model, yards_scaler = train_yards_model(df)
    df = score_yards(df, yards_model, yards_scaler)

    # Predicted EPA ≈ completion_prob × exp_yards_gained × EPA-per-yard scalar
    df['pred_epa'] = df['completion_prob'] * df['exp_yards_gained'] * 0.065

    # ── Save outputs ─────────────────────────────────────────────────────────
    # exp_comp_prob at pass for targeted receivers (used in DPOE)
    at_pass = (
        df[(df['is_pass_frame'] == 1) & (df['is_targeted'] == 1)]
        [['gameId', 'playId', 'frameId', 'nflId',
          'completion_prob', 'completed', 'epa', 'isDefensivePI']]
        .rename(columns={'completion_prob': 'exp_comp_prob'})
    )
    at_pass.to_csv('data/completion_probs_atpass.csv', index=False)

    df[['gameId', 'playId', 'frameId', 'nflId', 'completion_prob']].rename(
        columns={'completion_prob': 'completion_probs'}
    ).to_csv('data/completion_probs.csv', index=False)

    df[['gameId', 'playId', 'frameId', 'nflId', 'exp_yards_gained']].to_csv(
        'data/exp_yards_gained.csv', index=False
    )

    df[['gameId', 'playId', 'frameId', 'nflId', 'pred_epa']].to_csv(
        'data/pred_epa.csv', index=False
    )

    print("\nSaved: completion_probs_atpass.csv, completion_probs.csv, "
          "exp_yards_gained.csv, pred_epa.csv")
    return df


if __name__ == '__main__':
    frame_df      = pd.read_csv('data/frame_features.csv')
    target_probs  = pd.read_csv('data/target_probs.csv')
    scored_df = run_models(
        frame_df=frame_df,
        targeted_df=targeted_receiver_df,
        plays_df=plays_df,
        target_probs_df=target_probs,
    )
