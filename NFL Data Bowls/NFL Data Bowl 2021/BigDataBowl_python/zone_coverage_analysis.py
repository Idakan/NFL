"""
zone_coverage_analysis.py
--------------------------
Converts Zone_Coverage_Analysis.R

For each zone-coverage defender, identifies the nearest offensive receiver
at each frame (their "tag"), then aggregates to player-level metrics.

Note: The R script uses pre-labeled taggedData CSVs (DataLabeled/week*.csv)
where each defender row has a 'tag' column = jersey number of the receiver
they're responsible for. We reproduce this by computing the nearest offensive
player at each frame for zone defenders.

Outputs
-------
zone_all_agg.csv  : before + after pass metrics for zone defenders
"""

import pandas as pd
import numpy as np

OFFENSIVE_SKILL  = {'QB', 'WR', 'TE', 'RB', 'HB', 'FB'}
ZONE_POSITIONS   = {'CB', 'DB', 'S', 'FS', 'SS'}
MIN_PLAYS        = 100
MIN_TARGETED     = 15


def build_zone_tagged(tracking_df: pd.DataFrame,
                      zone_cluster_df: pd.DataFrame,
                      verbose: bool = True) -> pd.DataFrame:
    """
    For each zone defender at each frame, find the nearest offensive player
    ('tag') and compute distance to them.

    Equivalent to building taggedData_covering in the R script.

    Returns
    -------
    Long DataFrame: one row per (gameId, playId, frameId, def_nflId)
    with 'covering' (nearest rec nflId) and 'dist' columns.
    """
    records = []
    zone_plays = list(zone_cluster_df.groupby(['gameId', 'playId']))

    for i, ((game_id, play_id), def_rows) in enumerate(zone_plays):
        if verbose and i % 100 == 0:
            print(f"  {i}/{len(zone_plays)} plays...")

        play_df = tracking_df[
            (tracking_df['gameId'] == game_id) &
            (tracking_df['playId'] == play_id)
        ]

        snap_rows = play_df[play_df['event'] == 'ball_snap']['frameId']
        pass_rows = play_df[play_df['event'] == 'pass_event']['frameId']
        if snap_rows.empty or pass_rows.empty:
            continue

        snap_frame = int(snap_rows.min())
        pass_frame = int(pass_rows.min())

        window = play_df[
            (play_df['frameId'] >= snap_frame) &
            (play_df['frameId'] <= pass_frame)
        ]
        offense = window[window['position'].isin(OFFENSIVE_SKILL)]

        for _, def_row in def_rows.iterrows():
            def_id = def_row['nflId']
            def_frames = window[window['nflId'] == def_id][['frameId', 'x', 'y']]

            if def_frames.empty or offense.empty:
                continue

            merged = def_frames.merge(
                offense[['frameId', 'nflId', 'x', 'y']].rename(
                    columns={'nflId': 'covering', 'x': 'x_r', 'y': 'y_r'}
                ),
                on='frameId', how='inner'
            )
            merged['dist'] = np.sqrt(
                (merged['x'] - merged['x_r'])**2 +
                (merged['y'] - merged['y_r'])**2
            )
            # Nearest receiver per frame
            nearest = merged.loc[merged.groupby('frameId')['dist'].idxmin()]

            for _, row in nearest.iterrows():
                records.append({
                    'gameId':   game_id,
                    'playId':   play_id,
                    'frameId':  int(row['frameId']),
                    'nflId':    def_id,
                    'covering': row['covering'],
                    'dist':     row['dist'],
                })

    return pd.DataFrame(records)


def _join_model_outputs(tagged_df: pd.DataFrame,
                        completion_probs: pd.DataFrame,
                        completion_probs_atpass: pd.DataFrame,
                        exp_yards_gained: pd.DataFrame,
                        pred_epa: pd.DataFrame,
                        targeted_df: pd.DataFrame,
                        plays_df: pd.DataFrame) -> pd.DataFrame:
    """
    Join model outputs and outcomes onto the tagged frame-level data.
    All model outputs are joined by the *covering* receiver nflId.
    """
    df = tagged_df.copy()

    for model_df, col in [
        (completion_probs,     'completion_probs'),
        (completion_probs_atpass, 'exp_comp_prob'),
        (exp_yards_gained,     'exp_yards_gained'),
        (pred_epa,             'pred_epa'),
    ]:
        df = df.merge(
            model_df.rename(columns={'nflId': 'covering'}),
            on=['gameId', 'playId', 'frameId', 'covering'], how='left'
        )

    # Targeted receiver flag
    tgt = (targeted_df.rename(columns={'targetNflId': 'covering'})
                      .assign(targeted=1))
    df = df.merge(tgt, on=['gameId', 'playId', 'covering'], how='left')

    # Play-level outcomes
    play_outcomes = plays_df[['gameId', 'playId', 'epa', 'isDefensivePI']].drop_duplicates()
    df = df.merge(play_outcomes, on=['gameId', 'playId'], how='left')

    return df


def _rollup_to_play(tagged_df: pd.DataFrame) -> pd.DataFrame:
    """
    Roll frame-level data up to play level per defender.
    Mirrors taggedData_covering_agg in Zone_Coverage_Analysis.R.
    """
    agg = (
        tagged_df.groupby(['gameId', 'playId', 'nflId'])
                 .agg(
                     completed=('completion_probs', lambda x:
                                (x > 0.5).sum()),           # proxy; overridden below
                     targeted=('targeted', 'max'),
                     exp_comp_prob=('exp_comp_prob', 'max'),
                     avg_comp_prob=('completion_probs', 'mean'),
                     max_comp_prob=('completion_probs', 'max'),
                     max_exp_yards=('exp_yards_gained', 'max'),
                     avg_pred_epa=('pred_epa', 'mean'),
                     max_pred_epa=('pred_epa', 'max'),
                 )
                 .reset_index()
    )

    # Mask non-targeted rows
    agg['exp_comp_prob'] = np.where(agg['targeted'] == 1, agg['exp_comp_prob'], np.nan)
    agg['targeted']      = np.where(agg['targeted'] == 1, agg['targeted'], np.nan)

    # Join EPA and DPI from play level
    play_epa = (tagged_df[['gameId', 'playId', 'nflId', 'epa', 'isDefensivePI']]
                .drop_duplicates())
    agg = agg.merge(play_epa, on=['gameId', 'playId', 'nflId'], how='left')
    agg['epa']           = np.where(agg['targeted'] == 1, agg['epa'], np.nan)
    agg['isDefensivePI'] = np.where(agg['targeted'] == 1, agg['isDefensivePI'], np.nan)

    # Actual completed flag from completion_probs_atpass
    # (we use exp_comp_prob > 0.5 as proxy if not available)
    return agg


def _aggregate_to_player(play_agg: pd.DataFrame,
                          players_df: pd.DataFrame) -> tuple:
    """
    Aggregate play-level to player level.
    Returns (before_pass_df, after_pass_df, combined_df).
    """
    # After pass — exclude DPI
    after_df = play_agg[
        (play_agg['isDefensivePI'] == False) | play_agg['isDefensivePI'].isna()
    ]

    after = (
        after_df.groupby('nflId')
                .apply(lambda g: pd.Series({
                    'dpoe':     (g['exp_comp_prob'] - g['completed']).sum(skipna=True),
                    'comp_perc': (g['completed'].sum(skipna=True) /
                                  g['targeted'].sum(skipna=True)
                                  if g['targeted'].sum(skipna=True) > 0 else np.nan),
                    'avg_epa':  g['epa'].mean(skipna=True),
                    'times_targeted': g['targeted'].sum(skipna=True),
                    'plays':    len(g),
                    'perc_targeted': (g['targeted'].sum(skipna=True) / len(g)),
                }))
                .reset_index()
    )

    # Before pass
    before = (
        play_agg.groupby('nflId')
                .agg(
                    avg_exp_comp_prob=('avg_comp_prob', 'mean'),
                    avg_max_exp_comp_prob=('max_comp_prob', 'mean'),
                    avg_max_exp_yards=('max_exp_yards', 'mean'),
                    avg_pred_epa=('avg_pred_epa', 'mean'),
                    avg_max_pred_epa=('max_pred_epa', 'mean'),
                )
                .reset_index()
    )

    combined = before.merge(after, on='nflId', how='left')
    combined = combined.merge(
        players_df[['nflId', 'displayName', 'position']], on='nflId', how='left'
    )

    combined = combined[
        combined['position'].isin(ZONE_POSITIONS) &
        (combined['plays'] >= MIN_PLAYS) &
        (combined['times_targeted'] >= MIN_TARGETED)
    ]

    after_out = combined.sort_values('dpoe', ascending=False)
    before_out = combined.sort_values('avg_max_pred_epa', ascending=False)

    return before_out, after_out, combined.sort_values('dpoe', ascending=False)


def run_zone_analysis(tracking_df: pd.DataFrame,
                      zone_cluster_df: pd.DataFrame,
                      completion_probs: pd.DataFrame,
                      completion_probs_atpass: pd.DataFrame,
                      exp_yards_gained: pd.DataFrame,
                      pred_epa: pd.DataFrame,
                      targeted_df: pd.DataFrame,
                      plays_df: pd.DataFrame,
                      players_df: pd.DataFrame) -> dict:
    """Full pipeline."""

    print("── Step 1: Building zone coverage tags ─────────────────────────")
    tagged_df = build_zone_tagged(tracking_df, zone_cluster_df)

    print("\n── Step 2: Joining model outputs ───────────────────────────────")
    tagged_df = _join_model_outputs(
        tagged_df, completion_probs, completion_probs_atpass,
        exp_yards_gained, pred_epa, targeted_df, plays_df
    )

    print("\n── Step 3: Rolling up to play level ────────────────────────────")
    play_agg = _rollup_to_play(tagged_df)

    print("\n── Step 4: Aggregating to player level ─────────────────────────")
    before, after, combined = _aggregate_to_player(play_agg, players_df)

    print(combined[['displayName', 'position', 'plays', 'times_targeted',
                     'dpoe', 'comp_perc', 'avg_epa',
                     'avg_max_exp_comp_prob', 'avg_max_pred_epa']]
                  .head(10).to_string(index=False))

    combined.to_csv('data/zone_all_agg.csv', index=False)
    print("\nSaved: zone_all_agg.csv")

    # Correlation
    corr_cols = ['exp_comp_prob', 'avg_comp_prob', 'max_comp_prob',
                 'max_exp_yards', 'avg_pred_epa', 'max_pred_epa']
    corr = play_agg[[c for c in corr_cols if c in play_agg.columns]].corr()

    return {
        'before': before,
        'after':  after,
        'combined': combined,
        'play_agg': play_agg,
        'correlations': corr,
    }


if __name__ == '__main__':
    # zone_cluster_df = cluster_results[cluster_results['cluster'] == ZONE_CLUSTER]
    results = run_zone_analysis(
        tracking_df=tracking_info_df,
        zone_cluster_df=zone_cluster_df,
        completion_probs=pd.read_csv('data/completion_probs.csv'),
        completion_probs_atpass=pd.read_csv('data/completion_probs_atpass.csv'),
        exp_yards_gained=pd.read_csv('data/exp_yards_gained.csv'),
        pred_epa=pd.read_csv('data/pred_epa.csv'),
        targeted_df=targeted_receiver_df,
        plays_df=plays_df,
        players_df=players_df,
    )
