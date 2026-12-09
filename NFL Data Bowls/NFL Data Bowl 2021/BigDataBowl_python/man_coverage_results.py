"""
man_coverage_results.py
-----------------------
Converts Man_Coverage_Results.R

Aggregates play-level man coverage data to player-level metrics.
Produces both all-man and press-only (dist_snap <= 4) breakdowns.

Inputs
------
man_all.csv              : from man_defensive_assignment.py
completion_probs.csv     : from completion_yards_models.py
completion_probs_atpass.csv
exp_yards_gained.csv
pred_epa.csv
players.csv

Outputs
-------
man_all_agg.csv          : all man coverage
man_all_press_agg.csv    : press coverage only (dist_snap <= 4)
"""

import pandas as pd
import numpy as np

MIN_PLAYS    = 100
MIN_TARGETED = 15
CB_POSITIONS = {'CB'}


def _load_and_join(man_all: pd.DataFrame,
                   completion_probs: pd.DataFrame,
                   completion_probs_atpass: pd.DataFrame,
                   exp_yards_gained: pd.DataFrame,
                   pred_epa: pd.DataFrame) -> pd.DataFrame:
    """
    Join all model outputs onto man_all via the *covering* receiver nflId.
    Mirrors the left_join(..., by = c("gameId","playId","covering"="nflId"))
    pattern from the R script — metrics are for the receiver, not the defender.
    """
    # Aggregate completion probs per (game, play, receiver)
    comp_agg = (
        completion_probs
        .groupby(['gameId', 'playId', 'nflId'])
        .agg(avg_comp_prob=('completion_probs', 'mean'),
             max_comp_prob=('completion_probs', 'max'))
        .reset_index()
    )
    yards_agg = (
        exp_yards_gained
        .groupby(['gameId', 'playId', 'nflId'])
        .agg(avg_exp_yards_gained=('exp_yards_gained', 'mean'),
             max_exp_yards_gained=('exp_yards_gained', 'max'))
        .reset_index()
    )
    epa_agg = (
        pred_epa
        .groupby(['gameId', 'playId', 'nflId'])
        .agg(avg_pred_epa=('pred_epa', 'mean'),
             max_pred_epa=('pred_epa', 'max'))
        .reset_index()
    )

    df = man_all.copy()
    df['completed'] = df['completed'].map({'C': 1, 'I': 0, 'IN': 0})

    # Join all outputs by covering receiver nflId
    df = df.merge(
        completion_probs_atpass[['gameId', 'playId', 'nflId', 'exp_comp_prob']]
                               .rename(columns={'nflId': 'covering'}),
        on=['gameId', 'playId', 'covering'], how='left'
    )
    df = df.merge(comp_agg.rename(columns={'nflId': 'covering'}),
                  on=['gameId', 'playId', 'covering'], how='left')
    df = df.merge(yards_agg.rename(columns={'nflId': 'covering'}),
                  on=['gameId', 'playId', 'covering'], how='left')
    df = df.merge(epa_agg.rename(columns={'nflId': 'covering'}),
                  on=['gameId', 'playId', 'covering'], how='left')
    return df


def _aggregate(df: pd.DataFrame,
               players_df: pd.DataFrame,
               snap_filter: float = 12.0) -> pd.DataFrame:
    """
    Aggregate to player level after applying dist_snap filter.
    Returns a combined before-pass / after-pass DataFrame.
    """
    filtered = df[df['dist_snap'] <= snap_filter].copy()

    # ── Before pass ──────────────────────────────────────────────────────────
    before = (
        filtered.groupby('nflId')
                .agg(
                    avg_dist=('avg_dist', 'mean'),
                    avg_max_dist=('max_dist', 'mean'),
                    avg_exp_comp_prob=('avg_comp_prob', 'mean'),
                    avg_max_exp_comp_prob=('max_comp_prob', 'mean'),
                    avg_exp_yards=('avg_exp_yards_gained', 'mean'),
                    avg_max_exp_yards=('max_exp_yards_gained', 'mean'),
                    avg_pred_epa=('avg_pred_epa', 'mean'),
                    avg_max_pred_epa=('max_pred_epa', 'mean'),
                    times_targeted=('targeted', 'sum'),
                    plays=('playId', 'count'),
                )
                .reset_index()
    )
    before['perc_targeted'] = before['times_targeted'] / before['plays']

    # ── After pass (exclude DPI, mirrors R script) ────────────────────────────
    after_df = filtered[
        (filtered['isDefensivePI'] == False) | filtered['isDefensivePI'].isna()
    ]
    after = (
        after_df.groupby('nflId')
                .apply(lambda g: pd.Series({
                    'dpoe':     (g['exp_comp_prob'] - g['completed']).sum(skipna=True),
                    'comp_perc': (g['completed'].sum(skipna=True) /
                                  g['targeted'].sum()
                                  if g['targeted'].sum() > 0 else np.nan),
                    'avg_epa':  g['epa'].mean(skipna=True),
                }))
                .reset_index()
    )

    result = before.merge(after, on='nflId', how='left')
    result = result.merge(
        players_df[['nflId', 'displayName', 'position']], on='nflId', how='left'
    )

    result = result[
        (result['position'].isin({'CB'})) &
        (result['plays'] >= MIN_PLAYS) &
        (result['times_targeted'] >= MIN_TARGETED)
    ]

    cols = ['nflId', 'displayName', 'position',
            'avg_dist', 'avg_max_dist',
            'avg_exp_comp_prob', 'avg_max_exp_comp_prob',
            'avg_max_exp_yards', 'avg_max_pred_epa',
            'times_targeted', 'plays', 'perc_targeted',
            'dpoe', 'comp_perc', 'avg_epa']
    return result[[c for c in cols if c in result.columns]].sort_values('dpoe', ascending=False)


def compute_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Correlation matrix among key metrics (mirrors cor() calls in R)."""
    metric_cols = [
        'avg_dist', 'max_dist',
        'exp_comp_prob', 'avg_comp_prob', 'max_comp_prob',
        'avg_exp_yards_gained', 'max_exp_yards_gained',
        'avg_pred_epa', 'max_pred_epa',
        'completed', 'epa',
    ]
    cols = [c for c in metric_cols if c in df.columns]
    return df[cols].corr()


def run_man_results(man_all_df: pd.DataFrame,
                    completion_probs: pd.DataFrame,
                    completion_probs_atpass: pd.DataFrame,
                    exp_yards_gained: pd.DataFrame,
                    pred_epa: pd.DataFrame,
                    players_df: pd.DataFrame) -> dict:
    """
    Full pipeline.

    Returns dict with keys: 'all', 'press', 'man_all_joined', 'correlations'
    """
    print("── Joining model outputs to man assignments ────────────────────")
    man_joined = _load_and_join(
        man_all_df, completion_probs, completion_probs_atpass,
        exp_yards_gained, pred_epa
    )

    print("── All man coverage (dist_snap ≤ 12) ──────────────────────────")
    all_agg = _aggregate(man_joined, players_df, snap_filter=12.0)
    print(all_agg[['displayName', 'plays', 'times_targeted',
                    'dpoe', 'comp_perc', 'avg_epa']].head(10).to_string(index=False))

    print("\n── Press coverage (dist_snap ≤ 4) ──────────────────────────────")
    press_agg = _aggregate(man_joined, players_df, snap_filter=4.0)
    print(press_agg[['displayName', 'plays', 'times_targeted',
                      'dpoe', 'comp_perc', 'avg_epa']].head(10).to_string(index=False))

    all_agg.to_csv('data/man_all_agg.csv', index=False)
    press_agg.to_csv('data/man_all_press_agg.csv', index=False)
    print("\nSaved: man_all_agg.csv, man_all_press_agg.csv")

    corr = compute_correlations(man_joined)

    return {
        'all': all_agg,
        'press': press_agg,
        'man_all_joined': man_joined,
        'correlations': corr,
    }


if __name__ == '__main__':
    man_all             = pd.read_csv('data/man_all.csv')
    completion_probs    = pd.read_csv('data/completion_probs.csv')
    completion_probs_atpass = pd.read_csv('data/completion_probs_atpass.csv')
    exp_yards_gained    = pd.read_csv('data/exp_yards_gained.csv')
    pred_epa            = pd.read_csv('data/pred_epa.csv')

    results = run_man_results(
        man_all_df=man_all,
        completion_probs=completion_probs,
        completion_probs_atpass=completion_probs_atpass,
        exp_yards_gained=exp_yards_gained,
        pred_epa=pred_epa,
        players_df=players_df,
    )
