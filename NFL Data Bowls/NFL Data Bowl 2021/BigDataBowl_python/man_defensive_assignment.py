"""
man_defensive_assignment.py
---------------------------
Converts Man_Defensive_Assignment.R

For each man-coverage defender, identifies:
  covering       : nflId of the offensive player they were assigned to
  avg_dist       : mean distance to assigned receiver (snap → pass)
  max_dist       : max distance to assigned receiver
  dist_snap      : distance to assigned receiver at snap
  dist_pass      : distance to assigned receiver at pass_event
  dist_arrival   : distance to assigned receiver when ball arrived
  break_diff     : dist_arrival - dist_pass (did defender close at ball arrival?)
  route          : receiver route
  targeted       : was their receiver targeted?
  completed      : pass result (on targeted plays)
  epa            : EPA (on targeted plays)
  isDefensivePI  : defensive PI flag

Output
------
man_all.csv : one row per (gameId, playId, defender nflId)
"""

import pandas as pd
import numpy as np

OFFENSIVE_SKILL = {'QB', 'WR', 'TE', 'RB', 'HB', 'FB'}


def find_man_assignment(tracking_df: pd.DataFrame,
                        man_cluster_df: pd.DataFrame,
                        targeted_df: pd.DataFrame,
                        plays_df: pd.DataFrame,
                        verbose: bool = True) -> pd.DataFrame:
    """
    For each man-coverage defender, find their assigned receiver and
    compute coverage metrics.

    Parameters
    ----------
    tracking_df    : tracking_info_df
    man_cluster_df : rows from cluster_results where coverage == 'man'
                     (or cluster == man_cluster). Columns: gameId, playId, nflId
    targeted_df    : targetedReceiver.csv (gameId, playId, targetNflId)
    plays_df       : plays.csv

    Returns
    -------
    DataFrame with one row per (gameId, playId, defender nflId)
    """
    tgt_lookup = (
        targeted_df.rename(columns={'targetNflId': 'rec_nflId'})
                   .assign(targeted=1)
                   .set_index(['gameId', 'playId', 'rec_nflId'])['targeted']
                   .to_dict()
    )
    play_info = (
        plays_df[['gameId', 'playId', 'passResult', 'offensePlayResult',
                  'epa', 'isDefensivePI']]
        .drop_duplicates()
        .set_index(['gameId', 'playId'])
    )

    records = []
    man_plays = list(man_cluster_df.groupby(['gameId', 'playId']))

    for i, ((game_id, play_id), def_rows) in enumerate(man_plays):
        if verbose and i % 100 == 0:
            print(f"  {i}/{len(man_plays)} plays...")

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

        try:
            pi = play_info.loc[(game_id, play_id)]
        except KeyError:
            continue

        window = play_df[
            (play_df['frameId'] >= snap_frame) &
            (play_df['frameId'] <= pass_frame)
        ]
        offense = window[window['position'].isin(OFFENSIVE_SKILL)]

        for _, def_row in def_rows.iterrows():
            def_id = def_row['nflId']

            def_frames = window[window['nflId'] == def_id][
                ['frameId', 'x', 'y']
            ].rename(columns={'x': 'x_d', 'y': 'y_d'})

            if def_frames.empty:
                continue

            # ── Step 1: Find assigned receiver (modal nearest) ────────────────
            merged = def_frames.merge(
                offense[['frameId', 'nflId', 'x', 'y']],
                on='frameId', how='inner'
            )
            merged['dist'] = np.sqrt(
                (merged['x_d'] - merged['x'])**2 +
                (merged['y_d'] - merged['y'])**2
            )

            avg_by_receiver = (
                merged.groupby('nflId')['dist'].mean()
                      .reset_index()
            )
            if avg_by_receiver.empty:
                continue

            covering_id = int(avg_by_receiver.loc[
                avg_by_receiver['dist'].idxmin(), 'nflId'
            ])

            # ── Step 2: Compute metrics vs assigned receiver ──────────────────
            rec_frames = window[window['nflId'] == covering_id][
                ['frameId', 'x', 'y', 'route']
            ].rename(columns={'x': 'x_r', 'y': 'y_r'})

            both = def_frames.merge(rec_frames, on='frameId', how='inner')
            both['dist'] = np.sqrt(
                (both['x_d'] - both['x_r'])**2 +
                (both['y_d'] - both['y_r'])**2
            )

            if both.empty:
                continue

            avg_dist  = both['dist'].mean()
            max_dist  = both['dist'].max()
            dist_snap = both.loc[both['frameId'].idxmin(), 'dist']
            dist_pass = both.loc[both['frameId'].idxmax(), 'dist']
            route     = both['route'].iloc[0] if 'route' in both.columns else np.nan

            # Distance at ball arrival (pass_arrived event)
            arrival_rows = play_df[
                (play_df['event'] == 'pass_arrived') &
                (play_df['nflId'] == def_id)
            ]
            rec_arrival_rows = play_df[
                (play_df['event'] == 'pass_arrived') &
                (play_df['nflId'] == covering_id)
            ]

            dist_arrival = np.nan
            break_diff   = np.nan
            if not arrival_rows.empty and not rec_arrival_rows.empty:
                d = arrival_rows.iloc[0]
                r = rec_arrival_rows.iloc[0]
                dist_arrival = np.sqrt((d['x']-r['x'])**2 + (d['y']-r['y'])**2)
                break_diff   = dist_arrival - dist_pass

            # ── Step 3: Outcome ───────────────────────────────────────────────
            targeted   = int(tgt_lookup.get((game_id, play_id, covering_id), 0))
            completed  = pi['passResult'] if targeted else np.nan
            epa        = pi['epa']        if targeted else np.nan
            is_dpi     = pi['isDefensivePI'] if targeted else np.nan

            records.append({
                'gameId':        game_id,
                'playId':        play_id,
                'nflId':         def_id,
                'covering':      covering_id,
                'avg_dist':      avg_dist,
                'max_dist':      max_dist,
                'dist_snap':     dist_snap,
                'dist_pass':     dist_pass,
                'dist_arrival':  dist_arrival,
                'break_diff':    break_diff,
                'route':         route,
                'targeted':      targeted,
                'completed':     completed,
                'epa':           epa,
                'isDefensivePI': is_dpi,
            })

    df = pd.DataFrame(records)
    print(f"\nDone. {len(df):,} defender-play rows.")
    return df


def run_man_assignment(tracking_df, man_cluster_df, targeted_df, plays_df):
    man_all = find_man_assignment(
        tracking_df, man_cluster_df, targeted_df, plays_df
    )
    man_all = man_all[man_all['covering'].notna()].copy()
    man_all.to_csv('data/man_all.csv', index=False)
    print("Saved: man_all.csv")
    return man_all


if __name__ == '__main__':
    # man_cluster_df = cluster_results[cluster_results['cluster'] == MAN_CLUSTER]
    man_all = run_man_assignment(
        tracking_df=tracking_info_df,
        man_cluster_df=man_cluster_df,
        targeted_df=targeted_receiver_df,
        plays_df=plays_df,
    )
