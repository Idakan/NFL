"""
build_frame_features.py
-----------------------
Builds the per-frame, per-receiver feature database used by all three
models (target prob, completion prob, yards gained).

Equivalent to the pre-built *exp_comp_vars_db CSV files in the R repo.

Output columns (one row per gameId / playId / frameId / nflId receiver):
  x, y, s, dir, o                         receiver position/motion
  dist_def1/2/3                            distance to 3 nearest defenders
  x_def1/2/3, y_def1/2/3                  defender positions
  o_def1/2/3, dir_def1/2/3, s_def1/2/3   defender orientation/motion
  pass_dist                                distance from QB to receiver
  pass_x, pass_y                           QB position
  t                                        seconds since snap (frameId based)
"""

import pandas as pd
import numpy as np

OFFENSIVE_SKILL  = {'WR', 'TE', 'RB', 'HB', 'FB'}
DEFENSIVE_POS    = {'CB', 'DB', 'S', 'SS', 'FS', 'LB', 'ILB', 'OLB', 'MLB',
                    'DE', 'DT', 'NT'}


def _adjust_x(x, play_direction):
    return 120 - x if play_direction == 'left' else x


def build_frame_features(tracking_df: pd.DataFrame,
                         verbose: bool = True) -> pd.DataFrame:
    """
    For every pass play, for every frame between snap and pass_event,
    for every offensive skill player, compute receiver + defender features.

    Parameters
    ----------
    tracking_df : tracking_info_df — must include event, position, team columns

    Returns
    -------
    Long DataFrame, one row per (gameId, playId, frameId, nflId [receiver])
    """
    records = []
    grouped = list(tracking_df.groupby(['gameId', 'playId']))

    for i, ((game_id, play_id), play_df) in enumerate(grouped):
        if verbose and i % 50 == 0:
            print(f"  {i}/{len(grouped)} plays...")

        snap_rows = play_df[play_df['event'] == 'ball_snap']['frameId']
        pass_rows = play_df[play_df['event'] == 'pass_event']['frameId']
        if snap_rows.empty or pass_rows.empty:
            continue

        snap_frame = int(snap_rows.min())
        pass_frame = int(pass_rows.min())
        play_dir   = str(play_df['playDirection'].iloc[0])

        window = play_df[
            (play_df['frameId'] >= snap_frame) &
            (play_df['frameId'] <= pass_frame) &
            (play_df['team'] != 'football')
        ]

        for frame_id, frame in window.groupby('frameId'):
            receivers = frame[frame['position'].isin(OFFENSIVE_SKILL)]
            defenders = frame[frame['position'].isin(DEFENSIVE_POS)].copy()
            qbs       = frame[frame['position'] == 'QB']

            if receivers.empty or defenders.empty or qbs.empty:
                continue

            qb = qbs.iloc[0]
            qb_x = _adjust_x(qb['x'], play_dir)
            qb_y = qb['y']
            t    = (frame_id - snap_frame) / 10.0   # seconds at 10 Hz

            for _, rec in receivers.iterrows():
                rec_x = _adjust_x(rec['x'], play_dir)
                rec_y = rec['y']

                defenders['dist'] = np.sqrt(
                    (defenders['x'] - rec['x'])**2 +
                    (defenders['y'] - rec['y'])**2
                )
                top3 = defenders.nsmallest(3, 'dist').reset_index(drop=True)

                def _get(idx, col):
                    if idx >= len(top3):
                        return np.nan
                    val = top3.iloc[idx][col]
                    return _adjust_x(val, play_dir) if col == 'x' else val

                records.append({
                    'gameId':  game_id,
                    'playId':  play_id,
                    'frameId': frame_id,
                    'nflId':   rec['nflId'],
                    't':       t,
                    # Receiver
                    'x':   rec_x,  'y':   rec_y,
                    's':   rec['s'], 'dir': rec['dir'], 'o': rec['o'],
                    # 3 nearest defenders
                    'dist_def1': _get(0,'dist'), 'x_def1': _get(0,'x'),
                    'y_def1': _get(0,'y'), 'o_def1': _get(0,'o'),
                    'dir_def1': _get(0,'dir'), 's_def1': _get(0,'s'),
                    'dist_def2': _get(1,'dist'), 'x_def2': _get(1,'x'),
                    'y_def2': _get(1,'y'), 'o_def2': _get(1,'o'),
                    'dir_def2': _get(1,'dir'), 's_def2': _get(1,'s'),
                    'dist_def3': _get(2,'dist'), 'x_def3': _get(2,'x'),
                    'y_def3': _get(2,'y'), 'o_def3': _get(2,'o'),
                    'dir_def3': _get(2,'dir'), 's_def3': _get(2,'s'),
                    # QB / pass
                    'pass_x': qb_x, 'pass_y': qb_y,
                    'pass_dist': np.sqrt((rec_x - qb_x)**2 + (rec_y - qb_y)**2),
                    'is_pass_frame': int(frame_id == pass_frame),
                })

    df = pd.DataFrame(records)
    print(f"\nDone. {len(df):,} frame-receiver rows.")
    return df


if __name__ == '__main__':
    frame_df = build_frame_features(tracking_info_df)
    frame_df.to_csv('Datasets/frame_features.csv', index=False)
