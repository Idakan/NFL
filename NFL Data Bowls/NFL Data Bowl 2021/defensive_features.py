"""Tracking-derived defensive rotation and deep-shell features."""

from functools import reduce

import numpy as np
import pandas as pd

from constants import FIELD_WIDTH


def combine_rotation_values(series):
    """
    Combine non-null rotation values from duplicate play rows into
    one tuple, preserving original row order and removing duplicates.
    """

    values = []

    for value in series:
        if isinstance(value, (list, tuple, set)):
            values.extend(value)
        elif pd.isna(value):
            continue
        else:
            values.append(value)

    # Preserve order while removing duplicates.
    return tuple(dict.fromkeys(values)) if values else pd.NA

def get_safety_rotation_up(tracking_info_df):
    """
    For each play, determine the rotation of the safeties post-snap.

    Parameters
    ----------
    tracking_info_df : DataFrame with columns:
        gameId, playId, position, x, playDirection, team
        (at the first pass_event_frame)

    Returns
    -------
    DataFrame with columns: gameId, playId, safety_rotation
    """
    SAFETY_POSITIONS  = ['FS', 'SS','DB','S']
    ALL_DEF_POSITIONS = ['FS','SS','CB','DB','LB','OLB','ILB','MLB','S']

    # Get the ball_snap frame for each play
    ball_snap_df = tracking_info_df[tracking_info_df['event']=='ball_snap']

    # Identify the defensive team per play via QB's team
    qb_teams = (ball_snap_df[ball_snap_df['position']=='QB']
                [['gameId','playId','team']]
                .drop_duplicates(['gameId','playId'])
                .rename(columns={'team':'offense_team'}))

    df = ball_snap_df.merge(qb_teams, on=['gameId','playId'], how='left')

    defense = df[
        (df['team'] != df['offense_team'])
    ].copy()

    defense['direction'] = np.where(defense['playDirection']=='right', 1, -1)

    def count_deep_rotation(group):
        football  = group[group['team'] == 'football']
        defenders = group[group['team'] != 'football']
        defenders = defenders[defenders['position'].isin(SAFETY_POSITIONS)]

        if football.empty or defenders.empty:
            return []

        line_of_scrimmage = football['x'].iloc[0]
        direction          = defenders['direction'].iloc[0]
        avg_x              = defenders['x'].mean()
        sd_x               = defenders['x'].std()

        between_hashes = (group['y'] >= FIELD_WIDTH * 0.25) & (group['y'] <= FIELD_WIDTH * 0.75)
        safeties = group[between_hashes]

        if direction == 1:
            mask = (
                ((safeties['a'] > 2) | (safeties['s'] > 2)) &
                (225 <= safeties['dir']) & (safeties['dir'] <= 315) &
                ((safeties['x'] >= avg_x) | ((safeties['x'] >= line_of_scrimmage + 10) & (avg_x <= line_of_scrimmage + 5)))
            )
        else:
            mask = (
                ((safeties['a'] > 2) | (safeties['s'] > 2)) &
                (45 <= safeties['dir']) & (safeties['dir'] <= 135) &
                ((safeties['x'] <= avg_x) | ((safeties['x'] <= line_of_scrimmage - 10) & (avg_x >= line_of_scrimmage - 5)))
            )

        return safeties.loc[mask, 'displayName'].tolist()


    result = (
        defense
        .groupby(['gameId', 'playId'])
        .apply(count_deep_rotation)
        .rename('deepPlayerRotateUp')
        .reset_index()
    )

    return result

def get_safety_rotation_down(tracking_info_df):
    """
    For each play, determine the rotation of the safeties post-snap.

    Parameters
    ----------
    tracking_info_df : DataFrame with columns:
        gameId, playId, position, x, playDirection, team
        (at the first pass_event_frame)

    Returns
    -------
    DataFrame with columns: gameId, playId, safety_rotation
    """
    SAFETY_POSITIONS  = ['FS', 'SS','DB','CB','S']
    ALL_DEF_POSITIONS = ['FS','SS','CB','DB','LB','OLB','ILB','MLB','S']

    # Get the ball_snap frame for each play
    ball_snap_df = tracking_info_df[tracking_info_df['event']=='ball_snap']

    # Identify the defensive team per play via QB's team
    qb_teams = (ball_snap_df[ball_snap_df['position']=='QB']
                [['gameId','playId','team']]
                .drop_duplicates(['gameId','playId'])
                .rename(columns={'team':'offense_team'}))

    df = ball_snap_df.merge(qb_teams, on=['gameId','playId'], how='left')

    defense = df[
        (df['team'] != df['offense_team'])
    ].copy()

    defense['direction'] = np.where(defense['playDirection']=='right', 1, -1)

    def count_deep_rotation(group):
        # Separate football from defenders
        football  = group[group['team'] == 'football']
        defenders = group[group['team'] != 'football']
        defenders = defenders[defenders['position'].isin(ALL_DEF_POSITIONS)]

        if football.empty or defenders.empty:
            return []

        line_of_scrimmage = football['x'].iloc[0]
        direction         = defenders['direction'].iloc[0]
        avg_x             = defenders['x'].mean()
        sd_x              = defenders['x'].std()

        safeties = defenders[defenders['position'].isin(SAFETY_POSITIONS)]
        between_hashes = (group['y'] >= FIELD_WIDTH * 0.25) & (group['y'] <= FIELD_WIDTH * 0.75)
        safeties = safeties[between_hashes]

        if direction == 1:
            mask = (
                ((safeties['a'] > 2) | (safeties['s'] > 2)) &
                (safeties['x'] >= line_of_scrimmage + 4) &
                (45  <= safeties['dir']) & (safeties['dir'] <= 135) &
                ~((safeties['x'] >= avg_x) | ((safeties['x'] >= line_of_scrimmage + 10) & (avg_x <= line_of_scrimmage + 5)))
            )
        else:
            mask = (
                ((safeties['a'] > 2) | (safeties['s'] > 2)) &
                (safeties['x'] <= line_of_scrimmage - 4) &
                (225 <= safeties['dir']) & (safeties['dir'] <= 315) &
                ~((safeties['x'] <= avg_x) | ((safeties['x'] <= line_of_scrimmage - 10) & (avg_x >= line_of_scrimmage - 5)))
            )

        return safeties.loc[mask, 'displayName'].tolist()

    result = (
            defense
            .groupby(['gameId', 'playId'])
            .apply(count_deep_rotation)
            .rename('deepPlayerRotateDown')
            .reset_index()
        )
    return result

def get_shallow_rotation_down(tracking_info_df):
    """
    For each play, determine the rotation of the safeties post-snap.

    Parameters
    ----------
    tracking_info_df : DataFrame with columns:
        gameId, playId, position, x, playDirection, team
        (at the first pass_event_frame)

    Returns
    -------
    DataFrame with columns: gameId, playId, safety_rotation
    """
    SAFETY_POSITIONS  = ['FS', 'SS','DB','S']
    ALL_DEF_POSITIONS = ['FS','SS','CB','DB','LB','OLB','ILB','MLB','S']

    # Get the ball_snap frame for each play
    ball_snap_df = tracking_info_df[tracking_info_df['event']=='ball_snap']

    # Identify the defensive team per play via QB's team
    qb_teams = (ball_snap_df[ball_snap_df['position']=='QB']
                [['gameId','playId','team']]
                .drop_duplicates(['gameId','playId'])
                .rename(columns={'team':'offense_team'}))

    df = ball_snap_df.merge(qb_teams, on=['gameId','playId'], how='left')

    defense = df[
        (df['team'] != df['offense_team'])
    ].copy()

    defense['direction'] = np.where(defense['playDirection']=='right', 1, -1)

    def count_deep_rotation(group):
        # Separate football from defenders
        football  = group[group['team'] == 'football']
        defenders = group[group['team'] != 'football']
        defenders = defenders[defenders['position'].isin(ALL_DEF_POSITIONS)]

        if football.empty or defenders.empty:
            return []

        line_of_scrimmage = football['x'].iloc[0]
        direction         = defenders['direction'].iloc[0]
        avg_x             = defenders['x'].mean()
        sd_x              = defenders['x'].std()

        safeties = defenders[defenders['position'].isin(SAFETY_POSITIONS)]
        between_hashes = (group['y'] >= FIELD_WIDTH * 0.25) & (group['y'] <= FIELD_WIDTH * 0.75)
        safeties = safeties[between_hashes]

        if direction == 1:
            mask = (
                ((safeties['a'] > 2) | (safeties['s'] > 2)) &
                (safeties['x'] >= line_of_scrimmage + 4) &
                (45  <= safeties['dir']) & (safeties['dir'] <= 135) &
                ~((safeties['x'] >= avg_x) | ((safeties['x'] >= line_of_scrimmage + 10) & (avg_x <= line_of_scrimmage + 5)))
            )
        else:
            mask = (
                ((safeties['a'] > 2) | (safeties['s'] > 2)) &
                (safeties['x'] <= line_of_scrimmage - 4) &
                (225 <= safeties['dir']) & (safeties['dir'] <= 315) &
                ~((safeties['x'] <= avg_x) | ((safeties['x'] <= line_of_scrimmage - 10) & (avg_x >= line_of_scrimmage - 5)))
            )

        return safeties.loc[mask, 'displayName'].tolist()

    result = (
            defense
            .groupby(['gameId', 'playId'])
            .apply(count_deep_rotation)
            .rename('shallowPlayerRotateDown')
            .reset_index()
        )
    return result

def get_deep_rotation_down(tracking_info_df):
    """
    For each play, determine the rotation of the deep players post-snap.

    Parameters
    ----------
    tracking_info_df : DataFrame with columns:
        gameId, playId, position, x, playDirection, team
        (at the first pass_event_frame)

    Returns
    -------
    DataFrame with columns: gameId, playId, safety_rotation
    """
    SAFETY_POSITIONS  = ['FS', 'SS','DB','S']
    ALL_DEF_POSITIONS = ['FS','SS','CB','DB','LB','OLB','ILB','MLB','S']

    # Get the ball_snap frame for each play
    ball_snap_df = tracking_info_df[tracking_info_df['event']=='ball_snap']

    # Identify the defensive team per play via QB's team
    qb_teams = (ball_snap_df[ball_snap_df['position']=='QB']
                [['gameId','playId','team']]
                .drop_duplicates(['gameId','playId'])
                .rename(columns={'team':'offense_team'}))

    df = ball_snap_df.merge(qb_teams, on=['gameId','playId'], how='left')

    defense = df[
        (df['team'] != df['offense_team'])
    ].copy()

    defense['direction'] = np.where(defense['playDirection']=='right', 1, -1)

    def count_deep_rotation(group):
        # Separate football from defenders
        football  = group[group['team'] == 'football']
        defenders = group[group['team'] != 'football']
        defenders = defenders[defenders['position'].isin(ALL_DEF_POSITIONS)]

        if football.empty or defenders.empty:
            return []

        line_of_scrimmage = football['x'].iloc[0]
        direction         = defenders['direction'].iloc[0]
        avg_x             = defenders['x'].mean()
        sd_x              = defenders['x'].std()

        safeties = defenders[defenders['position'].isin(SAFETY_POSITIONS)]
        between_hashes = (group['y'] >= FIELD_WIDTH * 0.25) & (group['y'] <= FIELD_WIDTH * 0.75)
        safeties = safeties[between_hashes]

        if direction == 1:
            mask = (
                ((safeties['a'] > 2) | (safeties['s'] > 2)) &
                (safeties['x'] >= line_of_scrimmage + 4) &
                (45  <= safeties['dir']) & (safeties['dir'] <= 135) &
                ((safeties['x'] >= avg_x) | ((safeties['x'] >= line_of_scrimmage + 10) & (avg_x <= line_of_scrimmage + 5)))
            )
        else:
            mask = (
                ((safeties['a'] > 2) | (safeties['s'] > 2)) &
                (safeties['x'] <= line_of_scrimmage - 4) &
                (225 <= safeties['dir']) & (safeties['dir'] <= 315) &
                ((safeties['x'] <= avg_x) | ((safeties['x'] <= line_of_scrimmage - 10) & (avg_x >= line_of_scrimmage - 5)))
            )

        return safeties.loc[mask, 'displayName'].tolist()

    result = (
            defense
            .groupby(['gameId', 'playId'])
            .apply(count_deep_rotation)
            .rename('deepPlayerRotateDown')
            .reset_index()
        )
    return result

def get_presnap_motion(tracking_info_df):
    """
    For each play, count the number of men in motion pre-snap.

    Parameters
    ----------
    tracking_info_df : DataFrame with columns:
        gameId, playId, position, x, playDirection, team, event
        (at the ball_snap frame — one row per player per play)

    Returns
    -------
    DataFrame with columns: gameId, playId, men_in_motion
    """
    ball_snap_df = tracking_info_df[tracking_info_df['event']=='ball_snap']
    ball_snap_frame = ball_snap_df.groupby(['gameId','playId'])['frameId'].min().reset_index()
    tmp = tracking_info_df.merge(ball_snap_frame, on=['gameId','playId'], how='left', suffixes=('','_ball_snap'))
    tmp = tmp[ tmp['frameId'] < tmp['frameId_ball_snap']]

    def count_men_in_motion(group):

        # Get team QB is on
        qb_team = group[group['position']=='QB']['team'].iloc[0]
        offensive_players = group[(group['team'] == qb_team)]
        defensive_players = group[(group['team'] != qb_team) & (group['team'] != 'football')]


        # Start with players in motion
        player_in_motion = False
        defender_follows = False
        accelerating_players_off = offensive_players[
            (offensive_players['a'] > 2) &
            (
                ((offensive_players['dir'] > 175) & (offensive_players['dir'] < 185)) |
                (offensive_players['dir'] < 5) |
                (offensive_players['dir'] > 355)
            )
        ]
        if not accelerating_players_off.empty:
            player_in_motion = True

            # See if defender follows
            accelerating_players_def = defensive_players[(defensive_players['a'] > 2) & (defensive_players['s'] > 2)]
            if not accelerating_players_def.empty:
                defender_follows = True

        return pd.Series({
        'men_in_motion': player_in_motion,
        'defender_follows': defender_follows
    })  # Example logic, adjust as needed

    return (tmp
            .groupby(['gameId','playId'])
            .apply(count_men_in_motion)
            .reset_index())

SAFETY_POSITIONS  = ['FS', 'SS', 'DB', 'S']

ALL_DEF_POSITIONS = ['FS','SS','CB','DB','LB','OLB','ILB','MLB','S']

FIELD_HASH_MIN = FIELD_WIDTH * 0.25

FIELD_HASH_MAX = FIELD_WIDTH * 0.75

def identify_deep_defenders(group, use_safety_filter=True, max_shell_size=4, is_presnap = True):
    """
    Identify deep defenders (shell players) for one (gameId, playId) at a single frame.

    group: DataFrame of defensive players for one play and one frame.
           Must include: x, y, team, position, playDirection, dir, a, s.
           Should include the 'football' row to get LOS.

    use_safety_filter: if True, restrict deep players to SAFETY_POSITIONS if > max_shell_size.
    max_shell_size: maximum number of deep shell players (1 or 2 typically).
    is_presnap: if True, this is a presnap frame.

    Returns a Series: deepPlayer, playerPositions, depthRank
    """
    # Separate football & defenders
    football  = group[group['team'] == 'football']

    if is_presnap:
        defenders = group[(group['team'] != 'football') &
                        (group['position'].isin(SAFETY_POSITIONS))]
    else:
        defenders = group[(group['team'] != 'football') &
                        (group['position'].isin(ALL_DEF_POSITIONS))]

    if football.empty or defenders.empty:
        return []   # names, positions, ranks

    line_of_scrimmage = football['x'].iloc[0]
    direction         = np.where(defenders['playDirection'].iloc[0] == 'right', 1, -1)

    # Rank by depth (x) in coverage direction
    defenders['depthRank'] = defenders['x'].rank(
        ascending=(direction == -1), method='dense'
    )

    # Focus between hashes
    between_hashes = (defenders['y'] >= FIELD_HASH_MIN) & (defenders['y'] <= FIELD_HASH_MAX)
    defenders = defenders[between_hashes]

    if defenders.empty:
        return []

    avg_x = defenders['x'].mean()
    sd_x  = defenders['x'].std()
    if is_presnap:
        if direction == 1:
            mask = (
                (defenders['x'] > avg_x) |
                ((defenders['x'] >= line_of_scrimmage + 10) & (avg_x <= line_of_scrimmage + 5))
            )
        else:
            mask = (
                (defenders['x'] < avg_x) |
                ((defenders['x'] <= line_of_scrimmage - 10) & (avg_x >= line_of_scrimmage - 5))
            )
    else:
        if direction == 1:
            mask = (
                ((defenders['x'] >= line_of_scrimmage + 10))
            )
        else:
            mask = (
                ((defenders['x'] <= line_of_scrimmage - 10))
            )

    deep_players = defenders[mask].copy()

    if deep_players.empty:
        return []

    # If more than max_shell_size, keep top ranks, then optionally filter to safeties
    if len(deep_players) > max_shell_size:
        deep_players = deep_players[deep_players['depthRank'].isin(range(1, max_shell_size + 1))]
        if use_safety_filter:
            safes = deep_players[deep_players['position'].isin(SAFETY_POSITIONS)]
            if not safes.empty:
                deep_players = safes

    if deep_players.empty:
            deep_info = []
    else:
        # Build per-player tuples: (name, position, rank)
        deep_info = [
        (row['displayName'], row['position'], row['depthRank'])
        for _, row in deep_players.iterrows()
        ]

    return deep_info

def get_deep_safeties_presnap(tracking_info_df):
    # ball_snap frame
    ball_snap_df = tracking_info_df[tracking_info_df['event']=='ball_snap']
    ball_snap_frame = ball_snap_df.groupby(['gameId','playId'])['frameId'].min().reset_index()
    tmp = tracking_info_df.merge(ball_snap_frame, on=['gameId','playId'], how='left', suffixes=('','_ball_snap'))
    tmp = tmp[tmp['frameId'] == tmp['frameId_ball_snap']]

    # QB's team → offense_team
    qb_teams = (tmp[tmp['position']=='QB']
                [['gameId','playId','team']]
                .drop_duplicates(['gameId','playId'])
                .rename(columns={'team':'offense_team'}))

    df = tmp.merge(qb_teams, on=['gameId','playId'], how='left')

    defense = df[df['team'] != df['offense_team']].copy()

    # group by play, apply helper
    result = (
        defense
        .groupby(['gameId','playId'], group_keys=False)
        .apply(lambda g: identify_deep_defenders(g, max_shell_size=2, use_safety_filter=True, is_presnap=True))
        .rename('deep_safeties_presnap_tuple')
        .reset_index()
    )

    # deep_safeties_presnap_tuple is a tuple: (names, positions, ranks)
    return result

def get_deep_safeties_postsnap(tracking_info_df):
    ALL_DEF_POSITIONS = ['FS','SS','CB','DB','LB','OLB','ILB','MLB','S']

    # Choose postsnap frame — here you used ball_snap + 10 frames
    ball_snap_df = tracking_info_df[tracking_info_df['event']=='ball_snap']
    ball_snap_frame = ball_snap_df.groupby(['gameId','playId'])['frameId'].min().reset_index()
    tmp = tracking_info_df.merge(ball_snap_frame, on=['gameId','playId'], how='left', suffixes=('','_ball_snap'))
    tmp = tmp[tmp['frameId'] == tmp['frameId_ball_snap'] + 10]

    # QB's team → offense_team
    qb_teams = (tmp[tmp['position']=='QB']
                [['gameId','playId','team']]
                .drop_duplicates(['gameId','playId'])
                .rename(columns={'team':'offense_team'}))

    df = tmp.merge(qb_teams, on=['gameId','playId'], how='left')

    defense = df[
        (df['team'] != df['offense_team']) &
        (df['position'].isin(ALL_DEF_POSITIONS) | (df['team'] == 'football'))
    ].copy()

    result = (
        defense
        .groupby(['gameId','playId'], group_keys=False)
        .apply(lambda g: identify_deep_defenders(g, max_shell_size=4, use_safety_filter=True, is_presnap=False))
        .rename('deep_safeties_postsnap_tuple')
        .reset_index()
    )
    return result

def build_presnap_features(tracking_info_df):
    """
    Runs all presnap diagnostic functions and merges into one table.
    Returns a DataFrame keyed by gameId + playId.
    """
    functions = [
       get_deep_safeties_presnap,
       get_deep_safeties_postsnap,
       get_shallow_rotation_down,
       get_safety_rotation_up,
       get_deep_rotation_down
        #get_presnap_motion,
        # add new functions here — nothing else changes
    ]

    dfs = [fn(tracking_info_df) for fn in functions]
    return reduce(
        lambda left, right: left.merge(right, on=['gameId','playId'], how='outer'),
        dfs
    )

def compute_deep_candidates(row):
    # presnap deep players: list of (name, position, rank)
    presnap_tuples = row['deep_safeties_presnap_tuple'] or []

    # extract names from tuples
    presnap_names = {t[0] for t in presnap_tuples if t}  # set of names

    rotate_up = set(row['deepPlayerRotateUp'] or [])
    deep_rotate_down = set(row['deepPlayerRotateDown'] or row['shallowPlayerRotateDown'] or [])

    # remove those who rotated up, then add those who rotated down (either deep or shallow)
    candidates = (presnap_names - rotate_up) | deep_rotate_down

    return list(candidates)
