from libraries import *
from constants import *

# General function: combine weekly tracking data into a single DataFrame
def combine_tracking_data(start_week=1, end_week=17):
    """
    Combine weekly tracking data from CSV files into a single DataFrame.

    Returns:
    - pd.DataFrame: Combined tracking data.
    """
    tracking_data_frames = []
    for week in range(start_week, end_week + 1):
        week_file = f"Datasets/week{week}.csv"
        week_data = pd.read_csv(week_file)
        tracking_data_frames.append(week_data)
    
    combined_tracking_data = pd.concat(tracking_data_frames, ignore_index=True)
    return combined_tracking_data

# General function to load data from a CSV file
def load_data(use_cleaned_file, data_types):
    
    """
    Load data from a cleaned CSV file or a raw CSV file.

    Parameters:
    - use_cleaned_file (bool): If True, load from the cleaned CSV file; otherwise, load from the raw CSV file.
    - data_types (list): Types of data to load. Only allowed values are 'game_info', 'player_info', 'tracking_info', or 'play_info'.

    Returns:
    - pd.DataFrame: Loaded data as a pandas DataFrame.
    """

    data_frames = []

    # If data_types is not one of the allowed values, or is empty list, raise a ValueError
    if any(~pd.Series(data_types).isin(['game_info', 'player_info', 'tracking_info', 'play_info'])) or not data_types:
        raise ValueError("Invalid data_types. Only allowed values are 'game_info', 'player_info', 'tracking_info', or 'play_info'.")
    
    # if use_cleaned_file is True, load from the cleaned CSV file; otherwise, load from the raw CSV file
    for data_type in data_types:
        if use_cleaned_file:
            data_file = f'Cleaned NFL Datasets/cleaned_{data_type}.csv'
        else:
            data_file = f'Datasets/{data_type}.csv'

        data_frame = pd.read_csv(data_file)
        data_frames.append(data_frame)
    
    return data_frames

# General functions: retrieve data for specific game and play
def get_tracking_info(game_id, play_id,tracking_info_df):
    return tracking_info_df[(tracking_info_df['gameId'] == game_id) & (tracking_info_df['playId'] == play_id)]

def get_play_description(game_id, play_id,play_info_df):
    return play_info_df[(play_info_df['gameId'] == game_id) & 
                        (play_info_df['playId'] == play_id)]['playDescription'].values[0]

# Clean player_info_df
def clean_player_info(player_info_df):
    """
    Clean the player_info DataFrame by removing duplicates and keeping only the first occurrence of each player.

    Parameters:
    - player_info_df (pd.DataFrame): The player_info DataFrame to be cleaned.

    Returns:
    - pd.DataFrame: Cleaned player_info DataFrame.
    """
    # Remove duplicates based on 'nflId' and keep only the first occurrence
    cleaned_player_info_df = player_info_df.drop_duplicates(subset='nflId', keep='first')

    # Clean up height column
    cleaned_player_info_df['height'] = cleaned_player_info_df['height'].apply(lambda x: \
                                int(x.split('-')[0]) * 12 + int(x.split('-')[1]) if '-' in x else int(x))
    
    cleaned_player_info_df = cleaned_player_info_df.drop_duplicates()
    return cleaned_player_info_df


# Play info cleaning helper functions:
def simplify_position(position):
    if re.search(r'.*LB.*', position):
        return 'LB'
    elif re.search(r'.*S.*', position) or 'CB' in position:
        return 'DB'
    elif position == 'nan':
        return 'Football'
    else:
        return position

def def_personnel(game_id, play_id, tracking_info_df):

    sample_play = get_tracking_info(game_id, play_id, tracking_info_df)

    # Convert all defensive positions to DB or LB
    start_of_play_frame = sample_play[sample_play['frameId']==1]


    tmp = (start_of_play_frame[['position','nflId']]).drop_duplicates()

    tmp = tmp[tmp['position'].isin(['RB','TE','WR','QB'])]

    # Get how many of each defensive type there is, and return string
    position_counts = Counter(tmp[tmp['position'].isin(['DB', 'LB'])]['position'])
    position_string = ', '.join([f"{count} {pos}" for pos, count in position_counts.items()])
    position_string = f"{11 - sum(position_counts.values())} DL, " + position_string 
    return position_string

def off_personnel(game_id, play_id, tracking_info_df):
    sample_play = get_tracking_info(game_id, play_id, tracking_info_df)
    tmp = (sample_play[['position','nflId']]).drop_duplicates()

    position_counts = Counter(tmp[tmp['position'].isin(['RB','TE','WR'])]['position'])
    # Make sure the string is ordered: __ RB, __ TE, __ WR
    position_string = ', '.join([f"{count} {pos}" for pos, count in sorted(position_counts.items())])
    if sum(position_counts.values()) < 5:
        ol_string = '6 OL, '
    else: 
        ol_string = ''
    position_string = ol_string + position_string 
    return position_string

def offense_type(personnel) :
    offense_type = ''

    if '6 OL' in personnel:
        offense_type += 'Jumbo '
    
    # Get number of RB and # of TE
    num_rb = int(re.search(r'(\d+) RB', personnel).group(1)) if re.search(r'(\d+) RB', personnel) else 0
    num_te = int(re.search(r'(\d+) TE', personnel).group(1)) if re.search(r'(\d+) TE', personnel) else 0

    offense_type += f"{num_rb}{num_te} personnel"
    return offense_type


def num_pass_rushers(game_id, play_id, tracking_info_df):
    sample_play = get_tracking_info(game_id, play_id, tracking_info_df)
    line_of_scrimmage_location = sample_play.loc[(sample_play['team'] == 'football') & (sample_play['frameId'] == 1), 'x'].iloc[0]

    qb_event_frame = sample_play[sample_play['event'].isin(['pass_forward','qb_sack','qb_strip_sack','run'])]

    drive_direction = sample_play['playDirection'].iloc[0]

    qb_event_frame['position'] = qb_event_frame['position'].apply(lambda x: simplify_position(x) if not pd.isna(x) else 'Football')

    defenders_df = qb_event_frame[qb_event_frame['position'].isin(['DL','LB','DB'])]

    defenders_df = defenders_df.drop_duplicates(subset=['nflId'])

    if drive_direction == 'left':
        num_pass_rushers = 11 - len(defenders_df[defenders_df['x'] < line_of_scrimmage_location])
    else:
        num_pass_rushers = 11 - len(defenders_df[defenders_df['x'] > line_of_scrimmage_location])
    return num_pass_rushers

def defense_type(personnel) :
    
    if '4 DB' in personnel:
        return 'Base Package'
    elif '5 DB' in personnel:
        return 'Nickel Package'
    elif '6 DB' in personnel:
        return 'Dime Package'
    else:
        return 'Other'
    

def clean_play_info(play_info_df, game_info_df, tracking_info_df):
    """
    Clean the play_info DataFrame by adding defensive and offensive personnel information.

    Parameters:
    - play_info_df (pd.DataFrame): The play_info DataFrame to be cleaned.
    - tracking_info_df (pd.DataFrame): The tracking_info DataFrame used to extract personnel information.
    - game_info_df (pd.DataFrame): The game_info DataFrame used to merge game-level information.

    Returns:
    - pd.DataFrame: Cleaned play_info DataFrame with added personnel columns.
    """
        # Filter out run plays + plays with missing offenseFormation and numberDefendersInBox
    play_info_df.dropna(subset=['passResult','offenseFormation','defendersInTheBox','numberOfPassRushers'], inplace=True)

    # Filter out spikes and fake field goals/punts
    play_info_df = play_info_df[~play_info_df['playDescription'].str.contains('spiked|formation', case=False)]

    # Fill missing values in 'yardlineSide' with 'Midfield'
    play_info_df.loc[pd.isna(play_info_df['yardlineSide']),'yardlineSide'] = 'Midfield'

    # Fill missing values in 'absoluteYardlineNumber' 
    play_info_df['absoluteYardlineNumber'] = play_info_df.apply(lambda x: \
        (100 - x['yardlineNumber']) - 10 if x['yardlineSide'] == x['possessionTeam'] else \
        x['yardlineNumber'] - 10, axis=1)

    # Fill missing dropback values with 'Unknown'
    play_info_df.loc[pd.isna(play_info_df['typeDropback']),'typeDropback'] = 'UNKNOWN'

    # Fill missing penaltyCodes and penaltyJerseyNumbers with 'No Penalty'
    play_info_df.loc[pd.isna(play_info_df['penaltyCodes']),'penaltyCodes'] = 'No Penalty'
    play_info_df.loc[pd.isna(play_info_df['penaltyJerseyNumbers']),'penaltyJerseyNumbers'] = 'No Penalty'

    # Forward fill preSnapHomeScore and preSnapVisitorScore
    play_info_df['preSnapHomeScore'] = play_info_df['preSnapHomeScore'].ffill()
    play_info_df['preSnapVisitorScore'] = play_info_df['preSnapVisitorScore'].ffill()

    # Get gameClock value from playDescription column
    play_info_df['playDescription'] = play_info_df['playDescription'].str.replace( r'(?<!\d):(\d{2})', r'0:\g<1>', regex=True)
    play_info_df['gameClock'] = play_info_df['playDescription'].str.extract(r'(\d+:\d+)') + ':00'

    # Add personnel decisions as needed
    play_info_df['personnelO'] = play_info_df.apply(lambda x: off_personnel(x['gameId'], x['playId'], tracking_info_df) if pd.isna(x['personnelO']) else x['personnelO'], axis=1)
    play_info_df['personnelD'] = play_info_df.apply(lambda x: def_personnel(x['gameId'], x['playId'], tracking_info_df) if pd.isna(x['personnelD']) else x['personnelD'], axis=1)
    #play_info_df['numberOfPassRushers'] = play_info_df.apply(lambda x: num_pass_rushers(x['gameId'], x['playId'], tracking_info_df) if pd.isna(x['numberOfPassRushers']) else x['numberOfPassRushers'], axis=1)

    # Add offense type based on personnelO
    play_info_df['personnelO_short'] = play_info_df.apply(lambda x: offense_type(x['personnelO']), axis=1)

    # Add defense type based on personnelD and remove plays with 'Other' defense type for now (can analyze separately later)
    play_info_df['personnelD_short'] = play_info_df.apply(lambda x: defense_type(x['personnelD']), axis=1)
    play_info_df = play_info_df[play_info_df['personnelD_short'] != 'Other']
    
    # Include game-level information in play_info_df by merging with game_info_df on 'gameId'
    play_info_df = pd.merge(play_info_df, game_info_df, on='gameId', how='left')

    # Create defendingTeam column by taking the opposite of the possessionTeam column
    play_info_df['defendingTeam'] = play_info_df.apply(
        lambda x: x['homeTeamAbbr'] if x['possessionTeam'] == x['visitorTeamAbbr'] else x['visitorTeamAbbr'], 
        axis=1)    
    
    # For now, remove plays with multiple QBs or with defensive players
    play_info_df = play_info_df[~play_info_df['personnelO'].str.contains('2 QB')]
    play_info_df = play_info_df[~play_info_df['personnelO'].str.contains('DL|LB|CB|S|DB')]

    play_info_df = play_info_df.drop_duplicates()   
    return play_info_df

def canonicalize_ball_snap(
    tracking_info_df,
    preferred_snap_frame=11,
    exclude_frame_one=True
):
    """
    Select one canonical ball-snap frame per (gameId, playId).

    Rule:
      1. Prefer frame 11 whenever at least one non-football row is labeled ball_snap.
      2. Otherwise, choose the frame with the most non-football ball_snap labels.
      3. Break a count tie by choosing the earlier frame.
      4. Optionally drop plays whose chosen snap frame is 1.

    Returns
    -------
    cleaned_tracking : DataFrame
        Original tracking data with one standardized ball_snap frame per play.
    snap_frames : DataFrame
        Audit table containing the selected snap frame and supporting count.
    """

    # Football often does not receive the event label, so do not use it
    # to determine candidate snap-frame counts.
    snap_counts = (
        tracking_info_df
        .loc[
            (tracking_info_df["event"] == "ball_snap") &
            (tracking_info_df["team"] != "football"),
            ["gameId", "playId", "frameId"]
        ]
        .groupby(["gameId", "playId", "frameId"])
        .size()
        .rename("n_ball_snap_rows")
        .reset_index()
    )

    # Select one frame per play:
    # frame 11 > largest event count > earliest frame
    snap_frames = (
        snap_counts
        .assign(
            is_preferred_frame=lambda d: (
                d["frameId"] == preferred_snap_frame
            )
        )
        .sort_values(
            [
                "gameId",
                "playId",
                "is_preferred_frame",
                "n_ball_snap_rows",
                "frameId"
            ],
            ascending=[
                True,
                True,
                False,
                False,
                True
            ]
        )
        .drop_duplicates(["gameId", "playId"], keep="first")
        .rename(columns={"frameId": "snapFrameId"})
        .drop(columns="is_preferred_frame")
        .reset_index(drop=True)
    )

    # Drop plays whose best available snap frame is frame 1.
    if exclude_frame_one:
        snap_frames = snap_frames.loc[
            snap_frames["snapFrameId"] != 1
        ].copy()

    # Retain only plays with an accepted canonical snap frame.
    cleaned_tracking = tracking_info_df.merge(
        snap_frames[["gameId", "playId", "snapFrameId"]],
        on=["gameId", "playId"],
        how="inner"
    ).copy()

    # Remove all original ball_snap labels, including labels at
    # non-canonical candidate frames.
    cleaned_tracking.loc[
        cleaned_tracking["event"].eq("ball_snap"),
        "event"
    ] = np.nan

    # Assign ball_snap to every row at the chosen frame:
    # football, offense, and defense all receive the same canonical label.
    cleaned_tracking.loc[
        cleaned_tracking["frameId"].eq(cleaned_tracking["snapFrameId"]),
        "event"
    ] = "ball_snap"

    cleaned_tracking = cleaned_tracking.drop(columns="snapFrameId")

    return cleaned_tracking, snap_frames

def clean_tracking_info(tracking_info_df, play_info_df):
    """
    Clean tracking data, standardize events, and assign one canonical
    ball-snap frame per play.
    """

    tracking_info_df = tracking_info_df.copy()

    # Keep only plays present in play_info_df.
    valid_play_index = play_info_df.set_index(
        ["gameId", "playId"]
    ).index

    tracking_info_df = tracking_info_df.loc[
        tracking_info_df.set_index(["gameId", "playId"]).index.isin(
            valid_play_index
        )
    ].copy()

    # Mark final frame of each retained play.
    is_last_frame = (
        tracking_info_df.groupby(["gameId", "playId"])["frameId"]
        .transform("max")
        .eq(tracking_info_df["frameId"])
    )

    tracking_info_df.loc[is_last_frame, "event"] = "end"


    # Retain only the events used in the analysis.
    valid_events = [
        "qb_strip_sack",
        "qb_sack",
        "pass_shovel",
        "run",
        "ball_snap",
        "pass_forward"
    ]

    tracking_info_df["event"] = tracking_info_df["event"].where(
        tracking_info_df["event"].isin(valid_events),
        other=np.nan
    )

    # Filter to plays that have at least one DEFENSIVE_POSITIONS player present at some frame AND one OFFENSIVE_POSITIONS player present at some frame.
    valid_plays = (
        tracking_info_df
        .groupby(["gameId", "playId"])
        .agg(
            has_offense=pd.NamedAgg(
                column="position",
                aggfunc=lambda x: x.isin(OFFENSIVE_POSITIONS).any()
            ),
            has_defense=pd.NamedAgg(
                column="position",
                aggfunc=lambda x: x.isin(DEFENSIVE_POSITIONS).any()
            )
        )
        .query("has_offense and has_defense")
    )

    tracking_info_df = tracking_info_df.merge(
        valid_plays.reset_index()[["gameId", "playId"]],
        on=["gameId", "playId"],
        how="inner"
    )

    # ---------------------------------------------------------------
    # CANONICALIZE BALL SNAP
    # Prefer frame 11 if it appears; otherwise use the candidate
    # frame with the most ball_snap labels. Drop plays selecting frame 1.
    # ---------------------------------------------------------------
    tracking_info_df, snap_frame_audit = canonicalize_ball_snap(
        tracking_info_df=tracking_info_df,
        preferred_snap_frame=11,
        exclude_frame_one=True
    )

    # Build play-level event combinations after snap normalization.
    all_events_df = (
        tracking_info_df
        .loc[
            tracking_info_df["event"].notna(),
            ["event", "gameId", "playId"]
        ]
        .drop_duplicates()
        .groupby(["gameId", "playId"])["event"]
        .agg(", ".join)
        .reset_index()
    )

    # Keep relevant pass-play event combinations.
    relevant_events = [
        "ball_snap, pass_forward",
        "ball_snap, qb_sack",
        "ball_snap, pass_shovel",
        "ball_snap, qb_strip_sack"
    ]

    relevant_plays_df = all_events_df.loc[
        all_events_df["event"].isin(relevant_events),
        ["gameId", "playId"]
    ]

    tracking_info_df = tracking_info_df.merge(
        relevant_plays_df,
        on=["gameId", "playId"],
        how="inner"
    )

    # Standardize all pass outcomes as pass_event.
    tracking_info_df["event"] = tracking_info_df["event"].replace({
        "pass_forward": "pass_event",
        "qb_sack": "pass_event",
        "pass_shovel": "pass_event",
        "qb_strip_sack": "pass_event"
    })

    # Frame 1 is always pre-snap now because canonical-frame-1 plays
    # were already excluded above.
    tracking_info_df.loc[
        tracking_info_df["frameId"] == 1,
        "event"
    ] = "pre_snap"


    # Standardize football position.
    tracking_info_df["position"] = tracking_info_df["position"].fillna(
        "Football"
    )

    # Remove plays / frames with insufficient offensive-player records.
    tracking_info_offense = (
        tracking_info_df
        .loc[
            tracking_info_df["position"].eq("QB"),
            ["gameId", "playId", "team"]
        ]
        .drop_duplicates()
    )

    tracking_info_offense = tracking_info_df.merge(
        tracking_info_offense,
        on=["gameId", "playId", "team"],
        how="inner"
    )

    tracking_info_offense_counts = (
        tracking_info_offense
        .groupby(["gameId", "playId", "team", "frameId"])
        .size()
        .rename("count")
        .reset_index()
        .query("count > 4")
    )

    tracking_info_df = tracking_info_df.merge(
        tracking_info_offense_counts[
            ["gameId", "playId", "frameId"]
        ].drop_duplicates(),
        on=["gameId", "playId", "frameId"],
        how="inner"
    )

    return tracking_info_df.drop_duplicates()
