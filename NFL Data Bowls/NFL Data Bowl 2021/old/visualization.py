from constants import *
from libraries import *

# Create green field
field = patches.Rectangle((0, 0), FIELD_LENGTH * SCALE, FIELD_WIDTH * SCALE, linewidth=0.1,
                        edgecolor='white', facecolor='green', zorder=0)

# Add endzones
endzone1 = patches.Rectangle((0, 0), 10 * SCALE, FIELD_WIDTH * SCALE, linewidth=0.1,
                            edgecolor='white', facecolor='orange', zorder=1)
endzone2 = patches.Rectangle(((FIELD_LENGTH - 10) * SCALE, 0), 10 * SCALE, FIELD_WIDTH * SCALE, linewidth=0.1,
                            edgecolor='white', facecolor='orange', zorder=1)

QB_EVENTS = ['pass_forward', 'pass_event', 'qb_sack', 'qb_strip_sack', 'run']
MAN_COLOR = '#1A6FBF'    # blue  — man coverage
ZONE_COLOR = '#E07B00'   # amber — zone coverage
DOWN_ORDINALS = {1: '1st', 2: '2nd', 3: '3rd', 4: '4th'}
TIME_FMT = '%Y-%m-%dT%H:%M:%S.%fZ'


def get_event_frames(sample_play):
    """Get the frame IDs for the ball snap and the QB event (pass thrown or sack)."""
    ball_snapped_frame = sample_play.loc[sample_play['event'] == 'ball_snap', 'frameId'].iloc[0]
    qb_event_frame = sample_play.loc[sample_play['event'].isin(QB_EVENTS), 'frameId'].iloc[0]
    return ball_snapped_frame, qb_event_frame


def _seconds_between(t1_str, t2_str):
    """Return round(t1 - t2, 2) in seconds, given two timestamp strings in TIME_FMT."""
    t1 = datetime.datetime.strptime(t1_str, TIME_FMT)
    t2 = datetime.datetime.strptime(t2_str, TIME_FMT)
    return round((t1 - t2).total_seconds(), 2)


def draw_play(frame_id, fig, ax, sample_play, sample_play_info, coverage_df=None):
    """
    Parameters
    ----------
    frame_id : int
        Frame ID to draw.
    fig : matplotlib.figure.Figure
        Figure to draw on.
    ax : matplotlib.axes.Axes
        Axes to draw on.
    sample_play : DataFrame
        DataFrame containing tracking data for a single play.
    sample_play_info : DataFrame
        DataFrame containing play information for a single play.
    coverage_df : optional DataFrame with columns [nflId, coverage, prob_man, prob_zone]
                  produced by coverage_clustering.py. When provided, defensive players
                  are coloured by coverage type and annotated with their probability.
                  Pass the cluster_results filtered to this play, e.g.:
                      coverage_df = cluster_results[
                          (cluster_results['gameId'] == game_id) &
                          (cluster_results['playId'] == play_id)
                      ]
    """
    ax.cla()

    ball_snapped_frame, qb_event_frame = get_event_frames(sample_play)
    start_time = sample_play.loc[sample_play['event'] == 'ball_snap', 'time'].iloc[0]

    sample_frame = sample_play[sample_play['frameId'] == frame_id]


    possession_team = sample_play_info['possessionTeam'].iloc[0]
    home_team = sample_play_info['homeTeamAbbr'].iloc[0]
    away_team = sample_play_info['visitorTeamAbbr'].iloc[0]

    is_home_offense = (possession_team == home_team)
    offense_team = home_team if is_home_offense else away_team
    defense_team = away_team if is_home_offense else home_team
    offense_type = 'home' if is_home_offense else 'away'
    defense_type = 'away' if is_home_offense else 'home'

    # Add direction to football, matching it to qb
    sample_frame.loc[sample_frame['team'] == 'football', 'o'] = float(
        sample_frame.loc[sample_frame['position'] == 'QB', 'o'].iloc[0]
    )

    sample_frame_dir = sample_frame['playDirection'].iloc[0]
    opposite_direction = 'right' if sample_frame_dir == 'left' else 'left'

    # direction = +1 when playing left-to-right, -1 when right-to-left
    direction = -1 if sample_frame_dir == 'left' else 1
    left_endzone_team = defense_team if sample_frame_dir == 'left' else offense_team
    right_endzone_team = offense_team if sample_frame_dir == 'left' else defense_team


    quarter = int(sample_play_info['quarter'].iloc[0])
    down = int(sample_play_info['down'].iloc[0])
    offense_personnel = sample_play_info['personnelO_short'].iloc[0]
    defense_personnel = sample_play_info['personnelD_short'].iloc[0]
    yards_to_go = int(sample_play_info['yardsToGo'].iloc[0]) * SCALE

    game_time = datetime.datetime.strptime(sample_play_info['gameClock'].iloc[0], '%M:%S:%f')

    visitor_score = int(sample_play_info['preSnapVisitorScore'].iloc[0])
    home_score = int(sample_play_info['preSnapHomeScore'].iloc[0])
    play_description = sample_play_info['playDescription'].iloc[0]

    x_adjust = 5 * SCALE

    offense_message = f"{offense_personnel}\n"
    defense_message = f"{defense_personnel}\n"


    down_distance = f'{DOWN_ORDINALS[down]} and {yards_to_go}'

    scoreboard_x = (FIELD_LENGTH - 10) * SCALE if sample_frame_dir == 'left' else 0
    line_of_scrimmage = SCALE * (
        int(sample_play_info['absoluteYardlineNumber'].iloc[0]) + 20 if sample_frame_dir == 'left'
        else 100 - int(sample_play_info['absoluteYardlineNumber'].iloc[0])
    )

    qb = sample_frame[(sample_frame['position'] == 'QB')]
    qb_x = qb['x'].iloc[0] if not qb.empty else None
    qb_y = qb['y'].iloc[0] if not qb.empty else None

    # Get y location of football
    football_y = sample_frame.loc[sample_frame['team'] == 'football', 'y'].iloc[0]
    football_x = sample_frame.loc[sample_frame['team'] == 'football', 'x'].iloc[0]
    if football_y > (FIELD_WIDTH - HASH_DIST - 1):
        offense_message += f'Football on {opposite_direction} hash\n'
    elif football_y < (HASH_DIST + 1):
        offense_message += f'Football on {sample_frame_dir} hash\n'
    else:
        offense_message += f'Football in middle of field\n'

    time_qb_event = ''
    if frame_id >= ball_snapped_frame:
        frame_time = sample_frame.loc[sample_frame['team'] == 'football', 'time'].iloc[0]
        time_diff = _seconds_between(frame_time, start_time)

        if frame_id >= qb_event_frame:
            qb_event_time = sample_play.loc[
                (sample_play['frameId'] == qb_event_frame) & (sample_play['team'] == 'football'), 'time'
            ].iloc[0]
            time_qb_event = str(_seconds_between(qb_event_time, start_time))
    else:
        # Describe offensive and defensive alignment
        offensive_players = sample_frame[(sample_frame['team'] == offense_type) & (sample_frame['frameId'] == frame_id)]
        defensive_players = sample_frame[(sample_frame['team'] == defense_type) & (sample_frame['frameId'] == frame_id)]

        near_los = abs(offensive_players['x'] - line_of_scrimmage) <= 4
        not_qb = offensive_players['position'] != 'QB'


        # Start with players in motion
        player_in_motion = False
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
            offense_message += f', #{int(accelerating_players_off["jerseyNumber"].iloc[0])} in motion'

            # Exclude accelerating players from the count of players near the line of scrimmage
            offensive_players = offensive_players[~offensive_players.index.isin(accelerating_players_off.index)]

        # Count all offensive players with y position south and north of the QB by at least 3 yards
        players_top = offensive_players[offensive_players['y'] > qb_y + 3]
        players_bottom = offensive_players[offensive_players['y'] < qb_y - 3]

        num_top = len(players_top)
        num_bottom = len(players_bottom)

        if num_top != num_bottom:
            bunch_side = players_top if num_top > num_bottom else players_bottom
            if max(bunch_side['x']) - min(bunch_side['x']) < 2:
                bunch_type = 'tight bunch'
            else:
                bunch_type = 'wide bunch'

            heavy_side = opposite_direction if num_top > num_bottom else sample_frame_dir
            offense_message += f'{max(num_top, num_bottom)}x{min(num_top, num_bottom)} to the {heavy_side} ({bunch_type})\n'
        else:
            offense_message += f'{num_top}x{num_bottom}\n'


        # Find players behind or right next to the QB
        players_behind_qb = offensive_players[(abs(offensive_players['x'] - qb_x) > 2) & \
                                              (abs(offensive_players['y'] - qb_y) <= 3) & (not_qb)]
        if not players_behind_qb.empty:
            offense_message += f'{len(players_behind_qb)} players behind QB\n'

        players_next_to_qb = offensive_players[(abs(offensive_players['x'] - qb_x) <= 2) & \
                                               (abs(offensive_players['y'] - qb_y) <= 3) & (not_qb)]
        if not players_next_to_qb.empty:
            players_right_above_qb = players_next_to_qb[players_next_to_qb['y'] > qb_y]
            players_right_below_qb = players_next_to_qb[players_next_to_qb['y'] < qb_y]

            if not players_right_above_qb.empty:
                offense_message += f'{players_right_above_qb["position"].iloc[0]} to QBs {opposite_direction}, '
            if not players_right_below_qb.empty:
                offense_message += f'{players_right_below_qb["position"].iloc[0]} player(s) to QBs {sample_frame_dir}\n'
            else:
                offense_message += f'\n'


        # See how many safeties are deep
        deep_safeties = defensive_players[defensive_players['position'].isin(['FS', 'SS','S','DB','CB'])]

        avg_defense_x = defensive_players['x'].mean()
        sd_defense_x = defensive_players['x'].std()

        num_deep_safeties = sum((deep_safeties['x'] > avg_defense_x + sd_defense_x) | (deep_safeties['x'] > football_x + 10))\
            if direction == 1 else sum((deep_safeties['x'] < avg_defense_x - sd_defense_x) | (deep_safeties['x'] < football_x - 10))
        if num_deep_safeties > 0:
            defense_message += f'{num_deep_safeties}-hi look pre-snap\n'
        else:
            defense_message += f'No deep safeties pre-snap\n'

        # Count number of CBs or DBs close to line of scrimmage
        close_corners = defensive_players[defensive_players['position'].isin(['CB', 'DB','FS','SS'])]
        num_close_corners = sum(abs(close_corners['x'] - football_x) <= 2)

        defense_message += f'{num_close_corners} CB(s) right on LOS \n'

        # Count number of LBs
        close_lbs = defensive_players[defensive_players['position'].isin(['LB','ILB','OLB','MLB'])]
        num_close_lbs = sum(abs(close_lbs['x'] - football_x) <= 2)
        defense_message += f'{num_close_lbs} LB(s) right on LOS\n'

        if player_in_motion:
            accelerating_players_def = defensive_players[(defensive_players['a'] > 2) & (defensive_players['s'] > 2)]
            if not accelerating_players_def.empty:
                defense_message += f'Defensive player in motion'
            else:
                defense_message += f'No defensive player in motion'
    



        if line_of_scrimmage < 50 * SCALE or line_of_scrimmage > (FIELD_LENGTH - 50) * SCALE:
            offense_x = 60 * SCALE
            defense_x = (60 + (-1 * direction * 20)) * SCALE
        else:
            offense_x = line_of_scrimmage + (x_adjust * -5 * direction)
            defense_x = line_of_scrimmage + (x_adjust * 5 * direction)

        ax.text(offense_x, FIELD_WIDTH * SCALE / 2.0, offense_message,
                color='red', fontsize=8 * SCALE, ha='center', va='center',
                bbox=dict(facecolor='white', alpha=0.8))
        
        ax.text(defense_x, FIELD_WIDTH * SCALE / 2.0, defense_message,
                color='blue', fontsize=8 * SCALE, ha='center', va='center',
                bbox=dict(facecolor='white', alpha=0.8))

        time_diff = 0

    game_time -= datetime.timedelta(seconds=int(time_diff))
    game_time_str = game_time.strftime('%M:%S')

    ax.add_patch(field)
    ax.add_patch(endzone1)
    ax.add_patch(endzone2)
    ax.set_xlim(0, FIELD_LENGTH * SCALE)
    ax.set_ylim(0, FIELD_WIDTH * SCALE)
    ax.set_xticks([])
    ax.set_yticks([])

    for i in range(10, (FIELD_LENGTH - 10) + 1, 1):
        if i % 5 != 0:
            for y in (HASH_DIST * SCALE, (FIELD_WIDTH - HASH_DIST) * SCALE):
                ax.add_patch(patches.Rectangle((i * SCALE, y), SCALE / 9.0, 2 * SCALE / 3.0, linewidth=0.1,
                                                edgecolor='white', facecolor='white', zorder=1))
        if i % 5 == 0:
            ax.axvline(x=i * SCALE, linestyle='--', color='white', linewidth=1 * SCALE)
        if i % 10 == 0 and 10 < i < 110:
            yard_num = str(min(i - 10, 110 - i))
            ax.text(i * SCALE, 0, yard_num, color='white', fontsize=24 * SCALE, ha='center', va='bottom')
            ax.text(i * SCALE, FIELD_WIDTH * 0.9 * SCALE, yard_num, color='white', fontsize=24 * SCALE, ha='center', va='bottom')
    # Build a coverage lookup from nflId → cluster label (play-level, same for every frame)
    coverage_lookup = {}
    if coverage_df is not None and not coverage_df.empty:
        coverage = coverage_df[['coverage']]
    else:
        coverage = None

    scoreboard_text = f"""
    {away_team} vs {home_team}
    {visitor_score} - {home_score}
    {down_distance}
    Q{quarter}: {game_time_str}\n
    Time of Play:
    {time_diff}s
    Time of QB Event
    (pass thrown or sack):
    {time_qb_event}s\n
    {coverage}
    """
    ax.text(scoreboard_x, FIELD_WIDTH * SCALE, scoreboard_text, color='black',
            fontsize=6 * SCALE, ha='left', va='top', bbox=dict(facecolor='white', alpha=0.8))

    ax.text(5 * SCALE, FIELD_WIDTH * 0.5 * SCALE, left_endzone_team, color='black', fontsize=24 * SCALE, ha='center', va='center', rotation=90)
    ax.text((FIELD_LENGTH - 5) * SCALE, FIELD_WIDTH * 0.5 * SCALE, right_endzone_team, color='black', fontsize=24 * SCALE, ha='center', va='center', rotation=-90)

    ax.axvline(x=line_of_scrimmage, color='black', linewidth=2 * SCALE)
    first_down_line = (line_of_scrimmage + (yards_to_go * direction)) * SCALE
    ax.axvline(x=first_down_line, color='yellow', linewidth=2 * SCALE)

    for _, entry in sample_frame.iterrows():
        x_pos = entry['x'] * SCALE
        y_pos = entry['y'] * SCALE
        player_direction = entry['dir']
        position = entry['position']
        orientation = entry['o']
        jersey_number = entry['jerseyNumber']
        route = entry['route']
        nfl_id = entry['nflId']

        if pd.isna(jersey_number):
            football = patches.Ellipse((x_pos, y_pos), width=1 * SCALE, height=0.5 * SCALE,
                                        color='brown', angle=orientation - 90, lw=1, zorder=3)
            ax.add_patch(football)
            continue

        is_offense = (entry['team'] == offense_type)

        if is_offense:
            circle_color, text_color = 'red', 'black'
            circle_text = str(int(jersey_number))
            if frame_id < qb_event_frame and not pd.isna(route):
                ax.text(x_pos + (x_adjust * -1 * direction), y_pos, route,
                        color='red', fontsize=8 * SCALE, ha='center', va='center',
                        bbox=dict(facecolor='white', alpha=0.8))
        else:
            if nfl_id in coverage_lookup:
                circle_color = MAN_COLOR if coverage_lookup[nfl_id] == 0 else ZONE_COLOR
                text_color = 'white'
            else:
                circle_color, text_color = 'blue', 'white'
            circle_text = position

        player = patches.Circle((x_pos, y_pos), radius=1.2 * SCALE,
                                 color=circle_color, ec='black', lw=1, zorder=3)
        ax.add_patch(player)

        cone_length = 4 * SCALE
        cone_width = 2.4 * SCALE
        dx = cone_length * np.cos(np.radians(90 - orientation))
        dy = cone_length * np.sin(np.radians(90 - orientation))
        cone = patches.FancyArrow(
            x_pos + dx, y_pos + dy, -dx, -dy,
            width=0.01, head_width=cone_width, head_length=cone_length,
            length_includes_head=True, color=circle_color, alpha=0.6, zorder=2, ec=None
        )
        ax.add_patch(cone)
        ax.arrow(x_pos, y_pos,
                 2 * SCALE * np.cos(np.radians(90 - player_direction)),
                 2 * SCALE * np.sin(np.radians(90 - player_direction)),
                 head_width=0.5 * SCALE, head_length=0.5 * SCALE,
                 fc=circle_color, ec=circle_color)

        ax.text(x_pos, y_pos, circle_text, color=text_color, fontsize=8 * SCALE, ha='center', va='center')

    # Coverage legend (only when coverage data is provided) — built from labels actually present
    if coverage_lookup:
        present_labels = sorted(set(coverage_lookup.values()))
        for label in present_labels:
            color = MAN_COLOR if label == 0 else ZONE_COLOR
            ax.plot([], [], 'o', color=color, markersize=8 * SCALE, label=str(label))
        ax.legend(loc='lower right', fontsize=6 * SCALE, framealpha=0.8, markerscale=1, handlelength=1)

    ax.set_title(play_description, wrap=True)
    fig.tight_layout()
    canvas = FigureCanvasAgg(fig)
    return copy.deepcopy(canvas)