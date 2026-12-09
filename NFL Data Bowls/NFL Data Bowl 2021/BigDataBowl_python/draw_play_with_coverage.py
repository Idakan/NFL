"""
draw_play_with_coverage.py
--------------------------
Drop-in replacement for the draw_play function from ntks.ipynb.

The only change from the original is an optional coverage_df parameter.
When provided, defensive players are coloured by coverage type and
annotated with their man/zone probability.

Usage
-----
# Filter cluster_results to just this play
play_coverage = cluster_results[
    (cluster_results['gameId'] == game_id) &
    (cluster_results['playId'] == play_id)
]

canvases = [
    draw_play(frame, sample_play, ball_snapped_frame, qb_event_frame,
              start_time, sample_play_info, coverage_df=play_coverage)
    for frame in range(1, num_frames)
]

# If clustering hasn't been run yet, omit coverage_df entirely and
# the function behaves exactly as the original.
"""

import datetime
import copy
import numpy as np
import pandas as pd
import matplotlib.patches as patches
from matplotlib.backends.backend_agg import FigureCanvasAgg

# Coverage colour palette
MAN_COLOR  = '#1A6FBF'   # blue  — man coverage
ZONE_COLOR = '#E07B00'   # amber — zone coverage


def draw_play(frame_id, sample_play, ball_snapped_frame, qb_event_frame, start_time,
              sample_play_info, coverage_df=None):
    """
    Parameters
    ----------
    frame_id           : int, current frame to render
    sample_play        : DataFrame, all tracking rows for this play
    ball_snapped_frame : int, frameId of ball snap event
    qb_event_frame     : int, frameId of pass/sack event
    start_time         : str, ISO timestamp of snap frame (for elapsed time)
    sample_play_info   : DataFrame, play-level metadata (one row)
    coverage_df        : optional DataFrame with columns
                         [nflId, cluster, coverage (optional)]
                         from coverage_clustering.run_pipeline().
                         When provided, defensive players are coloured:
                           cluster 0 → MAN_COLOR (blue)
                           cluster 1 → ZONE_COLOR (amber)
                         and annotated with their cluster label above the circle.
    """
    ax.cla()
    canvas = FigureCanvasAgg(fig)

    sample_frame = sample_play[sample_play['frameId'] == frame_id]

    # Match QB orientation to football
    sample_frame.loc[sample_frame['team'] == 'football', 'o'] = float(
        sample_frame.loc[sample_frame['position'] == 'QB', 'o'].iloc[0]
    )

    sample_frame_dir          = sample_frame['playDirection'].iloc[0]
    sample_play_possession_team = sample_play_info['possessionTeam'].iloc[0]
    sample_play_home_team       = sample_play_info['homeTeamAbbr'].iloc[0]
    sample_play_away_team       = sample_play_info['visitorTeamAbbr'].iloc[0]
    sample_play_quarter         = int(sample_play_info['quarter'].iloc[0])
    sample_play_down            = int(sample_play_info['down'].iloc[0])
    sample_play_yards_to_go     = int(sample_play_info['yardsToGo'].iloc[0]) * scale
    sample_play_game_time       = sample_play_info['gameClock'].iloc[0]
    sample_play_game_time       = datetime.datetime.strptime(sample_play_game_time, '%M:%S:%f')
    sample_play_visitor_score   = int(sample_play_info['preSnapVisitorScore'].iloc[0])
    sample_play_home_score      = int(sample_play_info['preSnapHomeScore'].iloc[0])
    sample_play_description     = sample_play_info['playDescription'].iloc[0]

    if sample_play_possession_team == sample_play_home_team:
        sample_play_offense_team  = sample_play_home_team
        sample_play_defense_team  = sample_play_away_team
        sample_play_offense_score = sample_play_home_score
        sample_play_defense_score = sample_play_visitor_score
        sample_play_offense_type  = 'home'
    else:
        sample_play_offense_team  = sample_play_away_team
        sample_play_defense_team  = sample_play_home_team
        sample_play_offense_score = sample_play_visitor_score
        sample_play_defense_score = sample_play_home_score
        sample_play_offense_type  = 'away'

    down_map = {1: '1st', 2: '2nd', 3: '3rd', 4: '4th'}
    sample_play_down_distance = (
        f'{down_map.get(sample_play_down, str(sample_play_down))} '
        f'and {sample_play_yards_to_go}'
    )

    time_qb_event = ''
    if frame_id >= ball_snapped_frame:
        frame_time = sample_frame.loc[sample_frame['team'] == 'football', 'time'].iloc[0]
        time_diff  = (
            datetime.datetime.strptime(frame_time, '%Y-%m-%dT%H:%M:%S.%fZ') -
            datetime.datetime.strptime(start_time,  '%Y-%m-%dT%H:%M:%S.%fZ')
        ).total_seconds()
        time_diff  = round(time_diff, 2)

        if frame_id >= qb_event_frame:
            qb_event_time = (
                sample_play[sample_play['frameId'] == qb_event_frame]
                .loc[sample_play['team'] == 'football', 'time'].iloc[0]
            )
            qb_event_diff = round((
                datetime.datetime.strptime(qb_event_time, '%Y-%m-%dT%H:%M:%S.%fZ') -
                datetime.datetime.strptime(start_time,    '%Y-%m-%dT%H:%M:%S.%fZ')
            ).total_seconds(), 2)
            time_qb_event = str(qb_event_diff)
    else:
        time_diff = 0

    sample_play_game_time -= datetime.timedelta(seconds=int(time_diff))
    sample_play_game_time_str = sample_play_game_time.strftime('%M:%S')

    ax.add_patch(field)
    ax.add_patch(endzone1)
    ax.add_patch(endzone2)
    ax.set_xlim(0, field_length * scale)
    ax.set_ylim(0, field_width  * scale)
    ax.set_xticks([])
    ax.set_yticks([])

    x_adjust = 5 * scale

    for i in range(10, field_length - 9, 5):
        ax.axvline(x=i * scale, linestyle='--', color='white', linewidth=1 * scale)
        if i in range(20, 101, 10):
            ax.text((i + x_adjust) * scale, 0,
                    str(min(i - 10, 110 - i)),
                    color='white', fontsize=24 * scale, ha='center', va='bottom')
            ax.text((i + x_adjust) * scale, field_width * 0.9 * scale,
                    str(min(i - 10, 110 - i)),
                    color='white', fontsize=24 * scale, ha='center', va='bottom')

    if sample_frame_dir == 'left':
        left_endzone_team  = sample_play_offense_team
        right_endzone_team = sample_play_defense_team
        scoreboard_x       = (field_length - 10) * scale
        direction          = -1
        line_of_scrimmage  = scale * (int(sample_play_info['absoluteYardlineNumber'].iloc[0]) + 20)
    else:
        right_endzone_team = sample_play_offense_team
        left_endzone_team  = sample_play_defense_team
        scoreboard_x       = 0
        direction          = 1
        line_of_scrimmage  = scale * (100 - int(sample_play_info['absoluteYardlineNumber'].iloc[0]))

    scoreboard_text = (
        f'\n    {sample_play_away_team} vs {sample_play_home_team} \n'
        f'    {sample_play_visitor_score} - {sample_play_home_score}\n'
        f'    {sample_play_down_distance} \n'
        f'    Q{sample_play_quarter}: {sample_play_game_time_str}\n\n'
        f'    Time of Play: \n    {time_diff}s\n'
        f'    Time of QB Event \n    (pass thrown or sack):\n    {time_qb_event}s\n    '
    )
    ax.text(scoreboard_x, field_width * scale, scoreboard_text,
            color='black', fontsize=6 * scale, ha='left', va='top',
            bbox=dict(facecolor='white', alpha=0.8))

    ax.text(5 * scale, field_width * 0.5 * scale, left_endzone_team,
            color='black', fontsize=24 * scale, ha='center', va='center', rotation=90)
    ax.text((field_length - 5) * scale, field_width * 0.5 * scale, right_endzone_team,
            color='black', fontsize=24 * scale, ha='center', va='center', rotation=-90)

    ax.axvline(x=line_of_scrimmage, color='black', linewidth=2 * scale)
    first_down_line = line_of_scrimmage + (sample_play_yards_to_go * direction)
    ax.axvline(x=first_down_line, color='yellow', linewidth=2 * scale)

    # ── Build coverage lookup: nflId → (cluster, label) ──────────────────────
    coverage_lookup = {}
    if coverage_df is not None and not coverage_df.empty:
        for _, row in coverage_df.iterrows():
            cluster = int(row['cluster'])
            label   = row.get('coverage', str(cluster))   # 'man'/'zone' or '0'/'1'
            coverage_lookup[int(row['nflId'])] = (cluster, label)

    for _, entry in sample_frame.iterrows():
        x_pos        = entry['x']       * scale
        y_pos        = entry['y']       * scale
        orientation  = entry['o']
        jersey_number = entry['jerseyNumber']
        route        = entry['route']
        nfl_id       = entry['nflId']

        if not pd.isna(jersey_number):
            is_offense = (entry['team'] == sample_play_offense_type)

            if is_offense:
                circle_color = 'white'
                text_color   = 'black'
                if frame_id < qb_event_frame and not pd.isna(route):
                    ax.text(x_pos + (x_adjust * -1 * direction), y_pos, route,
                            color='red', fontsize=8 * scale, ha='center', va='center',
                            bbox=dict(facecolor='white', alpha=0.8))
            else:
                # Colour by coverage cluster when available
                if nfl_id in coverage_lookup:
                    cluster, label = coverage_lookup[nfl_id]
                    circle_color = MAN_COLOR if cluster == 0 else ZONE_COLOR
                else:
                    circle_color = 'black'
                text_color = 'white'

            player = patches.Circle(
                (x_pos, y_pos), radius=2 * scale,
                color=circle_color, ec='black', lw=1, zorder=3
            )
            ax.add_patch(player)

            ax.arrow(
                x_pos, y_pos,
                4 * scale * np.cos(np.radians(90 - orientation)),
                4 * scale * np.sin(np.radians(90 - orientation)),
                head_width=1 * scale, head_length=1 * scale,
                fc=circle_color, ec=circle_color
            )

            ax.text(x_pos, y_pos, str(int(jersey_number)),
                    color=text_color, fontsize=8 * scale, ha='center', va='center')

            # Coverage label above defender circle
            if not is_offense and nfl_id in coverage_lookup:
                cluster, label = coverage_lookup[nfl_id]
                color  = MAN_COLOR if cluster == 0 else ZONE_COLOR
                ax.text(x_pos, y_pos + 3.2 * scale, str(label).upper(),
                        color=color, fontsize=6 * scale,
                        ha='center', va='bottom', fontweight='bold')

        else:
            football = patches.Ellipse(
                (x_pos, y_pos), width=2 * scale, height=1 * scale,
                color='brown', angle=orientation - 90, lw=1, zorder=3
            )
            ax.add_patch(football)

    # Legend when coverage data is present
    if coverage_lookup:
        ax.plot([], [], 'o', color=MAN_COLOR,  markersize=8 * scale, label='Cluster 0')
        ax.plot([], [], 'o', color=ZONE_COLOR, markersize=8 * scale, label='Cluster 1')
        ax.legend(loc='lower right', fontsize=6 * scale, framealpha=0.8)

    ax.set_title(sample_play_description, wrap=True)
    fig.tight_layout()
    return copy.deepcopy(canvas)
