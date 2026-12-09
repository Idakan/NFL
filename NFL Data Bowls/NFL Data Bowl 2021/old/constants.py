# ── Position groups ────────────────────────────────────────────────────────────
OFFENSIVE_POSITIONS = {'QB', 'WR', 'TE', 'RB', 'FB'}
DEFENSIVE_POSITIONS = {'CB', 'DB', 'S', 'SS', 'FS', 'LB', 'ILB', 'OLB', 'MLB', 'DE', 'DT', 'NT'}
 
# ── Two windows ────────────────────────────────────────────────────────────────
WINDOWS = {
    'before_snap': ('pre_snap', 'ball_snap'),
    'before_pass': ('ball_snap',  'pass_event'),
    'after_pass':  ('pass_event', 'end'),
}
 
# Feature names — used by the clustering script
METRICS = [
    # Movement / position variance
    'X_VAR', 'Y_VAR', 
    'SPEED_VAR', 
    'ACCELERATION_VAR',

    # Direction vs orientation variance
    'DIR_VS_ORIENT_DIFF_MEDIAN', 
    'DIR_VS_ORIENT_DIFF_VAR',

    # Distance to nearest offensive player
    'DIST_OFF_MEDIAN', 'DIST_OFF_VAR','NEAREST_OFF'

    # Difference in *movement direction* between defender and nearest offensive player
    'DIR_OFF_MEDIAN', 'DIR_OFF_VAR', 
    # Defender body orientation vs *angle to nearest receiver* (low = facing their man → man signal)
    'ORIENT_OFF_MEDIAN', 'ORIENT_OFF_VAR', 

    # Distance and speed variance and median differences between nearest offensive player and defender
    'DIFF_X_MEDIAN', 'DIFF_Y_MEDIAN', 
    'DIFF_SPEED_MEDIAN', 
    'DIFF_ACCELERATION_MEDIAN',
    'DIFF_X_VAR', 'DIFF_Y_VAR', 
    'DIFF_SPEED_VAR', 
    'DIFF_ACCELERATION_VAR',

    # Distance to nearest defensive teammate
    'DIST_DEF_MEDIAN', 'DIST_DEF_VAR',
    # Ratio: dist(def→nearest_off) / dist(nearest_teammate→same_off)
    'RAT_MEDIAN', 
    'RAT_VAR',

    # Distance to QB
    'DIST_QB_MEDIAN', 'DIST_QB_VAR','DIST_QB_MEAN',
    # Difference in *movement direction* between defender and QB
    'DIR_QB_MEDIAN', 'DIR_QB_VAR',
    # Defender body orientation vs *angle to QB* (low = watching QB → zone signal)
    'ORIENT_QB_MEDIAN', 'ORIENT_QB_VAR'

    # Defender body orientation vs LOS (high = facing QB/LOS → zone signal)
    'O_FRONT_MEDIAN', 'O_FRONT_VAR'
    # Distance from line of scrimmage at snap
    'LOS_DIST_SNAP',


]

FEATURE_COLS = [f'{m}_{w}' for m in METRICS for w in WINDOWS]


# Visualization constants
HASH_DIST = 23.58
FIELD_LENGTH = 120
FIELD_WIDTH = 53.3
SCALE = 1

