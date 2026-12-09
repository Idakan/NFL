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
TIME_FMT = "%Y-%m-%dT%H:%M:%S.%fZ"

# Actual post-snap coverage window. The first two frames after the snap are
# omitted to reduce stance-release noise; no frames after pass_event are used.
COVERAGE_WINDOW_START_OFFSET = 2
COVERAGE_WINDOW_MAX_FRAMES = None
MIN_VALID_WINDOW_FRAMES = 6

# Defenders spending this share of the behavior window more than one yard into
# the offensive backfield are treated as probable rushers, not coverage rows.
MAX_BACKFIELD_YARDS = 1.0
MIN_BACKFIELD_SHARE_FOR_RUSHER = 0.40

# Weights used to select the best defender-receiver relationship per frame.
PAIR_WEIGHT_DISTANCE = 0.45
PAIR_WEIGHT_SPEED = 0.25
PAIR_WEIGHT_DIRECTION = 0.20
PAIR_WEIGHT_LAGGED_VELOCITY = 0.10
LAG_FRAMES = (1, 2, 3, 4, 5)



# Gaussian mixtures preserve an intermediate hybrid/ambiguous group rather than
# forcing every coverage defender into a binary man/zone assignment.
DEFAULT_COVERAGE_CLUSTERS = 3
DEFAULT_COVERAGE_N_INIT = 50
DEFAULT_COVERAGE_RANDOM_STATE = 42

# Numeric features only. Do not add player names, ids, positions, or receiver
# identities to this list because the scaler and clustering model need numbers.
COVERAGE_FEATURE_COLS = [
    "dominant_receiver_share",
    "receiver_assignment_entropy",
    "receiver_assignment_switch_rate",
    "assignment_cost_median",
    "assignment_margin_median",
    "distance_to_best_receiver_median",
    "speed_diff_to_best_receiver_median",
    "dir_diff_to_best_receiver_median",
    "best_lagged_velocity_error_median",
    "orient_to_best_receiver_diff_median",
    "orient_to_qb_diff_median",
    "dir_to_qb_diff_median",
    "o_front_mean",
    "dir_vs_orient_diff_median",
    "nearest_teammate_distance_median",
    "distance_to_best_receiver_var",
    "speed_diff_to_best_receiver_var",
    "dir_diff_to_best_receiver_var",
    "dir_vs_orient_diff_var",
]

# Useful for inspection and plotting but intentionally excluded from clustering.
COVERAGE_DEBUG_COLS = [
    "dominant_receiver_id",
    "dominant_receiver_name",
    "window_frame_count",
    "backfield_share",
    "min_depth_from_los",
    "coverage_role",
]

# Coverage visualization colors.
MAN_COLOR = "#1A6FBF"
ZONE_COLOR = "#E07B00"
HYBRID_COLOR = "#7A7A7A"
RUSH_COLOR = "#8B1E3F"
UNKNOWN_COLOR = "#555555"

COVERAGE_COLORS = {
    "man_like": MAN_COLOR,
    "zone_like": ZONE_COLOR,
    "hybrid_or_unknown": HYBRID_COLOR,
    "probable_rusher": RUSH_COLOR,
    "insufficient_tracking": UNKNOWN_COLOR,
    "not_coverage_candidate": UNKNOWN_COLOR,
}

COVERAGE_SHORT_LABELS = {
    "man_like": "MAN",
    "zone_like": "ZONE",
    "hybrid_or_unknown": "HYBRID",
    "probable_rusher": "RUSH",
    "insufficient_tracking": "UNKNOWN",
    "not_coverage_candidate": "UNKNOWN",
}
