"""Project-wide constants for NFL tracking and coverage analysis.

The legacy `WINDOWS`, `METRICS`, and `FEATURE_COLS` settings are retained for
older notebooks. The actual-coverage model should use `COVERAGE_FEATURE_COLS`:
it is intentionally post-snap only and contains numeric clustering inputs only.
"""

# Position groups used across data preparation and model functions.
OFFENSIVE_POSITIONS = {"QB", "WR", "TE", "RB", "FB"}
DEFENSIVE_POSITIONS = {
    "CB", "DB", "S", "SS", "FS", "LB", "ILB", "OLB", "MLB", "DE", "DT", "NT"
}

# Legacy multi-window feature configuration. Keep this only for code that still
# uses the original feature builder; do not use it for actual man/zone inference.
WINDOWS = {
    "before_snap": ("pre_snap", "ball_snap"),
    "before_pass": ("ball_snap", "pass_event"),
    "after_pass": ("pass_event", "end"),
}

METRICS = [
    "X_VAR", "Y_VAR", "SPEED_VAR", "ACCELERATION_VAR",
    "DIR_VS_ORIENT_DIFF_MEDIAN", "DIR_VS_ORIENT_DIFF_VAR",
    "DIST_OFF_MEDIAN", "DIST_OFF_VAR",
    "DIR_OFF_MEDIAN", "DIR_OFF_VAR",
    "ORIENT_OFF_MEDIAN", "ORIENT_OFF_VAR",
    "DIFF_X_MEDIAN", "DIFF_Y_MEDIAN", "DIFF_SPEED_MEDIAN",
    "DIFF_ACCELERATION_MEDIAN", "DIFF_X_VAR", "DIFF_Y_VAR",
    "DIFF_SPEED_VAR", "DIFF_ACCELERATION_VAR",
    "DIST_DEF_MEDIAN", "DIST_DEF_VAR", "RAT_MEDIAN", "RAT_VAR",
    "DIST_QB_MEDIAN", "DIST_QB_VAR", "DIST_QB_MEAN",
    "DIR_QB_MEDIAN", "DIR_QB_VAR", "ORIENT_QB_MEDIAN",
    "ORIENT_QB_VAR", "O_FRONT_MEDIAN", "O_FRONT_VAR",
]
FEATURE_COLS = [f"{metric}_{window}" for metric in METRICS for window in WINDOWS]

# Actual post-snap coverage model configuration.
# The window begins after the snap so stance-release noise is not treated as
# coverage behavior, and ends at the earlier of pass_event or the frame cap.
COVERAGE_WINDOW_START_OFFSET = 2
COVERAGE_WINDOW_MAX_FRAMES = 25
MIN_VALID_WINDOW_FRAMES = 6

# A defender spending this share of the window beyond the LOS is treated as a
# likely rusher and excluded from man/zone/hybrid clustering.
MAX_BACKFIELD_YARDS = 1.0
MIN_BACKFIELD_SHARE_FOR_RUSHER = 0.40

# Weights used to select the best defender-receiver relationship per frame.
PAIR_WEIGHT_DISTANCE = 0.45
PAIR_WEIGHT_SPEED = 0.25
PAIR_WEIGHT_DIRECTION = 0.20
PAIR_WEIGHT_LAGGED_VELOCITY = 0.10
LAG_FRAMES = (1, 2, 3, 4, 5)

# Default clustering settings. Three components preserve a hybrid/ambiguous
# group instead of forcing all defenders into a binary man-versus-zone split.
DEFAULT_COVERAGE_CLUSTERS = 3
DEFAULT_COVERAGE_N_INIT = 50
DEFAULT_COVERAGE_RANDOM_STATE = 42

# Numeric-only inputs for the actual-coverage model. Debug fields such as a
# dominant receiver's name or id must never be added to this list.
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
]

# Non-model columns retained for audit, visualization, and manual review.
COVERAGE_DEBUG_COLS = [
    "dominant_receiver_id",
    "dominant_receiver_name",
    "window_frame_count",
    "backfield_share",
    "min_depth_from_los",
    "coverage_role",
]

# Visualization constants.
HASH_DIST = 23.58
FIELD_LENGTH = 120
FIELD_WIDTH = 53.3
SCALE = 1
