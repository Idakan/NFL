"""Coverage-label helpers for tracking-play visualizations.

Use these helpers with `draw_play` after fitting the actual-coverage model. They
standardize the model output to one row per defender and provide a concise label
showing the defender's behavioral classification and dominant receiver match.
"""

from constants import *
from libraries import *

COVERAGE_COLORS = {
    "man_like": "#1A6FBF",
    "zone_like": "#E07B00",
    "hybrid_or_unknown": "#7A7A7A",
    "probable_rusher": "#8B1E3F",
    "insufficient_tracking": "#555555",
    "not_coverage_candidate": "#555555",
}

COVERAGE_SHORT_LABELS = {
    "man_like": "MAN",
    "zone_like": "ZONE",
    "hybrid_or_unknown": "HYBRID",
    "probable_rusher": "RUSH",
    "insufficient_tracking": "UNKNOWN",
    "not_coverage_candidate": "UNKNOWN",
}


def build_coverage_lookup(coverage_df):
    """Build an nflId-keyed lookup for one play's coverage results.

    Expected columns:
        nflId, coverage, dominant_receiver_name

    Optional columns:
        cluster_confidence, coverage_role

    The returned dictionary is designed for use inside a frame-by-frame plotting
    loop. If duplicate defender rows exist, the row with the highest available
    cluster confidence is retained.
    """
    if coverage_df is None or coverage_df.empty or "nflId" not in coverage_df:
        return {}

    rows = coverage_df.copy()
    if "cluster_confidence" in rows:
        rows = rows.sort_values("cluster_confidence", ascending=False)
    rows = rows.drop_duplicates("nflId", keep="first")

    lookup = {}
    for _, row in rows.iterrows():
        nfl_id = row["nflId"]
        if pd.isna(nfl_id):
            continue

        coverage = row.get("coverage", None)
        role = row.get("coverage_role", None)
        target = row.get("dominant_receiver_name", None)
        confidence = row.get("cluster_confidence", np.nan)

        # A rusher should remain visually identifiable even if a downstream
        # result table has no explicit coverage label for non-candidates.
        if pd.isna(coverage) or coverage is None:
            coverage = role if role is not None else "not_coverage_candidate"

        if pd.isna(target):
            target = None

        lookup[int(nfl_id)] = {
            "coverage": str(coverage),
            "target": str(target) if target else None,
            "confidence": confidence,
        }

    return lookup


def coverage_annotation(coverage_info, show_confidence=False):
    """Return a compact two-line annotation for a defender marker.

    Examples:
        MAN\nvs J.Jones
        ZONE\nvs A.Hooper
        HYBRID
        RUSH
    """
    if not coverage_info:
        return None

    coverage = coverage_info.get("coverage", "not_coverage_candidate")
    label = COVERAGE_SHORT_LABELS.get(coverage, str(coverage).upper())
    target = coverage_info.get("target")

    if target and coverage in {"man_like", "zone_like", "hybrid_or_unknown"}:
        label = f"{label}\nvs {target}"

    confidence = coverage_info.get("confidence", np.nan)
    if show_confidence and pd.notna(confidence):
        label = f"{label}\n{confidence:.0%}"

    return label


def coverage_color(coverage_info, default="#0000FF"):
    """Return the marker color for a coverage lookup entry."""
    if not coverage_info:
        return default
    return COVERAGE_COLORS.get(coverage_info.get("coverage"), default)
