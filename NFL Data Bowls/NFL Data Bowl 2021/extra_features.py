"""Extra defender-play features for coverage modeling.

Adds receiver-relative geometry, body mechanics, dynamics and end-of-window state,
receiver crowding, play context, and pre-snap motion response.

The motion_* features use pre-snap frames and intentionally break the
no-pre-snap rule. They are NaN on plays without detected motion
(motion_present == 0), so evaluate them on motion plays only.

Receiver-relative features use each defender's dominant receiver
(dominant_receiver_id) from the existing feature table.

Usage:
    import extra_features as ef
    extra = ef.build_extra_features(tracking_info_df, fdf)
    ctx = ef.add_play_context(fdf)
"""
import numpy as np
import pandas as pd
import coverage_model_functions as cmf

SKILL_POSITIONS = {"WR", "TE", "RB", "FB", "HB"}
PRESNAP_FRAMES = 25
MIN_MOTION_LATERAL_TRAVEL = 3.0
MOTION_SPEED_MIN = 1.0
NEAR_RECEIVER_YARDS = 5.0
DT = 0.1
KEYS = ["gameId", "playId", "nflId"]


def _min_frames():
    return getattr(cmf, "MIN_VALID_WINDOW_FRAMES", 6)


def _slope(frames, values):
    f = np.asarray(frames, dtype=float)
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(f) & np.isfinite(v)
    if ok.sum() < 4 or np.ptp(f[ok]) == 0:
        return np.nan
    return float(np.polyfit(f[ok], v[ok], 1)[0])


def _corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return np.nan
    a, b = a[ok], b[ok]
    if a.std() < 1e-6 or b.std() < 1e-6:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _hip_turn_time(gap):
    g = np.asarray(gap, dtype=float)
    wide = g > 90
    if not wide.any():
        return 0.0
    first = int(np.argmax(wide))
    turned = np.where((np.arange(len(g)) > first) & (g < 45))[0]
    if turned.size == 0:
        return 1.0
    return float(turned[0] / max(len(g) - 1, 1))


def _defender_window_features(window, defender_id, dominant_id, receiver_ids, sgn):
    d = (
        window.loc[window["nflId"].eq(defender_id), ["frameId", "x", "y", "s", "a", "dir", "o"]]
        .sort_values("frameId")
        .reset_index(drop=True)
    )
    if len(d) < _min_frames():
        return {}

    d["u"] = sgn * d["x"]
    gap = pd.Series(cmf._angle_diff(d["dir"], d["o"]), index=d.index)
    du = d["u"].diff() / DT
    dv = d["y"].diff() / DT

    out = {
        "def_speed_mean": d["s"].mean(),
        "def_speed_var": d["s"].var(ddof=1),
        "def_speed_max": d["s"].max(),
        "def_accel_mean": d["a"].mean(),
        "def_accel_abs_mean": d["a"].abs().mean(),
        "down_vel_mean": du.mean(),
        "lat_vel_abs_mean": dv.abs().mean(),
        "depth_gain": d["u"].iloc[-1] - d["u"].iloc[0],
        "backpedal_share": float((gap > 120).mean()),
        "hip_turn_time_norm": _hip_turn_time(gap),
    }

    has_dom = dominant_id is not None and not pd.isna(dominant_id)

    if has_dom:
        rec = window.loc[
            window["nflId"].eq(dominant_id), ["frameId", "x", "y", "s", "dir"]
        ].rename(columns={"x": "x_o", "y": "y_o", "s": "s_o", "dir": "dir_o"})
        pair = (
            d.rename(columns={"x": "x_d", "y": "y_d", "s": "s_d", "dir": "dir_d"})
            .merge(rec, on="frameId", how="inner")
            .sort_values("frameId")
            .reset_index(drop=True)
        )
        if len(pair) >= _min_frames():
            u_o = sgn * pair["x_o"]
            sep_down = pair["u"] - u_o
            sep_lat = pair["y_d"] - pair["y_o"]
            dist = np.hypot(pair["x_d"] - pair["x_o"], pair["y_d"] - pair["y_o"])
            frames = pair["frameId"]

            out.update({
                "downfield_sep_median": sep_down.median(),
                "downfield_sep_slope": _slope(frames, sep_down),
                "lateral_sep_abs_median": sep_lat.abs().median(),
                "leverage_share": float(max((sep_lat > 0).mean(), (sep_lat < 0).mean())),
                "cushion_slope": _slope(frames, dist),
                "dist_change": dist.tail(3).median() - dist.head(3).median(),
                "dist_end": dist.tail(3).median(),
                "speed_diff_end": (pair["s_d"] - pair["s_o"]).abs().tail(3).median(),
                "dir_diff_end": float(np.median(
                    cmf._angle_diff(pair["dir_d"].tail(3), pair["dir_o"].tail(3)))),
                "lat_mirror_corr": _corr(pair["y_d"].diff(), pair["y_o"].diff()),
                "down_mirror_corr": _corr(pair["u"].diff(), u_o.diff()),
                "rec_speed_mean": pair["s_o"].mean(),
                "rec_depth_gain": u_o.iloc[-1] - u_o.iloc[0],
                "rec_lat_travel": pair["y_o"].diff().abs().sum(),
            })

            lag = cmf._lag_features(
                pair.assign(receiverId=dominant_id)[
                    ["frameId", "receiverId", "s_o", "dir_o", "s_d", "dir_d"]]
            )
            if lag is not None and not lag.empty:
                out["best_follow_lag"] = float(lag["best_follow_lag"].iloc[0])

    allr = window.loc[
        window["nflId"].isin(receiver_ids) & window["position"].ne("QB"),
        ["frameId", "nflId", "x", "y"],
    ]
    if not allr.empty:
        m = d[["frameId", "x", "y"]].merge(allr, on="frameId", suffixes=("_d", "_r"))
        m["dist"] = np.hypot(m["x_d"] - m["x_r"], m["y_d"] - m["y_r"])
        m = m.sort_values(["frameId", "dist"]).reset_index(drop=True)
        m["rk"] = m.groupby("frameId").cumcount()
        n1 = m.loc[m["rk"].eq(0)].set_index("frameId")
        n2 = m.loc[m["rk"].eq(1)].set_index("frameId")
        crowd = m.assign(near=m["dist"].le(NEAR_RECEIVER_YARDS)).groupby("frameId")["near"].sum()
        out["crowd_count_mean"] = float(crowd.mean())
        if not n2.empty:
            second = n2["dist"].reindex(n1.index)
            out["second_nearest_dist_median"] = float(second.median())
            out["nearest_second_ratio_median"] = float(
                (n1["dist"] / second.replace(0, np.nan)).median())
        if has_dom and len(n1) >= 4:
            is_dom = n1["nflId"].eq(dominant_id).astype(float).to_numpy()
            half = len(is_dom) // 2
            early, late = is_dom[:half].mean(), is_dom[half:].mean()
            out.update({
                "nearest_is_dom_early": float(early),
                "nearest_is_dom_late": float(late),
                "nearest_is_dom_shift": float(late - early),
            })

    return out


def _find_motion_player(play_df, snap_frame):
    pre = play_df.loc[
        play_df["frameId"].between(snap_frame - PRESNAP_FRAMES, snap_frame)
        & play_df["nflId"].notna()
    ]
    skill = pre.loc[pre["position"].isin(SKILL_POSITIONS)]
    best = None
    for pid, g in skill.groupby("nflId"):
        g = g.sort_values("frameId")
        if len(g) < 10:
            continue
        travel = float(g["y"].diff().abs().sum())
        top_speed = float(g["s"].max())
        if (travel >= MIN_MOTION_LATERAL_TRAVEL and top_speed >= MOTION_SPEED_MIN
                and (best is None or travel > best[1])):
            best = (pid, travel)
    if best is None:
        return None
    pid, travel = best
    g = skill.loc[skill["nflId"].eq(pid)].sort_values("frameId")
    moving = g.loc[g["s"].ge(MOTION_SPEED_MIN), "frameId"]
    if moving.size < 6:
        return None
    return {"motion_id": pid, "f0": int(moving.min()), "f1": int(moving.max()),
            "travel": travel, "snap": snap_frame}


def _nearest_defender_at_snap(play_df, motion, defender_ids):
    snap = play_df.loc[play_df["frameId"].eq(motion["snap"])]
    m = snap.loc[snap["nflId"].eq(motion["motion_id"]), ["x", "y"]]
    d = snap.loc[snap["nflId"].isin(defender_ids), ["nflId", "x", "y"]]
    if m.empty or d.empty:
        return None
    dist = np.hypot(d["x"] - m["x"].iloc[0], d["y"] - m["y"].iloc[0])
    return d.loc[dist.idxmin(), "nflId"]


def _motion_defender_features(play_df, motion, defender_id):
    seg = play_df.loc[play_df["frameId"].between(motion["f0"], motion["f1"])]
    dd = seg.loc[seg["nflId"].eq(defender_id), ["frameId", "x", "y"]]
    mm = seg.loc[seg["nflId"].eq(motion["motion_id"]), ["frameId", "x", "y"]]
    p = dd.merge(mm, on="frameId", suffixes=("_d", "_m")).sort_values("frameId")
    if len(p) < 6:
        return {}
    dist = np.hypot(p["x_d"] - p["x_m"], p["y_d"] - p["y_m"])
    d_lat = float(p["y_d"].diff().abs().sum())
    return {
        "motion_follow_corr": _corr(p["y_d"].diff(), p["y_m"].diff()),
        "motion_dist_change": float(dist.iloc[-1] - dist.iloc[0]),
        "motion_def_lat_travel": d_lat,
        "motion_travel_ratio": d_lat / max(motion["travel"], 1e-6),
        "motion_dist_end": float(dist.iloc[-1]),
    }


def build_extra_features(tracking_df, feature_df, verbose=True,
                         start_offset=None, max_frames=None):
    """One row per coverage-candidate defender-play with the extra features."""
    start_offset = cmf.COVERAGE_WINDOW_START_OFFSET if start_offset is None else start_offset
    max_frames = cmf.COVERAGE_WINDOW_MAX_FRAMES if max_frames is None else max_frames

    cand = feature_df.loc[
        feature_df["coverage_role"].eq("coverage_candidate"),
        KEYS + ["dominant_receiver_id"],
    ]
    cand_map = {k: v for k, v in cand.groupby(["gameId", "playId"])}
    grouped = tracking_df.groupby(["gameId", "playId"], sort=False)

    rows = []
    for i, (key, play_df) in enumerate(grouped):
        if key not in cand_map:
            continue
        if verbose and i % 100 == 0:
            print(f"{i:,}/{grouped.ngroups:,} plays processed...")

        window, meta = cmf._coverage_window(
            play_df, start_offset=start_offset, max_frames=max_frames)
        if window is None:
            continue

        players = play_df.loc[play_df["team"].ne("football") & play_df["nflId"].notna()]
        receiver_ids = set(
            players.loc[players["position"].isin(cmf.OFFENSIVE_POSITIONS), "nflId"])
        sgn = 1.0 if str(window["playDirection"].iloc[0]) == "right" else -1.0

        defenders = cand_map[key]
        motion = _find_motion_player(play_df, meta["snap_frame"])
        nearest_def = None
        if motion is not None:
            nearest_def = _nearest_defender_at_snap(
                play_df, motion, set(defenders["nflId"]))

        for r in defenders.itertuples(index=False):
            row = {"gameId": key[0], "playId": key[1], "nflId": r.nflId}
            row.update(_defender_window_features(
                window, r.nflId, r.dominant_receiver_id, receiver_ids, sgn))
            row["motion_present"] = float(motion is not None)
            if motion is not None:
                row.update(_motion_defender_features(play_df, motion, r.nflId))
                row["motion_nearest_at_snap"] = float(
                    nearest_def is not None and r.nflId == nearest_def)
            rows.append(row)

    return pd.DataFrame(rows)


def add_play_context(feature_df,
                     cols=("dominant_receiver_share",
                           "distance_to_best_receiver_median",
                           "best_lagged_velocity_error_median")):
    """Leave-one-out teammate means and receiver-sharing flags per play."""
    d = feature_df.loc[feature_df["coverage_role"].eq("coverage_candidate")].copy()
    g = d.groupby(["gameId", "playId"])
    n = g["nflId"].transform("size")
    out = d[KEYS].copy()
    for c in cols:
        total = g[c].transform("sum")
        out[f"ctx_loo_{c}"] = (total - d[c]) / (n - 1).replace(0, np.nan)
    dup = d.groupby(["gameId", "playId", "dominant_receiver_id"])["nflId"].transform("size")
    out["ctx_shares_receiver"] = (dup > 1).astype(float)
    out["ctx_unique_dom_frac"] = g["dominant_receiver_id"].transform("nunique") / n
    return out
