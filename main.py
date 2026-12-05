#!/usr/bin/env python3
"""Roblox breakout radar: rank the undervisited games most likely to pass
100,000 visits within the next 30 days.

Method (fitted offline on the 12 public practice snapshots):
a ridge logistic ranker over per-game signals.  Each game is reduced to
a robust recent level, a Theil-Sen log-slope over its real history, a
30-day projection, platform drift, favorites share and session length,
plus special handling for fresh launches.  Picks must clear a
drift-dependent probability bar; a week where fewer than two games clear
it answers with an empty list.

Input: one JSON snapshot {"snapshot_date": ..., "games": [...]} per case,
read from MAKEFUN_INPUT_DIR/<id>.in (or /input/<id>.in, or stdin).
Output: {"ranked": [...]} with at most 10 eligible game ids, likeliest
first, written to MAKEFUN_OUTPUT_DIR/<id>.out (or /output/<id>.out,
or stdout).  Python 3.13, standard library only, deterministic.
"""

import json
import math
import os
import statistics
import sys

# --- fitted constants (ridge logistic, lambda = 0.5, fitted offline on the
# 12 public practice snapshots: 2,325 eligible games, 68 breakouts) ---
_MEANS = {
    "log_level": 4.54906,
    "slope": 0.002583,
    "log_proj_ratio": -2.419784,
    "fav": 0.052467,
    "sess": 13.89871,
    "log_dsr": 3.572775,
    "log_opening": 4.514862,
}
_STDS = {
    "log_level": 1.525803,
    "slope": 0.065345,
    "log_proj_ratio": 1.26681,
    "fav": 0.029847,
    "sess": 7.748136,
    "log_dsr": 1.581743,
    "log_opening": 1.602125,
}
# Feature order: log_level, slope, log_proj_ratio, fav, sess, log_dsr,
# log_opening, drift*5, launch (history <= 6 days), spiked, hot_launch
# (launch with opening day above 1,500 visits).
_WEIGHTS = [
    1.195361,   # log_level
    0.82724,    # slope
    0.752851,   # log_proj_ratio
    0.499166,   # fav
    0.310348,   # sess
    -0.167909,  # log_dsr
    0.155498,   # log_opening
    0.970682,   # drift*5
    0.673433,   # launch
    0.788484,   # spiked
    -1.665686,  # hot_launch
]
_BIAS = -6.976596

_THRESHOLD = 0.20   # base probability bar for a pick
_DRIFT_K = 1.0      # the bar rises as platform drift falls
_MIN_CLEAR = 2      # fewer than this many games over the bar -> empty list


def _median(xs):
    return statistics.median(xs)


def _theil_sen(xs):
    """Median pairwise slope of a sequence (robust trend per step)."""
    n = len(xs)
    if n < 2:
        return 0.0
    slopes = []
    for i in range(n):
        xi = xs[i]
        for j in range(i + 1, n):
            slopes.append((xs[j] - xi) / (j - i))
    return _median(slopes)


def _history(daily):
    """A game's real history: daily counts with the pre-release zeros
    stripped (a game released fewer than 14 days ago pads those days
    with 0, which must never enter a trend)."""
    i = 0
    while i < len(daily) and daily[i] == 0:
        i += 1
    if i < len(daily):
        return daily[i:]
    return daily[-1:]


def _features(game):
    """Per-game signals, all derived from the snapshot alone."""
    daily = game["daily_visits"]
    hist = _history(daily)
    n = len(hist)
    logs = [math.log(x + 1) for x in hist]

    # Robust recent level: median of the last three days.
    level = _median(hist[-3:]) if n >= 3 else _median(hist)

    # Trend over the real history.  A slope from only a few days is
    # noise, so shrink it toward zero in proportion to the history
    # length (full weight once the game has 8+ days behind it).
    shrink = min(1.0, max(0.0, (n - 1) / 7.0))
    slope = _theil_sen(logs) * shrink

    # Spike guard: extrapolate the first week's trend to the last day.
    # If the recent level is far above that trend the game is a
    # one-spike wonder: fall back to the pre-spike level and trend.
    first = logs[:7]
    early_slope = _theil_sen(first)
    base = _median(first)
    pred_level = math.exp(base + early_slope * ((n - 1) - 3)) - 1
    spiked = level > 2.5 * max(pred_level, 1.0) and pred_level > 0
    if spiked:
        level_eff = max(pred_level, 1.0)
        slope_eff = early_slope * shrink
    else:
        level_eff = max(level, 1.0)
        slope_eff = slope

    # 30-day projection: current visits plus the level compounded at
    # 65% of the trend, with the daily growth rate capped so a short
    # burst can never project to millions.
    growth = max(-0.02, min(0.10, 0.65 * slope_eff))
    if abs(growth) < 1e-9:
        extra = level_eff * 30.0
    else:
        extra = level_eff * (1.0 + growth) * (((1.0 + growth) ** 30 - 1.0) / growth)
    projected = max(game["visits"] + extra, game["visits"])

    opening = hist[0]
    return {
        "log_level": math.log(level_eff),
        "slope": slope_eff,
        "log_proj_ratio": math.log(max(projected, 1.0) / 100000.0),
        "fav": game["favorites"] / max(game["visits"], 1),
        "sess": game["avg_session_min"],
        "log_dsr": math.log(max(game["days_since_release"], 1)),
        "log_opening": math.log(max(opening, 1.0)),
        "launch": 1.0 if n <= 6 else 0.0,
        "spiked": 1.0 if spiked else 0.0,
        "hot_launch": 1.0 if (n <= 6 and opening > 1500) else 0.0,
    }


def _drift(games):
    """Platform drift: how the established games' (25k+ visits) median
    daily visits moved from the first week to the last week of the
    window.  Positive in viral weeks, flat in normal weeks, negative
    in quiet and dead weeks."""
    established = [g for g in games if g["visits"] >= 25000]
    if not established:
        return 0.0
    first = _median([_median(g["daily_visits"][:7]) for g in established])
    last = _median([_median(g["daily_visits"][-7:]) for g in established])
    if first <= 0:
        return 0.0
    return math.log(max(last, 1.0) / max(first, 1.0))


def _probability(feats, drift):
    x = [
        (feats["log_level"] - _MEANS["log_level"]) / _STDS["log_level"],
        (feats["slope"] - _MEANS["slope"]) / _STDS["slope"],
        (feats["log_proj_ratio"] - _MEANS["log_proj_ratio"]) / _STDS["log_proj_ratio"],
        (feats["fav"] - _MEANS["fav"]) / _STDS["fav"],
        (feats["sess"] - _MEANS["sess"]) / _STDS["sess"],
        (feats["log_dsr"] - _MEANS["log_dsr"]) / _STDS["log_dsr"],
        (feats["log_opening"] - _MEANS["log_opening"]) / _STDS["log_opening"],
        drift * 5.0,
        feats["launch"],
        feats["spiked"],
        feats["hot_launch"],
    ]
    z = _BIAS + sum(w * v for w, v in zip(_WEIGHTS, x))
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot.get("games", [])
    drift = _drift(games)
    scored = []
    for game in games:
        if game["visits"] >= 25000:
            continue
        feats = _features(game)
        scored.append((_probability(feats, drift), game["id"]))
    # Likeliest first; id breaks ties so the output is deterministic.
    scored.sort(key=lambda t: (-t[0], t[1]))

    bar = _THRESHOLD + _DRIFT_K * max(0.0, -drift)
    if drift > 0.2:
        cap = 10
    elif drift < 0.0:
        cap = 2
    else:
        cap = 6
    above = [(p, gid) for (p, gid) in scored if p >= bar]
    # A week where only one game clears the bar is a dead week wearing
    # a breakout's clothes: answer with an empty list.  (Skipped for
    # tiny snapshots, where a lone pick is the only possibility.)
    if len(scored) >= 10 and len(above) < _MIN_CLEAR:
        return []
    return [gid for (_, gid) in above[:cap]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    inputs = []
    if os.path.isdir(in_dir):
        inputs = sorted(
            os.path.join(in_dir, name)
            for name in os.listdir(in_dir)
            if name.endswith(".in")
        )
    if inputs:
        os.makedirs(out_dir, exist_ok=True)
        for path in inputs:
            # utf-8-sig: the spec accepts a leading byte-order mark.
            with open(path, "r", encoding="utf-8-sig") as fh:
                snapshot = json.load(fh)
            ranked = rank_snapshot(snapshot)
            stem = os.path.splitext(os.path.basename(path))[0]
            with open(
                os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8"
            ) as fh:
                fh.write(json.dumps({"ranked": ranked}) + "\n")
    else:
        # Fallback: snapshot on stdin, answer on stdout.
        raw = sys.stdin.buffer.read().decode("utf-8-sig")
        snapshot = json.loads(raw)
        sys.stdout.write(json.dumps({"ranked": rank_snapshot(snapshot)}) + "\n")


if __name__ == "__main__":
    main()
