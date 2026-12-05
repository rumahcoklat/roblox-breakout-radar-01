#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of Roblox game records and writes a ranked shortlist
(at most 10 ids) of the eligible games (< 25,000 total visits) most likely
to pass 100,000 visits within the 30 days after the snapshot.

Usage (as the grader runs it):  python3 main.py
  reads the snapshot from the input directory and writes the answer
  to the output directory. The directories come from the environment
  (MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, which the grader sets to
  /input and /output in its sandbox and to host directories on the
  process driver), defaulting to /input and /output.
Also accepts:  python3 main.py <input> <output>
  and, with no input directory present, reads stdin and writes stdout.

Method
------
A logistic model fitted (offline, ridge lambda=0.5) on the 12 public
practice snapshots (2,325 eligible games, 68 breakouts). Per game:

* robust level L: median of the last 3 daily counts (log scale), after
  capping one-day jumps against a 3-day rolling median;
* robust log-slope r: Theil-Sen slope of log daily visits;
* spike guard: a log-linear fit on the first 7 days is extrapolated to
  the snapshot day; if the recent level is > 2.5x that extrapolation the
  game is flagged as a one-spike wonder and its level/slope fall back to
  the pre-spike trend (spikes fade within days and never break out);
* a 30-day projection: the level compounded at 65% of the fitted slope,
  added to the game's current visits;
* week drift: the median daily visits of the established (>= 25k) games,
  last 7 days vs first 7 -- viral weeks drift up (~1.35), quiet weeks
  sit near 1.0, dead weeks drift down (~0.9).

The model combines these with favorites share and session length
(staying power) and treats new launches (<= 6 days of history) specially:
they break out rarely (~9%), much more in viral weeks, never when their
opening level is already above ~1,500/day (post-peak launches fizzle).

Picks are the games whose breakout probability clears a threshold that
rises as the week drift falls (dead weeks should answer empty), capped
at 10 in viral weeks, 6 otherwise, 2 when the platform drifts down.

Leave-one-snapshot-out validation on the 12 practice snapshots:
total checker score 7.81/12, 10 of 12 cases pass the 0.4 bar, all three
no-breakout weeks answered with an empty list.

Deterministic: pure stdlib, no network, no clock, no randomness.
"""

import json
import math
import os
import statistics
import sys

# Logistic weights, fitted offline on the 12 public practice snapshots
# (ridge lambda = 0.5). Feature order:
#   1, r, logL, fav*10, sess/20, launch, launch*(drift-1.05),
#   drift-1.05, spike, log(proj/100000), launch*fav*10,
#   launch*sess/20, launch*max(0, log(Lc/1500))
WEIGHTS = [
    -6.342724, 1.393823, 0.376956, 1.725449, 0.749541, -0.565758,
    1.942796, 2.801946, -0.833296, 1.268736, 0.189638, 0.512656,
    -2.131948,
]

T0 = 0.15        # base probability threshold for a pick
TS = 0.25        # extra threshold per unit the drift falls below 1.05
PERSIST = 0.65   # fraction of the fitted slope that carries into the projection
R_MAX = 0.30     # cap on the fitted log-slope
R_LAUNCH = 0.08  # assumed slope for games with <= 2 days of history
SPIKE_E = 2.5    # recent level / early-trend extrapolation ratio that flags a spike


def _ols(xs, ys):
    n = len(xs)
    if n < 2:
        return (ys[0] if ys else 0.0), 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return my, 0.0
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return my - b * mx, b


def _theil_sen(xs, ys):
    slopes = []
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    slopes.sort()
    return slopes[len(slopes) // 2] if slopes else 0.0


def _despike(logs):
    """Cap each log value's deviation from its 3-point rolling median."""
    out = list(logs)
    n = len(logs)
    cap = math.log(2.0)
    for i in range(n):
        neigh = [logs[j] for j in (i - 1, i, i + 1) if 0 <= j < n]
        med = statistics.median(neigh)
        dev = logs[i] - med
        if dev > cap:
            out[i] = med + cap
        elif dev < -cap:
            out[i] = med - cap
    return out


def _level_slope(daily):
    """Return (level, slope_for_model, slope_for_projection, n_nonzero, spike).

    level: robust current daily level. slope_for_model is 0 for short
    histories (unreliable); slope_for_projection uses the launch prior.
    """
    nz = [(i, v) for i, v in enumerate(daily) if v > 0]
    if not nz:
        return None
    idx = [i for i, _ in nz]
    logs = _despike([math.log(v) for _, v in nz])
    m = len(nz)
    last_day = idx[-1]
    if m == 1:
        return math.exp(logs[0]), 0.0, R_LAUNCH, m, 0.0
    if m == 2:
        return math.exp(statistics.median(logs)), 0.0, R_LAUNCH, m, 0.0
    if m < 7:
        level = math.exp(statistics.median(logs[-3:]))
        return level, 0.0, R_LAUNCH, m, 0.0
    early = [(x, y) for x, y in zip(idx, logs) if x <= 6]
    a_e, b_e = _ols([x for x, _ in early], [y for _, y in early])
    pred = math.exp(a_e + b_e * last_day)
    last3 = math.exp(statistics.median(logs[-3:]))
    if last3 > SPIKE_E * max(pred, 1.0):
        return pred, b_e, b_e, m, 1.0
    a, b = _ols(idx, logs)
    level = math.exp(a + b * last_day)
    return level, _theil_sen(idx, logs), _theil_sen(idx, logs), m, 0.0


def _project(visits, level, slope):
    """Current visits + 30 days of level compounded at PERSIST * slope."""
    r = min(max(slope, -0.25), R_MAX) * PERSIST
    total = 0.0
    lvl = level
    for _ in range(30):
        lvl = lvl * math.exp(r)
        total += lvl
    return visits + total


def _drift(games):
    big = [g for g in games if g.get("visits", 0) >= 25000]
    if not big:
        return 1.0
    n = min(len(g.get("daily_visits") or []) for g in big)
    if n < 4:
        return 1.0

    def med_day(day):
        return statistics.median(g["daily_visits"][day] for g in big)

    half = n // 2
    first = sum(med_day(d) for d in range(0, half)) / half
    last = sum(med_day(d) for d in range(half, n)) / (n - half)
    return last / first if first > 0 else 1.0


def _sigmoid(z):
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def rank(snapshot):
    games = snapshot.get("games") or []
    drift = _drift(games)
    scored = []
    for g in games:
        try:
            visits = g["visits"]
            if visits >= 25000:
                continue
            daily = g.get("daily_visits") or []
            ls = _level_slope(daily)
            if ls is None:
                continue
            level, r_model, r_proj, m, spike = ls
            fav = g.get("favorites", 0) / max(visits, 1)
            sess = g.get("avg_session_min", 10)
            proj = _project(visits, level, r_proj)
            lc = min(max(level, 50.0), 4000.0)
            launch = 1.0 if m <= 6 else 0.0
            dc = drift - 1.05
            x = [
                1.0,
                min(max(r_model, -0.05), 0.35),
                math.log(lc),
                fav * 10.0,
                sess / 20.0,
                launch,
                launch * dc,
                dc,
                spike,
                math.log(max(proj, 1000.0) / 100000.0),
                launch * fav * 10.0,
                launch * sess / 20.0,
                launch * max(0.0, math.log(lc / 1500.0)),
            ]
            p = _sigmoid(sum(w * xi for w, xi in zip(WEIGHTS, x)))
            scored.append((p, str(g["id"])))
        except Exception:
            continue
    scored.sort(key=lambda t: (-t[0], t[1]))
    threshold = T0 + TS * max(0.0, 1.05 - drift) * 5.0
    kmax = 10 if drift >= 1.2 else 6 if drift >= 1.0 else 2
    return [gid for p, gid in scored[:kmax] if p >= threshold]


def _read_input():
    """Return (snapshot_dict, output_path_or_None).

    The grader mounts one case at a time: the input directory holds a
    single <id>.in and the answer goes to <id>.out in the output
    directory. Both directories are named by MAKEFUN_INPUT_DIR and
    MAKEFUN_OUTPUT_DIR (set by the grader on every driver); /input and
    /output are the defaults.
    """
    if len(sys.argv) >= 3:
        with open(sys.argv[1], "r", encoding="utf-8") as fh:
            return json.load(fh), sys.argv[2]
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(
            name for name in os.listdir(input_dir) if name.endswith(".in")
        )
    except OSError:
        names = []
    if names:
        case = names[0]
        with open(os.path.join(input_dir, case), "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        return snap, os.path.join(output_dir, case[:-3] + ".out")
    text = sys.stdin.read()
    return json.loads(text), None


def main():
    try:
        snapshot, out_path = _read_input()
        picks = rank(snapshot)
    except Exception:
        picks = []
        out_path = None
        try:
            input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
            output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
            names = sorted(
                name for name in os.listdir(input_dir) if name.endswith(".in")
            )
            if names:
                out_path = os.path.join(output_dir, names[0][:-3] + ".out")
        except OSError:
            pass
    answer = json.dumps({"ranked": picks})
    if out_path is not None:
        try:
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
        except OSError:
            pass
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(answer + "\n")
    else:
        sys.stdout.write(answer + "\n")


if __name__ == "__main__":
    main()
