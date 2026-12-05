# Undervisited Radar: Rank the Next Roblox Breakout

A make.fun bounty entry. The program reads one snapshot of Roblox game
records and writes a ranked shortlist (at most 10 game ids) of the
eligible games (under 25,000 total visits) most likely to pass 100,000
visits within the 30 days after the snapshot.

## Run

As the grader runs it (Python 3.13, stdlib only):

```
python3 main.py
```

It reads `/input/<id>.in` and writes `/output/<id>.out`
(`{"ranked": [...]}`). It also accepts `python3 main.py <input> <output>`,
and reads stdin / writes stdout when no `/input` is present.

## Method

A logistic model fitted offline on the 12 public practice snapshots
(2,325 eligible games, 68 breakouts). Per game it uses:

- a robust current daily level (median of the last 3 daily counts,
  after capping one-day jumps against a 3-day rolling median);
- a robust log-slope of daily visits (Theil-Sen);
- a spike guard: a log-linear fit on the first 7 days is extrapolated
  to the snapshot day; if the recent level is > 2.5x that extrapolation
  the game is flagged as a one-spike wonder and its level/slope fall
  back to the pre-spike trend (spikes fade within days and never
  break out);
- a 30-day projection: the level compounded at 65% of the fitted
  slope, added to the game's current visits;
- the week's platform drift (median daily visits of the established
  games, last 7 days vs first 7): viral weeks drift up (~1.35), quiet
  weeks sit near 1.0, dead weeks drift down (~0.9);
- favorites share and session length as staying-power signals;
- new launches (<= 6 days of history) handled specially: they break
  out rarely (~9%), much more in viral weeks, and never when their
  opening level is already above ~1,500/day (post-peak launches fizzle).

Picks are the games whose breakout probability clears a threshold that
rises as the week drift falls (dead weeks should answer with an empty
list), capped at 10 in viral weeks, 6 otherwise, 2 when the platform
drifts down.

## Validation

Leave-one-snapshot-out on the 12 practice snapshots: total checker
score 7.81/12, 10 of 12 cases pass the 0.4 bar, and all three
no-breakout weeks are answered with an empty list. On the full dev set
the entry scores 8.98/13 (11 of 13 pass; the two misses are the
2-breakout quiet weeks). Runtime is ~0.2 s per case (cap: 2 s) and the
output is byte-identical across runs (deterministic, no network, no
clock, no randomness).
