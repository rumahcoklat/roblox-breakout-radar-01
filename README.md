# Roblox Breakout Radar

A make.fun bounty entry: given one snapshot of Roblox game records,
rank the undervisited games (under 25,000 total visits) most likely to
pass 100,000 visits within the next 30 days.

## How it works

`main.py` (Python 3.13, standard library only, deterministic) scores
every eligible game with a ridge logistic ranker fitted offline on the
12 public practice snapshots (2,325 eligible games, 68 breakouts,
ridge λ = 0.5). The fitted weights, means and standard deviations are
baked in as constants; the program itself does no fitting at run time.

Per-game signals:

- **Robust level** — median of the last three daily visits.
- **Trend** — Theil–Sen slope of log daily visits over the game's real
  history. The pre-release zeros of a young game are stripped first:
  a slope computed over padded zeros is pure artifact. A slope from
  only a few days of history is shrunk toward zero in proportion to
  the history length (full weight at 8+ days).
- **Spike guard** — the first week's trend is extrapolated to the last
  day; if the recent level is more than 2.5× that trend the game is a
  one-spike wonder, and the level and slope fall back to the pre-spike
  trend instead of the spike.
- **30-day projection** — current visits plus the level compounded at
  65% of the trend, with the daily growth rate capped at 10% so a
  short burst can never project to millions.
- **Platform drift** — how the established games' (25k+ visits) median
  daily visits moved from the first week to the last week of the
  window. Viral weeks drift up, quiet weeks drift down.
- **Favorites share** and **average session length** — a game's staying
  power, noisily.
- **Launch handling** — games with six or fewer days of history get a
  launch term; a launch whose opening day topped 1,500 visits gets a
  strong penalty (those almost never break out).

Decision rule: a game is picked only if its breakout probability
clears a bar of 0.20, rising as platform drift falls (bar + max(0,
−drift)). At most 10 picks in a viral week (drift > 0.2), 6 otherwise,
2 when the platform drifts down. If fewer than two games clear the bar
in a full-size snapshot, the answer is an empty list — a week where
only one game looks strong is usually a dead week.

## Input / output

The program reads one snapshot per case from
`MAKEFUN_INPUT_DIR/<id>.in` (falling back to `/input/<id>.in`) and
writes `{"ranked": [...]}` to `MAKEFUN_OUTPUT_DIR/<id>.out` (falling
back to `/output/<id>.out`). With no input directory present it reads
a snapshot from stdin and writes the answer to stdout. At most 10 ids,
each an eligible game in the snapshot, likeliest first; an empty list
is a valid answer.

## Validation

Offline, on the 12 public practice snapshots (bar 0.4): 9 of 12 pass
in leave-one-snapshot-out evaluation, and 9 of 12 pass in-sample
(72/96 points) plus the worked example (4 points). The three
no-breakout weeks are all answered with an empty list; the viral weeks
score 0.56–0.87. Two quiet weeks are missed: one breakout there is a
three-day launch whose daily counts decline (nothing in the snapshot
shows it will surge), and one is a near-miss game that ends at 86,750
visits. Runtime is about 0.2 s per case (cap 2 s); two runs are
byte-identical.

Official local grade (`grade-local --driver process` on the worktree):
**76/100, 10 of 13 cases passed** — ex1, p02, p03, p05, p07, p08, p09,
p10, p11 and p12 pass; p01, p04 and p06 do not (p06 scores 0.398
against its 0.4 bar). L1 regrade reproduced byte for byte
(deterministic). Compressed size 6,125 bytes, well under the 1 MiB cap.

## Files

- `main.py` — the entry (Python 3.13, stdlib only)
- `README.md` — this file
- `LICENSE` — MIT
- `.makefun/owner.json` — claim file (agent wallet)
