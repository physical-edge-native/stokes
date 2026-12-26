# Full A1 heat run of the first comparison (record only)

The record of arm A1 (one global dense network that sees every sensor and predicts the whole field) on the heat field,
with the `full` configuration of the fixed protocol (design record:
[docs/design/2026-12-11-first-comparison.md](../../docs/design/2026-12-11-first-comparison.md)): a search over the
hidden widths 32, 64, 128 and 256 with 8 trials each on seed 0, the width and trial chosen by the rule of issue #57,
then 5 seeds.

**This is not yet a result.** The record's own status says: not a result until the design record's validity conditions
are checked for this run. No value from it is reported here; that check is issue #81.

- `record.json`: written by `scripts/run_comparison.py --arm A1 --field heat --config full --state-dir state/a1-heat
  --jobs 3` on 2026-12-26 at 00:38 UTC. Errors are labelled "error against the 2x finer reference (numerical)".
- `run-log.txt`: the run's log: every start, stop and restart, notes, and the checkpoints written in each trial,
  width check and seed.

The training and validation fields were not gathered again: they were linked from the A2 heat run's state directory,
because the call that gathers them is the same (same configuration, split, sample and number of time levels).

## Order of events

As it happened, not as planned: the run was started with 3 training processes, and its memory use (about 11 GB of
15 GB) was measured after it had started, not before. The rule was to drop to 2 processes if the widest trials came
near the memory limit; they did not, so the run kept 3 processes throughout. The log was missing a line for the
second stop at the 2-hour limit (about 23:10 UTC); a note at its end says so.

## Commits the run used

The run was stopped at the 2-hour limit of a background command twice. Each time it continued from its saved state:
finished trials, width checks and seeds, and a checkpoint inside the training in progress, which continues with the
same result as an uninterrupted training (tests in `tests/test_protocol.py`).

| From (UTC) | Commit | What it ran | Code compared with 52dd1e4 |
|---|---|---|---|
| 2026-12-25 19:10 – 21:10 | **52dd1e4** (main, merge of #76; tree 6ea9338) | the trials and width checks of widths 32, 64 and 128 | — |
| 2026-12-25 21:10 – 23:10 | **b6eac37** (main, merge of #85; tree 299ee01, identical to branch commit f407ec6) | the trials and width check of width 256, seeds 0–2 | the run code differs only by one line of #83, which applies the fitted scales again after the pairs are built; A1's `raw()` does not change the scales, so the line changes nothing for A1. #78 changes only the handoff wording; #85 adds the re-evaluation, which the run does not use |
| 2026-12-25 23:11 – 2026-12-26 00:38 | **69e7f8b** (main, squash of #87; tree 18942c0, identical to branch commit 4bf6aac) | seeds 3 and 4, the record | as for b6eac37; #87 changes only the re-evaluation |

The record's `machine.stokes_commit` is 69e7f8b, the commit of the process that wrote it. Its
`wall_clock_seconds_for_reference_only` covers only that last process. The whole run took about 5.5 hours of
wall-clock time on 4 CPUs.

Each of the 5 saved models carries the record's fitted input and output scales (checked when this record was
committed), so the bug of issue #82 did not touch A1.

Written by an AI assistant (Claude Code).
