# Full A2 heat run of the first comparison (record only)

The record of arm A2 (one small dense network shared by every grid point) on the heat field, with the `full`
configuration of the fixed protocol (design record:
[docs/design/2026-12-11-first-comparison.md](../../docs/design/2026-12-11-first-comparison.md)): 8 trials on seed 0,
the trial chosen by the rule of issue #57, then 5 seeds.

**This is not yet a result.** The record's own status says: not a result until the design record's validity conditions
are checked for this run. No value from it is reported here; that check is a separate issue (#81).

- `record.json`: written by `scripts/run_comparison.py --arm A2 --field heat --config full --state-dir state/a2-heat
  --jobs 2` on 2026-12-25 at 19:08 UTC. Errors are labelled "error against the 2x finer reference (numerical)".
- `run-log.txt`: the run's log: every start, stop and restart, and the checkpoints written in each trial and seed.

## Correction of the values received (#92)

The record's `counts.largest_edge_values_received` was 64 and is now 68. A2's input at a point is its 3 x 3
neighbourhood, so the largest region also receives the corner point of each of its four diagonal neighbours:
4 x 16 border values + 4 corner values (544 bytes at 8 bytes per value, not 512). The run counted the borders only.
Validity check V3 (#81) found it by counting the values two ways. The counts do not depend on training; nothing else
in the record changed. The record's `counts_corrected` entry says the same.

## Commits the run used

The run was stopped at the 2-hour limit of a background command (and once by a container restart) and continued each
time from its saved state (finished trials and seeds, and a checkpoint inside the training in progress, which continues
with the same result as an uninterrupted training: tests in `tests/test_protocol.py`).

| From (UTC) | Commit | What it ran | Code compared with 8c8aa6e |
|---|---|---|---|
| 2026-12-24 18:03 – 22:32 | 325bc2a, then 528f1b6 (branch of #69; tree identical to main 2c96877), then 2c96877 | no training kept: the training and validation fields were gathered and cached (at 528f1b6), then the processes were killed for lack of memory (#71) | the code that gathers the fields (`stokes/data.py`, `stokes/stencils.py`, `protocol.gather`) is identical |
| 2026-12-24 22:37 – 23:15 | 2fe00a5 (branch of #71) | trial 0, epochs 1–35 | identical (2fe00a5 differs from 8c8aa6e only in the design record) |
| 2026-12-24 23:15 – 2026-12-25 15:48 | **8c8aa6e** (main, merge of #72; tree dfb16fd, identical to branch commit 59ec054) | trials 0–7, seeds 0–3 in part | — |
| 2026-12-25 15:48 – 19:08 | **acdd8fd** (main, merge of #74; tree bb6e887) | end of seeds 2–3, seed 4, the record | identical: acdd8fd adds only the handoff files of #74 (`stokes/handoff.py`, `scripts/handoff_dyne.py`, `tests/test_handoff.py`, a changelog entry), which the run does not import |

## Re-evaluation with the fitted scales (#82, #84, #86)

The first version of this record (commit 156edae on this branch) had wrong test errors: the saved models carried unit
input and output scales instead of the fitted ones (issue #82; `raw()` reset the scales inside `pairs()`). Training, the
learning curves, the trial choice and the counts were right, because the training pairs were built with the fitted
scales. The fix is #83. This `record.json` replaces that version: each seed's saved network was evaluated again with the
record's own fitted `scales` by `scripts/reevaluate_seeds.py` (#84, made resumable in #86), which replaces only the
seeds' errors, `first_horizon_over_epsilon` and `summary`, and adds the `reevaluated` entry. The networks, curves,
trials and counts are unchanged.

| From (UTC) | Commit | What it ran |
|---|---|---|
| 2026-12-25 19:55 – 21:55 | f407ec6 (branch of #84; main b6eac37 after the merge, tree 299ee01 identical) | seeds 0–3 evaluated and their models saved with the fitted scales; stopped at the 2-hour limit before the errors were kept (#86) |
| 2026-12-25 21:56 – 23:54 | **4bf6aac** (branch of #86; main 69e7f8b after the squash merge, tree 18942c0 identical) | all 5 seeds evaluated, each result saved as it finished; the record |

The worktree was moved to main 69e7f8b while the second process ran, so `reevaluated.stokes_commit` reads 69e7f8b; the
process had loaded its code at 4bf6aac, whose tree is identical. Neither commit changes the evaluation code compared
with what the run used, apart from #83 (scales re-applied after the pairs are built), which is the fix.

The record's `machine.stokes_commit` is acdd8fd, the commit of the process that wrote it. Its
`wall_clock_seconds_for_reference_only` covers only that last process, not the whole run; the training took about
20.5 hours of wall-clock time, from the first trial checkpoint (2026-12-24 22:42 UTC) to the record, on 4 CPUs with 2 training processes.
The trained models are kept in the run's state directory (not committed); seed 0's network is committed for Dyne in
[../a2-heat-handoff/](../a2-heat-handoff/README.md).

Written by an AI assistant (Claude Code).
