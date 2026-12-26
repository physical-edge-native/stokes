# Full A2 heat run of the first comparison (record only)

The record of arm A2 (one small dense network shared by every grid point) on the heat field, with the `full`
configuration of the fixed protocol (design record:
[docs/design/2026-12-11-first-comparison.md](../../docs/design/2026-12-11-first-comparison.md)): 8 trials on seed 0,
the trial chosen by the rule of issue #57, then 5 seeds.

**Validity checks V1–V11 pass for this run** (issue #81): see `validity.json` and the section below. The record's own
status field still reads "not a result" because it was written before the checks; the test errors are reported, with
the other arms, in a separate results issue, not here.

- `record.json`: written by `scripts/run_comparison.py --arm A2 --field heat --config full --state-dir state/a2-heat
  --jobs 2` on 2026-12-25 at 19:08 UTC. Errors are labelled "error against the 2x finer reference (numerical)".
- `validity.json`: the report of the validity checks, written by `scripts/validity.py` (#81).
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

## Validity checks (#81)

`validity.json` holds the report of the design record's validity checks for this run, written by
`scripts/validity.py --record results/a2-heat-full/record.json --state-dir state/a2-heat --jobs 2 --v11-evidence ...`.
Its `checked_at_commit`, 66bcd3e (branch of #81), names the code that ran the checks; V5 took the seeds' errors
evaluated again by the earlier runs of the same checks at 44352ec and 1243880 (the same check code; 1243880 adds main's
#92 count fix, and 66bcd3e adds only V10's entry), saved one seed at a time in the state directory. The runs are in
`run-log.txt`.

| Check | Status | What was checked |
|---|---|---|
| V1 | pass | the classical step split into 16 x 16 regions equals the whole-grid step bit for bit, 500 steps on the 128 x 128 grid |
| V2 | pass | the reference converges at second order (observed order 1.99–2.00 at steps 16, 64 and 256; range 1.8–2.2) |
| V3 | pass | operations and values received by the largest region, counted two ways, agree (68 values per step after #92) |
| V4 | pass | each seed's model run on the whole grid equals the same model run region by region bit for bit |
| V5 | pass | each seed's test errors, evaluated again from its saved model, equal the record bit for bit |
| V6 | pass | 8 trials of 200 epochs; counted training operations reported per seed |
| V7, V8 | not applicable | A2 has no classical regions |
| V9 | pass | stokes's heat stencils equal Dyne's bit for bit (`scripts/v9.py` at the pinned Dyne commit) |
| V10 | not applicable | it counts arm A6's operations |
| V11 | pass | Dyne's split run of A2 equals its single-device run bit for bit, with the handoff files of the fitted scales (dyne#547, closing dyne#545, as reported by the coordinator; not re-run in stokes) |

### What the checks do not change: hypotheses H1c and H3a are refuted for A2

H1c and H3a (design record) say the largest edge region receives at most `4·s` values per step (64 for 16 x 16 regions).
A2's 3 x 3 input makes it receive 68: the 64 border values and the 4 diagonal corner values (#92). The model itself
fits Dyne's `mlp-core` reduced build (2029 parameters, 10 inputs, 1 output). By the coordinator's decision on #81 the
hypotheses stay as written and are reported refuted for A2 on the values received, with that reason. The same holds for
A3 (69 values: the 68 and one value of the small global model), and its record will carry the same correction.

### Finding: the assimilated state drifts from the sensor nudging

Investigating why the test errors stay above the design's `ε` at the longer horizons after the scale fix (#82) found
no code error. A2's one step from the true field is accurate. The errors grow from the assimilation instead: nudging
toward the sensor values puts sharp, local changes at the sensor points. The classical step smooths them out; A2,
trained only on smooth simulated fields, has not seen such fields and does not smooth them the same way, so the state
it carries drifts away from the truth over the assimilation window. This is a property of the protocol's combination
of a learned step with nudging, and it is recorded as part of the result, not corrected after seeing it.
