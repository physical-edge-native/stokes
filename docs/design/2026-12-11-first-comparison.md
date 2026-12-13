# First comparison: predicting heat and waves with one large model, a swarm of small models, and classical solvers

Date: 2026-12-11 (aligned with gal's shared definitions on 2026-12-12). Issue: [#15](https://github.com/physical-edge-native/stokes/issues/15). Written by an AI assistant
(Claude Code) in a scheduled run. **Status: draft design record.** The measures and pass conditions are fixed by the
maintainer when this record is merged; no result is reported before that, and none of them is changed after results
are seen. Values marked *working assumption* are the recommended options of the research note, used until the
maintainer fixes them.

Sources of the decisions: pena-meta
[`decisions/2026-12-11-dyne-as-partitioning-library.md`](https://github.com/physical-edge-native/pena-meta/blob/main/decisions/2026-12-11-dyne-as-partitioning-library.md)
(decision 5: effect studies in simulation now) and
[`decisions/2026-12-11-effect-studies-first-comparisons.md`](https://github.com/physical-edge-native/pena-meta/blob/main/decisions/2026-12-11-effect-studies-first-comparisons.md)
(one first comparison per model; gal defines the shared measures); the research note
[`../research/2026-12-02-state-of-the-field-and-first-comparison.md`](../research/2026-12-02-state-of-the-field-and-first-comparison.md)
(sections 5 to 8); answers on issue [#2](https://github.com/physical-edge-native/stokes/issues/2).

## 1. Questions and hypotheses

The hypotheses state what would be measured and in which direction a difference is *expected*; they are not claims.
Either outcome is a result, including where the split or classical arms do worse.

- **G1-P.** Does splitting the prediction into small per-region models that exchange values only with their
  neighbours, with a small global model above them, lower what one central computer (and its GPU) must carry, at the
  same prediction error?
  - *H1a*: the central-side operations per prediction of the swarm + small global model arm are lower than those of
    the one-large-model arm, at horizons where their errors do not differ (section 6).
  - *H1b*: the swarm without a global model loses accuracy against the large model beyond a horizon set by region size
    and the speed of the physics, earlier for waves than for heat; the small global model recovers part of that loss
    (research note, section 3.3, item 2).
  - *H1c*: the shared local model fits Dyne's microcontroller limits (reduced build of `mlp-core`), and the bytes each
    device sends per step stay within the order of what Dyne's devices exchange today.
- **G2-P.** Does a classical solver with a small learned correction need less training and a smaller model than an
  all-learned model, at the same prediction error?
  - *H2a*: the classical + correction arm reaches the error threshold with fewer training operations and fewer
    parameters than the all-learned arms.
  - *H2b*: for heat, a sizeable share of regions (those without sources) can be solved classically without exceeding
    the threshold; for waves, a smaller share.
- **GPU use saved by classical solving** (named in the 2026-12-11 decision): estimated from counts, not measured on a
  GPU, as the central-side operations removed when the classically solved regions leave the learned model, minus the
  classical solver's own operations.

## 2. Inputs, pinned

| Input | Where | Commit | Note |
|---|---|---|---|
| 2D heat solver | dyne `crates/heat2d-actor` | `7c90731bef4b48d770d628150747b7d961483281` (2026-12-13; was `22e3f0f` until #23) | explicit, 5-point stencil, `r ≤ 1/4`; fixed, zero-gradient and interface faces; host may set a value (`dyne_set`) and nudge toward an observation (`dyne_observe`). Source terms since dyne#320 (`dyne_source_add`; `+ dt·q`) |
| 2D wave solver | dyne `crates/wave2d-actor` | same | explicit, Courant number `≤ 1/√2`; fixed, zero-gradient and absorbing faces. Source terms since dyne#320 (`+ dt²·q`, half of it on the first step); **no entry point to set a value or nudge** (read for #23) |
| Model limits | dyne `crates/mlp-core` | same | reduced build: 2048 parameters, 256 input and output values; 256 values per layer; 16 layers |
| Error bound for mixed regions | dyne issue 197 | same | used by check V8 |

Because, at the first pin, neither solver took a source term and the wave solver cannot be nudged, stokes keeps a small
reference implementation of the same stencils in its own code (section 8, question 1, answered by the coordinator on
#15). Since the pin moved past dyne#320 (#23), Dyne's source terms exist; extending V9 to them and aligning stokes's
sources with Dyne's is a separate issue:

- **V9 passes before any result**: stokes's stencils equal Dyne's `heat2d-actor` and `wave2d-actor` bit for bit, at the
  pinned dyne commit, in CI, on runs without sources and (since #25) on runs with Dyne's sources, stokes's stencils
  being fed Dyne's own source density.
- **Sources follow Dyne's** (`field_source::Source`, dyne#320, since #25): constant velocity, one active interval per
  source, half of `dt²·q` on the first wave step. stokes's data compute the source density with NumPy's `exp` and `sin`
  in Dyne's order of operations; V9 reports how many values differ from Dyne's `libm` (in its first run on
  2026-12-13, about 9 % of values, by at most about 4e-16 relative, i.e. the last bits). Results therefore say "Dyne's
  stencils and source model, computed in stokes", not "Dyne's solvers".
- **Nudging of the wave field is stokes's addition**: Dyne's wave solver has no entry point to set or nudge a value.

## 3. Arms

| Arm | Question | Description |
|---|---|---|
| A1 one large model | G1-P, G2-P | one network over the whole grid, all sensors as input |
| A2 swarm | G1-P | one small model **shared by all regions** (main arm; #2, coordinator, 2026-12-07), neighbours only |
| A2v swarm, per-region models | G1-P | variant: one model per region, the same total training budget, size reported per device and in total; dropped first if the budget runs short |
| A3 swarm + small global model | G1-P | A2 plus a small global model that receives a coarse summary of every region and returns a correction |
| A4 swarm with classical regions | G2-P | A2 with some regions solved by finite differences (no correction); chosen by both rules of research note metric 4 |
| A5 classical + learned correction | G2-P | finite differences on every region plus a small learned correction (#2, coordinator, 2026-12-03) |
| C whole-and-split control | G1-P | one message-passing model run on one machine and split over regions (#2, coordinator, 2026-12-08) |
| R reference | all | finite differences on the whole grid; a numerical reference, not a competitor |

## 4. Measures

As defined in the research note, section 5, aligned on 2026-12-12 with gal's shared definitions for the effect studies
(gal pull request [#18](https://github.com/physical-edge-native/gal/pull/18); the maintainer's decisions on its three
questions were relayed by the coordinating agent in that pull request on 2026-12-12; section 7 below):

1. numerical error against horizon (and estimation error in runs with sensor noise), normalised by the field's
   variation about its mean, with the horizon at which it first exceeds `ε`; PDEBench's normalised RMSE alongside;
2. **inference computation and memory per prediction step in three columns** (gal): total / the part that stays
   central (the one large model of A1, or the small global model of A3; empty for A2, A4 and A5) / the **largest edge
   region**, found by measurement, not by role. Multiply-adds are counted two ways (from the model's shapes, and by a
   counter in the forward pass) and must agree. A roofline bound for stated devices is given for the central column;
   GPU use is only this bound, never a GPU measurement;
3. the largest edge region's model against `mlp-core`'s limits (does it fit a microcontroller such as the ESP32);
4. the share of regions where a classical solver keeps the error under `ε`; **classical regions count inference only**
   (gal: they need no training), their own operations included in measure 2;
5. bytes exchanged per step, in total and for the largest edge region, reported next to measure 2;
6. **training on two axes** (gal): every learned arm records its learning curve against data (**epochs** over the same
   training trajectories) and against computation (training multiply-adds, counted two ways and checked to agree).
   Both are read at an **equal-data point** and an **equal-computation point** fixed below before measuring; if the two
   readings disagree, that is reported as a result. For G2-P this replaces "training operations needed to reach `ε`"
   as the main reading; the operations to reach `ε` are reported alongside;
7. **delay of one prediction step in simulation steps**, counted exactly (gal); a time in milliseconds only as a marked
   upper-bound estimate. Wall-clock time is recorded for reference only and is not used for conclusions.

*Working assumptions* (to be fixed by the maintainer at merge): horizons `k ∈ {1, 4, 16, 64, 256}` reference steps;
`ε = 0.05` (5 % of the field's variation); fixed horizon for G2-P `k = 64`; equal-data point 100 epochs; equal-computation
point the training multiply-adds that arm A1 uses in 100 epochs; reference devices and their peak rate and bandwidth
chosen from published specifications in the issue that implements the counter, and proposed to the maintainer there.

## 5. Set-up

As in the research note, section 6.1, with the maintainer's decision that sources are given (#2). *Working
assumptions*: grids 128² and 256², regions 16² and 32²; 1000/100/100 trajectories of 2000 steps; sensors one per 8² or
16² points on a jittered lattice, without noise and with 1 % noise; heat at `r = 0.2`, waves at Courant number 0.5;
**five training seeds per arm** (gal's minimum for "differ"); **the same number of hyperparameter trials for every
learned arm** (gal; working assumption: 8 trials, on the validation set); no single training budget, but the two
reading points of measure 6; parameters reported, not equalised; a CI version on a 32² grid.

## 6. Pass conditions

As in the research note, section 7, with gal's rule for "differ": validity checks V1–V8 must all pass before any
result is reported, and:

- **Differ** (gal, replacing the research note's "same prediction error by the spread over three seeds"): two arms
  differ on a measure only when each is run with at least five seeds and their per-seed ranges (minimum to maximum) do
  not overlap; otherwise the result is "no difference shown". No statistical test decides it; a mean and standard error
  may be reported as extra information.
- **G1-P** is answered as the ratio of the central column (measure 2) of A3 (and A2) to that of A1 at the largest horizon
  where they do not differ in error, with the largest edge region's computation, memory and bytes that the split needs
  instead; or as the horizon from which they differ, if they do.
- **G2-P** is answered at the equal-data and the equal-computation points (measure 6): whether A5 (and A4) differ from
  the all-learned arms in error and in parameters, with the share of classical regions; and the training operations to
  reach `ε`, alongside.
- Every configuration run is reported, strong and weak results alike.

Addition for this record: **V9** — stokes's reference implementation (section 2) equals Dyne's heat and wave
components bit for bit on source-free runs with the same grid, faces and steps, at the pinned commit, in CI. It passes
before any result is reported. (Implemented in #17.)

## 7. Alignment with gal

Aligned on 2026-12-12 with gal's shared definitions (gal pull request #18) as relayed in that pull request: the rule for
"differ", training on two axes read at pre-stated points, equal hyperparameter trials, inference in three columns,
classical regions counting inference only, and delay in steps. This session read them on the pull request's page; if
the merged version of gal's record differs, this record follows the merged version in its own pull request. Where this
record is more specific (horizons, `ε`, reading points, number of trials), it fixes its own details, as gal's record
allows.

## 8. Open questions

1. **Sources and assimilation with Dyne's solvers** — *answered by the coordinator on 2026-12-11 (#15): option (a)*,
   with V9 as a pass condition before any result, sources and nudging named as stokes's additions, and source terms
   (and set and nudge for waves) proposed to dyne without waiting for them (section 2). Option (c), two code paths in
   one comparison, was rejected because the arms would then differ in more than the architecture. Options considered:
   (a) a reference implementation in stokes checked against Dyne; (b) wait for additions to dyne; (c) heat through
   Dyne with host-side sources, waves by (a).
2. **The working assumptions above** (`ε`, horizons, grid and data sizes, noise): the maintainer's to fix at merge.

## 9. Limits (simulation only)

Recorded as limits, not measured: delay on real hardware and radios; real energy of devices; ease of use. GPU use is a
count with a roofline bound, not a GPU measurement. Results hold for the two 2D fields and the set-up above only.

## 10. Order of work

1. This record (draft); question 1 is answered.
2. Small issues, each with tests: the reference implementation and V9; data generation; the counters for measures 2, 3
   and 5 with V3; the arms one by one, smallest first, with the CI version.
3. Runs and results only after this record is merged; target end of January 2027.
