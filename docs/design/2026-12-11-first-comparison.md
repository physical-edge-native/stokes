# First comparison: predicting heat and waves with one large model, a swarm of small models, and classical solvers

Date: 2026-12-11 (aligned with gal's shared definitions on 2026-12-12, and with gal's merged record on 2026-12-14). Issue: [#15](https://github.com/physical-edge-native/stokes/issues/15). Written by an AI assistant
(Claude Code) in a scheduled run. **Status: design record; measures, thresholds and pass conditions fixed by the coordinator on
2026-12-14** (issue #29, under pena-meta `decisions/2026-12-13-coordinator-decides-except-spending.md`), before any
measurement (one later change, written before its runs: section 1a, 2027-01-01). None of them is changed after results are seen; a later change needs its own decision and a re-run of
everything it affects.

Sources of the decisions: pena-meta
[`decisions/2026-12-11-dyne-as-partitioning-library.md`](https://github.com/physical-edge-native/pena-meta/blob/main/decisions/2026-12-11-dyne-as-partitioning-library.md)
(decision 5: effect studies in simulation now) and
[`decisions/2026-12-11-effect-studies-first-comparisons.md`](https://github.com/physical-edge-native/pena-meta/blob/main/decisions/2026-12-11-effect-studies-first-comparisons.md)
(one first comparison per model; gal defines the shared measures); the research note
[`../research/2026-12-02-state-of-the-field-and-first-comparison.md`](../research/2026-12-02-state-of-the-field-and-first-comparison.md)
(sections 5 to 8); answers on issue [#2](https://github.com/physical-edge-native/stokes/issues/2).

## 1. Questions and hypotheses

Each hypothesis is a measurable statement with a threshold and the outcome that refutes it (gal's shared definitions,
section 3). The thresholds were **fixed by the coordinator on 2026-12-14** (issue #29, under pena-meta
`decisions/2026-12-13-coordinator-decides-except-spending.md`), before any measurement; they are not changed after a
result is seen, and a later change needs its own decision and a re-run of everything it affects. Either outcome is a result,
reported with the same weight, including where the split or classical arms do worse. "Differ" is the rule of
section 6 (at least five seeds, per-seed ranges not overlapping).

- **G1-P.** Does splitting the prediction into small per-region models that exchange values only with their
  neighbours, with a small global model above them, lower what one central computer (and its GPU) must carry, at the
  same prediction error?
  - *H1a*: at every horizon up to `k = 64` where the numerical errors of A3 and A1 do not differ, A3's central
    column of measure C (multiply-adds per prediction step) is at most **1/10** of A1's.
    - *Refuted if* at any horizon up to 64 where A3 and A1 do not differ, A3's central multiply-adds exceed 1/10 of
      A1's, or if A3's error is larger than A1's (they differ) already at `k = 1`.
  - *H1b*: A2's error differs from (is larger than) A1's from some horizon `k* ≤ 64` on, with `k*` smaller for waves
    than for heat, and A3's error does not differ from A1's at `k*` (research note, section 3.3, item 2).
    - *Refuted if* A2 does not differ from A1 at any horizon up to 256, or `k*` is not smaller for waves than for heat,
      or A3 differs from A1 at `k*`.
  - *H1c*: the model of A2's and A3's largest edge region fits the reduced build of Dyne's `mlp-core` (at most 2048
    parameters, 256 input and output values), and that region receives at most **4·s** values per step (one border
    point wide; `s` the region side).
    - *Refuted if* the trained model of the largest edge region exceeds 2048 parameters or 256 input or output values,
      or that region receives more than `4·s` values in a step.
- **G2-P.** Does a classical solver with a small learned correction need less training and a smaller model than an
  all-learned model, at the same prediction error?
  - *H2a*: at the equal-data and at the equal-computation reading points (section 4, measure 6), A5's error at
    `k = 64` does not differ from, or is below, A1's and A2's, with at most **1/4** of their parameters.
    - *Refuted if*, at either reading point, A5's error at `k = 64` is larger than A1's or A2's (they differ), or A5
      has more than 1/4 of their parameters.
  - *H2b*: with the scenario rule of measure 4 (regions holding no source), at least **50 %** of regions for heat and
    at most that share for waves keep `e_num(64) ≤ ε` when solved classically.
    - *Refuted if* fewer than 50 % of heat regions keep `e_num(64) ≤ ε`, or the share for waves is larger than for
      heat.
  - *H2c* (added on 2027-01-01, #96, section 1a): at `k = 64`, A4g's error does not differ from A3's, under each of
    A4's two rules for the classical regions. The share of classical regions is reported next to it.
    - *Refuted if*, under either rule, A4g's error at `k = 64` is larger than A3's (they differ).
    - Reported beside it, with no pass condition: A4g against A4 under the same rule (what the global model changes
      when some regions are classical).
- **G2 (dyne's research question, pena-meta `decisions/2026-12-18-dyne-structure-and-placement-goals.md`, section 2).**
  On small computers spread through a space, do models that exchange values only with their physical neighbours fit
  better than a transformer that sees everything? Compared: the graph network (A2, and A3 as its variant with one
  central summary), the transformer (A6) and the classical solver (A4, A5, R). Fixed by the coordinator on 2026-12-19
  (#47, [comment](https://github.com/physical-edge-native/stokes/issues/47#issuecomment-7836092131)). **Which architecture is better is not a pass condition; there is no claim of beating a
  transformer.**
  - *H3a*: A2's model on the largest edge region fits `mlp-core`'s reduced build (2048 parameters, 256 inputs and
    outputs) and receives at most `4·s` values per step; A6, split one token per device, needs more values per device
    and step than A2 (every device receives every other token's keys and values in every layer).
    - *Refuted if* A2 exceeds those limits, or A6 split one token per device needs no more values per device than A2.
  - *H3b*: at each horizon up to 64, whether A2's error against the 2× finer reference differs from A6's (gal's rule).
    Reported both ways; no direction is a pass condition. The result is the horizon from which they differ, if any.
  - *H3c*: A6 placed on one central computer has a central column of measure C at least **10×** A2's largest edge
    region per step.
    - *Refuted if* the ratio is below 10.
  - *H3d* (dyne's part): A2's trained model, exported to Dyne's model file (`.dynm`), run split over Dyne's devices on a
    CPU, equals Dyne's single-device run bit for bit.
    - *Refuted if* any value differs. Dyne's run against stokes's NumPy run is compared with a tolerance fixed in this
      record before the run (section 6), because the two order operations differently.
- **GPU use saved by classical solving** (named in the 2026-12-11 decision): estimated from counts (measure G of gal's
  definitions; a bound, never a GPU measurement), as the central-side operations removed when the classically solved
  regions leave the learned model, minus the classical solver's own operations. Reported, no threshold.

## 1a. Change of 2027-01-01: arm A4g, and how A3 and A4g are named

*Written on 2027-01-01, before any A4g run* (#96). Decided by the coordinator on 2027-01-01 (level 1, inside this
comparison), after pena-meta's decision of the same day defined a Structure-Native Model
(`decisions/2027-01-01-structure-native-model.md`, pena-meta pull request 84).

- **Reason.** The definition has four conditions:
  1. each model on one device;
  2. division by structure;
  3. exchange with neighbours only;
  4. exactly one global model.

  It names three compositions: all neural networks; some small models replaced by physics solvers; all physics
  solvers. A3 was the only arm with a global model, so only the first composition was covered. A4g covers the second.
  The third (A5 with a global model) is run only on waves, and only if time is left. If it is not run, it is reported
  as not covered.
- **Arm.** A4g is A3's trained swarm and global model, unchanged, evaluated with A4's classical regions. The regions
  are chosen by rule (a) and by rule (b) of measure 4 (A4ga, A4gb), with the same threshold.
  - A classical region is solved by finite differences and takes no correction: a classical region has no input for
    one, as in A4.
  - It still sends its region means to the global model, so the global model receives the same summary from every
    region.
  - Nothing is trained again, so the training sample, trials and seeds are A3's.
- **Hypothesis.** H2c (section 1).
- **Runs affected.** A4g only. No run already made changes, and nothing already fixed changes for the other arms.
- **Wording.** A3 and A4g are reported as "small models with a global model (the form of a Structure-Native Model), on
  simulated devices with fixed neighbours". The reservations below are given beside every result of theirs.
  - Condition 1: the regions are simulated devices, and their traffic is counted, not sent.
  - Condition 2: the regions are equal squares, with every device assumed the same.
  - Condition 3: neighbours are fixed and are never worked out again after a device fails, moves, joins or leaves.

  They are not called Structure-Native Models without that sentence. A2, A4 and A5 have no global model: they are
  *distributed* models, not Structure-Native ones. A1 and A6 are central. R is the classical reference.

## 2. Inputs, pinned

| Input | Where | Commit | Note |
|---|---|---|---|
| 2D heat solver | dyne `crates/heat2d-actor` | `7c90731bef4b48d770d628150747b7d961483281` (2026-12-13; was `22e3f0f` until #23) | explicit, 5-point stencil, `r ≤ 1/4`; fixed, zero-gradient and interface faces; host may set a value (`dyne_set`) and nudge toward an observation (`dyne_observe`). Source terms since dyne#320 (`dyne_source_add`; `+ dt·q`) |
| 2D wave solver | dyne `crates/wave2d-actor` | same | explicit, Courant number `≤ 1/√2`; fixed, zero-gradient and absorbing faces. Source terms since dyne#320 (`+ dt²·q`, half of it on the first step); **no entry point to set a value or nudge** (read for #23) |
| Model limits | dyne `crates/mlp-core` | same | reduced build: 2048 parameters, 256 input and output values; 256 values per layer; 16 layers |
| Error bound for mixed regions | dyne issue 197 | same | used by check V8 |
| Shared definitions | gal `docs/design/2026-12-11-effect-study-definitions.md` | `c994f01` (merged 2026-12-13, gal#18) | sections 1 to 5 are followed; differences are stated in section 7 |
| Machine | stated with every result | — | processor, threads, operating system, Python, NumPy and Rust versions (gal 1.7) |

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
| A4g swarm with classical regions + small global model | G2-P | A3 with the regions chosen by A4's two rules solved by finite differences; A3's global model unchanged. Added on 2027-01-01 (#96, section 1a) |
| A5 classical + learned correction | G2-P | finite differences on every region plus a small learned correction (#2, coordinator, 2026-12-03) |
| A6 transformer | G2 | a transformer over **region tokens**: one token per 16² region (64 tokens on 128²), each embedding its region's field(s) and source density; 2 layers of full self-attention, so every token sees the whole field in each layer; a linear map back to the region's points. Region tokens, not point tokens: point tokens would need about 16,384² attention values per layer, outside the CPU protocol (#47). Width by a rule fixed in advance: the smallest of {16, 32, 64, 128} whose best trial (one seed) reaches `e_num(64) ≤ ε`, then 5 seeds (as A1) |
| C whole-and-split control | G1-P | one message-passing model run on one machine and split over regions (#2, coordinator, 2026-12-08) |
| R reference | all | finite differences on the whole grid; a numerical reference, not a competitor |

## 4. Measures

As defined in the research note, section 5, aligned on 2026-12-12 with gal's shared definitions for the effect studies
(gal pull request [#18](https://github.com/physical-edge-native/gal/pull/18); the maintainer's decisions on its three
questions were relayed by the coordinating agent in that pull request on 2026-12-12; section 7 below):

1. numerical error against horizon, **against the 2× finer reference** (#45, below), and estimation error in runs
   with sensor noise, normalised by the field's
   variation about its mean, with the horizon at which it first exceeds `ε`; PDEBench's normalised RMSE alongside;
2. **inference computation and memory per prediction step in three columns** (gal): total / the part that stays
   central (the one large model of A1, or the small global model of A3; empty for A2, A4 and A5) / the **largest edge
   region**, found by measurement, not by role. Multiply-adds are counted two ways (from the model's shapes, and by a
   counter in the forward pass) and must agree. A roofline bound for stated devices is given for the central column;
   GPU use is only this bound, never a GPU measurement;
3. the largest edge region's model against `mlp-core`'s limits (does it fit a microcontroller such as the ESP32);
4. the share of regions where a classical solver keeps the error under `ε`; **classical regions count inference only**
   (gal: they need no training), their own operations included in measure 2;
   the two rules for choosing A4's classical regions: **(a)** regions in which no given source is ever placed during the
   run; **(b)** regions whose mean absolute change over the last step is below **1 % of the training set's mean
   absolute change per step**, per field (heat and waves each from their own training set), computed once from the
   training data, stored with the run and never recomputed on test data (fixed by the coordinator on 2026-12-22, #51,
   [comment](https://github.com/physical-edge-native/stokes/issues/51#issuecomment-7919587773)). Per scenario, the
   share of regions and steps that rule (b) solved classically is reported next to A4's errors against the 2× finer
   reference. 1 % is the only value used for the comparison; if 0.5 % and 2 % are also run, they are a sensitivity
   check only and never replace 1 % after the results;
5. bytes exchanged per step, in total and for the largest edge region, reported next to measure 2;
6. **training on two axes** (gal): every learned arm records its learning curve against data (**epochs** over the same
   training trajectories) and against computation (training multiply-adds, counted two ways and checked to agree).
   Both are read at an **equal-data point** and an **equal-computation point** fixed below before measuring; if the two
   readings disagree, that is reported as a result. For G2-P this replaces "training operations needed to reach `ε`"
   as the main reading; the operations to reach `ε` are reported alongside;
7. **delay of one prediction step in simulation steps**, counted exactly (gal); a time in milliseconds only as a marked
   upper-bound estimate. Wall-clock time is recorded for reference only and is not used for conclusions.

*Fixed on 2026-12-14* (#29): horizons `k ∈ {1, 4, 16, 64, 256}` reference steps;
`ε = 0.05` (5 % of the field's variation); fixed horizon for G2-P `k = 64`; equal-data point 100 epochs; equal-computation
point the training multiply-adds that arm A1 uses in 100 epochs; reference devices and their peak rate and bandwidth
chosen from published specifications in the issue that implements the counter, and proposed to the maintainer there.

## 5. Set-up

As in the research note, section 6.1, with the maintainer's decision that sources are given (#2). *Fixed on
2026-12-14* (#29): grids 128² and 256², regions 16² and 32²; 1000/100/100 trajectories of 2000 steps; sensors one per 8² or
16² points on a jittered lattice, without noise and with 1 % noise; heat at `r = 0.2`, waves at Courant number 0.5;
**five training seeds per arm** (gal's minimum for "differ"); **the same number of hyperparameter trials for every
learned arm** (gal; 8 trials, on the validation set); no single training budget, but the two
reading points of measure 6; a CI version on a 32² grid.

**Harness choices** (fixed by the coordinator on 2026-12-15 before any measurement, issue #33,
[comment](https://github.com/physical-edge-native/stokes/issues/33#issuecomment-7742547888); implemented in
`stokes/harness.py`, #34):

- **Nudging**: every arm that nudges uses Dyne's rule `u ← u + γ·(y − u)` at every sensor and step, with **γ = 0.5**.
  A sensitivity check with γ = 0.1 and γ = 1.0 is reported **on the classical reference only**, to show how much the
  classical arms' numbers depend on γ without multiplying the training runs.
- **Start estimate**: for every arm, a uniform field at the mean of the first sensor readings. The true initial field
  is not used, because a deployment does not have it.
- **Hyperparameter trials**: the grid learning rate ∈ {1e-3, 3e-3, 1e-2, 3e-2} × batch size ∈ {256, 1024}, the same 8
  trials for every learned arm (and for each width of A1's search). **All 8 trials are reported** per arm, not only
  the best.

**Model size, by a rule fixed in advance** (gal 1.5; fixed by the coordinator on 2026-12-14, #29): A2's and A3's local model, and A5's
correction, are the widest of a fixed family (two hidden layers of equal width) that fits `mlp-core`'s reduced build;
A3's global model has at most 1/10 of A1's parameters; A1's width is the smallest of {32, 64, 128, 256} at which the
best of its 8 trials, on one seed, reaches `e_num(64) ≤ ε` within the training limits; that width is then run with 5
seeds. The search uses the same 8 trials per width as every other arm and is reported in full (every width, every
trial), so that the choice of A1 is visible (coordinator, #29, amended on #37: one seed per width, five for the chosen
width). Parameters are
reported for every arm.

**Training limits** (gal section 3, validity 4; fixed on 2026-12-14, #29): 200 epochs and 8 hyperparameter trials per
arm, the same for every learned arm. An arm that does not reach `ε` within them is reported as such; the limits are not
raised after the fact.

**Training protocol for a CPU** (fixed by the coordinator on 2026-12-16 before any measurement, issue #37,
[comment](https://github.com/physical-edge-native/stokes/issues/37#issuecomment-7749317000); it replaces "train on 128² and 256²" and "5 seeds × 8 trials per arm" above):

- **Training sample**: per epoch, the same fixed sample for every arm: **50 training trajectories × 20 time steps**
  (1000 field samples), drawn once with a fixed, published seed. Validation and test sets stay as above (100
  trajectories each). Reason: at the full training set, one A2 epoch on 128² measured about half a day on the CPU this
  work runs on (#37), so 200 epochs were out of reach.
- **Grid**: training and tuning on **128² only**. Results on 256² are **transfer results** without retraining (test
  shift (b)) and are labelled so.
- **Trials and seeds**: the 8 trials on **one seed**; the chosen trial then with **5 seeds** (8 + 5 runs per arm). All 8
  trials are reported. A1's width search follows the same rule.
- **Sample-size check**: A1 and A2 are also trained once (one seed, the chosen settings) on **2× the sample** (100 × 20).
  If their errors move by more than the spread of their 5 seeds, the comparison is reported as data-limited at this
  size.
- **No rented GPU** (spending; not needed for this comparison).
- **Estimated cost**: about 130 CPU hours for a full pass (13 runs × about 1 h × 5 arms × 2 fields), about 1.5 days of
  wall-clock time on 4 cores; an estimate from the measured rate of 8.7 GFLOP/s for A2's training step (#37).

**Choosing the trial** (fixed by the coordinator on 2026-12-23 before any run, issue #57,
[comment](https://github.com/physical-edge-native/stokes/issues/57#issuecomment-7963378806)): the trial carried to the
5-seed runs is the one with the **lowest final validation loss (one-step prediction) on seed 0**, the same rule for every
arm. Trials within 1e-12 of the lowest go to the one with fewer parameters, then to the lower trial index; the run record
says when this tie-break was used. The validation set is separate from the test set and fixed before any run, and the
record lists every trial's final validation loss. Arms without trainable parameters (classical regions only) skip the
trial step, and the record says so. Implemented in `stokes/protocol.py` (#58).

**Validation forward in chunks** (#71, a condition set by the coordinator on 2026-12-24, before any full-run record
exists): every validation figure (the learning curves and the loss that chooses the trial) comes from the network's
forward run over the validation rows in chunks of a **fixed constant, 65536 rows** (`harness.PREDICT_ROWS`). The size
does not depend on the number of parallel jobs, the memory or the machine, so the same seed on the same machine gives
the same record bit for bit. A chunked forward agrees with a one-piece forward only to **1e-12 relative** (measured up
to 9e-16), not bit for bit, because the linear-algebra library (BLAS) uses other kernels for other row-block sizes.
That is the tie threshold for choosing a trial, and far below the error differences compared under gal's rule (per-seed
ranges over five seeds). A validation set of at most 65536 rows (every CI-config run) is one chunk, the same product as
a one-piece forward. The full runs need this because A2's validation set at 128² has 32.8 million rows.

**Truth from a 2× finer reference** (fixed by the coordinator on 2026-12-17 before any run, issue #45,
[comment](https://github.com/physical-edge-native/stokes/issues/45#issuecomment-7816982973)). Without it, the classical solver of A4 and A5 would be the same stencil, on the same grid and step,
that generates the data, so it would be exact given the state and A5's correction would have nothing to learn.

- **Fine grid**: spacing `h/2`, that is `2(n − 1) + 1` points per side (255² for the 128² comparison), the same faces
  and sources.
- **Fine time step**: the one that keeps `r = 0.2` for heat (`dt/4`, four fine steps per comparison step) and Courant
  number 0.5 for waves (`dt/2`, two fine steps per comparison step).
- **Sampling onto the comparison grid**: **injection at coincident points** (every second fine point in each direction,
  every fourth (heat) or second (waves) fine step), fixed for every arm and every split.
- **Every arm, A1–A3 included, is judged against this finer truth.** Errors are labelled "error against the 2× finer
  reference (numerical)", never just "error". Sensor readings are taken from the finer truth at the sensors' points.
- **The classical solver of A4 and A5 stays Dyne's 128² stencil**, now with a real discretisation error. A test checks
  that one classical 128² step is **not** exact against the fine truth (a non-zero error above rounding), so this flaw
  cannot come back silently. V9 is unchanged: it checks the stencils against Dyne's, not the data.
- **Transfer test on 256²**: the same rule, truth on a 511² grid (`h/2` of 256²), generated for the test set only. If it
  takes more than about 2 hours of CPU, the number of test trajectories is reduced and the number used is recorded here,
  rather than dropping the transfer test.
- **Cost** measured on 2026-12-17 in this work's session: about 7 s (heat) and 4 s (waves) per 2000-step trajectory on the
  finer grid, about 30 minutes for the 250 trajectories of the training protocol; an estimate, not a result.

**Robustness (measure R)**: with the seeded virtual network, message loss 0, 10 and 30 %, extra delay of 0, 1 and 2
steps, and one region's device stopping for 100 steps and coming back. Classical regions follow Dyne's rules for a
device leaving (pena-meta `contracts.md`); learned regions use the last values received. Reported as measure 1 under
each fault.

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
  reach `ε`, alongside; and H2c: whether A4g differs from A3 at `k = 64` under each rule, with A4g against A4 beside it.
- Every configuration and every seed run is reported, strong and weak results alike; results are given as the median
  and the range (lowest to highest seed); each number is marked measured (in simulation), counted, bound or estimate.
- Validity also needs: counts (measures 2 and 5) reproduced exactly by two methods (V3), repeated runs on one machine
  identical, and training within the stated limits (section 5).

- **G2** is answered from the same runs: H3a (fit and values per device), H3b (the horizon from which A2 and A6 differ,
  either way), H3c (central load ratio), H3d (dyne's bit-exact split). Which is better is not a pass condition.
- **V10**: A6's forward pass, attention included, and its training operations are counted two ways that agree exactly.
- **V11** (dyne): Dyne's split run of A2 equals Dyne's single-device run bit for bit. Tolerance for Dyne against stokes's
  NumPy run of the same model: at most **1e-12 relative** per value over one step from the same input (both in 64-bit
  floating point; only the order of additions differs); fixed here before the run.

Addition for this record: **V9** — stokes's reference implementation (section 2) equals Dyne's heat and wave
components bit for bit on source-free runs with the same grid, faces and steps, at the pinned commit, in CI. It passes
before any result is reported. (Implemented in #17.)

## 7. Alignment with gal

Follows gal's merged shared definitions (`docs/design/2026-12-11-effect-study-definitions.md`, gal `c994f01`):
fairness conditions 1.1–1.7, measures Q, C, D, L, R, T and G, the rule for "differ", hypothesis conditions with
thresholds, and reporting. Measures not reported, with the reason:

- **E (energy)**: not reported now. Once dyne's ESP32 measurement of the energy to send one bit and of one computation
  exists (dyne#247), the counts of measures C and D for devices of that class are turned into energy with it, as the
  pena-meta decision of 2026-12-11 plans.
- **P (price)**: uses the prices agreed in dyne#314, with the date on which they were read stated next to every price
  (pena-meta decision of 2026-12-11, item 3). Not reported for any device without an agreed price.
- **B (blind spots)**: a perception measure; not applicable to field prediction.

Where this record is more specific (horizons, `ε`, reading points, thresholds, model-size rule, number of trials), it
fixes its own details, as gal's record allows. No known difference from gal's record.

## 8. Open questions

1. **Sources and assimilation with Dyne's solvers** — *answered by the coordinator on 2026-12-11 (#15): option (a)*,
   with V9 as a pass condition before any result, sources and nudging named as stokes's additions, and source terms
   (and set and nudge for waves) proposed to dyne without waiting for them (section 2). Option (c), two code paths in
   one comparison, was rejected because the arms would then differ in more than the architecture. Options considered:
   (a) a reference implementation in stokes checked against Dyne; (b) wait for additions to dyne; (c) heat through
   Dyne with host-side sources, waves by (a).
2. **The working assumptions** (`ε`, horizons, thresholds, model-size rule, training limits, grid and data sizes,
   noise, robustness faults) — *fixed as written by the coordinator on 2026-12-14 (#29)*, with three additions: a
   refuting outcome next to each hypothesis (section 1), the reported width search for A1 (section 5), and when E and P
   will be reported (section 7).

## 8a. Dates for G2 (fixed on #47)

| Date | What |
|---|---|
| 2026-12-24 | this record updated with G2 |
| 2027-01-06 | A6 code and tests (counted two ways); A2's export to `.dynm`, checked to load in Dyne's `mlp-core` |
| 2027-01-10 | A2's trained model (heat, 128², chosen trial) handed to dyne for H3d |
| 2027-01-24 | runs of A2, A3, A6 and the classical arms under the training protocol; if late, listed as late in the Maintainer inbox |
| 2027-01-31 | results table in gal's format, strong and weak results alike, G2 read from it |

A variant of A2 with `L` message-passing rounds per step is not in this comparison; it is the follow-up issue #48.

## 9. Limits (simulation only)

Recorded as limits, not measured: delay on real hardware and radios; real energy of devices; ease of use. GPU use is a
count with a roofline bound, not a GPU measurement. Results hold for the two 2D fields and the set-up above only.

## 10. Order of work

1. This record (draft); question 1 is answered.
2. Small issues, each with tests: the reference implementation and V9; data generation; the counters for measures 2, 3
   and 5 with V3; the arms one by one, smallest first, with the CI version.
3. Runs and results only after this record is merged; target end of January 2027.
