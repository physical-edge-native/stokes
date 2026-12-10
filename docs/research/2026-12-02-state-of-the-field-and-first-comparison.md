# State of the field, and the design of the first comparison

Date: 2026-12-02. Issue: [#2](https://github.com/physical-edge-native/stokes/issues/2). Written by an AI assistant
(Claude Code). **Status: outline; sections 3.1 to 3.4, proposed metric definitions (section 5), set-up (section 6.1) and pass conditions (section 7) written; comparison names corrected in section 6 (2026-12-03).** Scheduled runs fill in one section at a time, each as a pull request
linked to issue #2. Sources are cited only as far as they were checked; anything taken from memory, an abstract or
a secondary source is marked *(not checked)*. Nothing here is a result: no experiment has been run.

## 1. Purpose and scope

stokes asks: for predicting a physical field (heat, air, humidity, waves and vibration) from sensors spread in a
space, what does each model architecture gain and lose? This note (a) surveys the work on splitting learned and
classical field solvers over regions of space, so that stokes measures what that work leaves out, and (b) designs the
first comparison to run after 2027-02-21. It does not rank architectures, PENA's included; differences where the
split architectures are worse are as much a result as the others.

Out of scope: perceiving the state of a space (geometry, objects, people, a robot's position), which is the sister
repository phot's question. Where the two meet (room geometry used as a field boundary, people as heat sources),
stokes takes the perceived quantities as given inputs.

## 2. Architectures in scope

For each: what it is, where it is claimed to help, what it costs, which published work uses it.

- 2.1 **One global model**: a single network sees every sensor and predicts the whole field (for example a neural
  operator or a convolutional or graph network over the whole grid).
- 2.2 **A swarm of local models only**: one small model per region, inputs limited to its own sensors and the values
  its neighbours send across the shared interface.
- 2.3 **A swarm of local models with a small global model**: the global model sees a coarse summary of every region
  and sends back a correction, as a coarse space does in domain decomposition (section 3.3).
- 2.4 **A swarm with some regions replaced by a classical solver**: finite differences in regions where the field
  changes slowly, learned models elsewhere.
- 2.5 **Reference**: finite differences on the whole grid (numerical reference, not a competitor).

## 3. State of the field

Sections 3.1 to 3.4 are written; section 3.5 records what PENA's Dyne already has.

### 3.1 Learned solvers on the whole domain

Sources [14]–[17] were checked on 2026-12-07 against their arXiv abstract pages only (title, authors, date, abstract);
their full texts were not read. Statements below go no further than the abstracts, except where marked as derived.

- **Fourier neural operator** [14]: parameterises the integral kernel "directly in Fourier space" and learns a map
  between function spaces; shown on Burgers' equation, Darcy flow and Navier–Stokes, reported "up to three orders of
  magnitude faster" than traditional solvers.
- **DeepONet** [15]: a branch network encodes the input function "at a fixed number of sensors" and a trunk network
  encodes where the output is wanted; the paper derives how the approximation error depends on the number of sensors.
- **MeshGraphNets** [16]: a graph neural network that passes messages on the simulation mesh, reported 1–2 orders of
  magnitude faster than the simulator it was trained on.
- **MultiScale MeshGraphNets** [17]: message passing becomes a bottleneck at high resolution, "as equally distant points
  in space become further apart in graph space"; passing messages on a fine and a coarse resolution improves accuracy
  "while requiring less computational resources".

**What this means for stokes** (derived here, to be checked against the full texts and in the design record):

1. **Where each model looks.** A Fourier layer mixes every point with every other point in one layer, so the model needs
   the whole field in one place: it is a natural form of arm 2.1 (one global model), and it cannot be split over regions
   without exchanging the whole field. A message-passing network with `L` layers sees only `L` neighbours away; its reach
   per prediction is fixed by its depth, which is the same limit as the local swarm's (section 3.3, item 2). The
   bottleneck reported in [17] and its fix with a coarse level are the same pattern as one-level and two-level Schwarz
   methods (section 3.3), inside one model.
2. **A control for the comparison.** A message-passing model with `L` layers could be run either on one machine or split
   over regions, each region receiving `L` cells of border from its neighbours per prediction; the predictions would be
   the same and only the placement, the bytes exchanged and the cost per device would change. Running one such model
   both ways would separate the effect of the *architecture* from the effect of *where it runs*. Proposed as an
   addition to the arms in section 8, question 3.
3. **Sparse sensors.** DeepONet's branch network takes values at fixed sensor positions [15], which matches stokes's
   input (sensors spread in a space) better than the full-field inputs of the benchmarks in section 3.4; its error
   against the number of sensors is a reference for how stokes reports sensor density.
4. Cost claims in [14] and [16] are speed-ups against their training simulators, not operation or memory counts; stokes's
   counted operations and roofline bounds (section 5) are not in what was checked.

### 3.2 Domain-decomposed learned solvers

Sources [7]–[13] were checked on 2026-12-06 against their arXiv abstract pages only (title, authors, date, abstract);
their full texts were not read. Statements below go no further than the abstracts.

Two families split a learned solver over subdomains, and they answer different tasks:

**(a) One network per subdomain, trained for one problem** (physics-informed networks). Extended PINNs (XPINNs) and
finite-basis PINNs (FBPINNs) place a separate network on each subdomain; FBPINNs learn basis functions on small,
overlapping subdomains, use "many smaller neural networks in a parallel divide-and-conquer approach", and report better
accuracy and lower cost than a single PINN on large and multi-scale problems [8]. FBPINNs can be trained with Schwarz-like
additive, multiplicative and hybrid iterations, with a preliminary coarse correction [7]. The splitting has a cost:
for XPINNs, decomposition makes each part simpler to learn but leaves "less training data ... in each subdomain", so
the split can generalise better, similarly or worse than one network depending on the equation [9]. D3M couples
subdomain networks through a variational formulation and proves convergence of the approximation [10]. All of these
solve one boundary value problem per training run; they are not predictors that take sensor readings and run forward.

**(b) One small model trained on a patch and tiled over a larger domain.** Mosaic Flows trains one network on a small
square domain for arbitrary boundary conditions and assembles its predictions iteratively on domains up to 1200
(Laplace) and 12 (Navier–Stokes) times larger than the training domain, without retraining [11]. The Latent Space Element
Method tiles a learned latent surrogate of a patch, couples neighbouring elements "through learned directional
interaction terms in latent space, avoiding Schwarz iterations", and blends overlapping predictions into a global field;
it is shown on 1D Burgers and Korteweg–de Vries equations only [12].

**A whole-domain model with a local and a global part.** LGNO combines a global Fourier branch for large-scale smooth
dynamics with a local multiresolution branch for sharp features in one network on one machine, and reports lower
errors than Fourier neural operators with matched parameter counts on 1D and 2D conservation laws [13]. It is a single
model, not a split one, but its split of roles (global for large scales, local for local features) is the same split as
stokes's arm 2.3.

**What this means for stokes** (derived here, to be checked against the full texts and in the design record):

1. Family (b) is the closest to stokes's local swarm: one model per region type, reused on every region, exchanging only
   with neighbours. A **model shared by all regions** also answers the size question of section 5: what a device must
   hold is one small model, not one per region. Whether a shared model or per-region models are compared is a design
   choice for the first comparison (section 8).
2. The XPINN trade-off [9] (less data per part) applies to per-region models trained separately, and should be measured:
   training data per region is part of the budget held equal in section 6.
3. None of the checked works in this section has a small global model that corrects locally predicted fields from
   sensor readings, or counts accelerator-side cost, bytes exchanged, or model size against a small device. Together
   with section 3.3, this leaves arm 2.3 and stokes's cost metrics without a checked precedent so far.
4. The tiled models are shown on 1D problems [12] or on steady boundary value problems [11]; their behaviour over long
   forecasts on 2D heat and waves is not shown in what was checked.

### 3.3 Coarse spaces in classical domain decomposition

Sources [4]–[7] were checked on 2026-12-05 against their arXiv abstract pages only (title, authors, date, abstract);
their full texts were not read. The textbook background in the first paragraph could not be checked in this run (the
publisher's page could not be reached) and is marked accordingly.

**Background** *(not checked)*. In a one-level Schwarz method each subdomain solves its own problem and exchanges values
only with its neighbours, so information crosses one subdomain per iteration; for problems where every point depends on
every other (elliptic problems, or implicit time steps), the number of iterations then grows with the number of
subdomains across the domain. A two-level method adds a **coarse space**: a small global problem, with a few unknowns
per subdomain, solved once per iteration, that carries information across the whole domain at once. Spectral coarse
spaces (for example GenEO) choose those unknowns from local generalized eigenvalue problems so that convergence also
stays robust for strongly varying coefficients.

**What the checked sources add.**

- Coarse spaces built from local generalized eigenvalue problems make overlapping Schwarz methods robust to high
  coefficient contrast, but building them "can account for a significant part of the overall computing time" [4].
  Recent work replaces that set-up step with neural networks that predict the coarse basis functions: regression and
  classification networks for an adaptive coarse space, transferred without retraining to other equations [4]; a graph
  neural network on the system-matrix graph, with a condition-number bound in terms of the distance between learned and
  target coarse spaces [5]; a neural generator trained on smoothed errors, reported to reach iteration counts
  comparable to GenEO spaces on a test grid with about 264 times as many unknowns as the training grid [6].
- In learned solvers built on domain decomposition, a coarse correction is also being tried: finite-basis
  physics-informed networks trained with Schwarz-like additive, multiplicative and hybrid iterations, with "a
  preliminary implementation of coarse space correction" [7] (section 3.2 covers these solvers).

**What this means for stokes** (derived here, to be checked against the full texts and in the design record):

1. All of [4]–[6] use the coarse space to speed up an *iterative solve*; the learned part predicts the coarse space,
   not the field. In stokes's arm 2.3 the small global model would play the role of the coarse space directly, as a
   correction to the field predicted by the local models. No checked source yet evaluates that arrangement for field
   prediction; section 3.2 will look for one.
2. With an explicit time step (Dyne's heat and wave solvers), information moves one grid cell per step, so neighbour-only
   exchange is enough for each step, and a coarse level brings nothing for the step itself. A coarse level matters when a
   model predicts **far ahead in one step**: the region that influences a point grows with the horizon, and once it is
   larger than a region plus its neighbours, a local model cannot see it. This gives a testable expectation for G1-P:
   the local swarm alone should lose accuracy against the global model beyond a horizon set by region size and the
   speed of the physics (sooner for waves than for heat), and the small global model should recover part of it. This is
   the same limit as Dyne's network speed limit (section 3.5), seen from the model's side.
3. The classical result also suggests what to count: the coarse level costs a global exchange each step (bytes from
   every region to the global model and back) and a small global computation. Both belong in stokes's metrics for
   arm 2.3.

### 3.4 Benchmarks for learned field solvers

Checked on 2026-12-02 against the arXiv abstract pages [1]–[3] and, for [1] and [3], part of the HTML full text.
Statements taken only from a summary of parts not read word for word are marked *(partly checked)*.

| | PDEBench [1] | Gupta and Brandstetter [2] (code: PDEArena) | The Well [3] |
|---|---|---|---|
| Fields | 11 equations, 35 datasets, from 1D to 3D (for example 2D Darcy flow and shallow water on 128², 2D incompressible Navier–Stokes on 256², 3D compressible Navier–Stokes on 128³) | fluid problems in vorticity–stream function and velocity form | 16 datasets, 15 TB in all, among them acoustic scattering on 256², fluid dynamics, magnetohydrodynamics and biological systems |
| Models compared | Fourier neural operator, U-Net, physics-informed network, a gradient-based inverse method | variants of Fourier neural operators, ResNets and U-Nets | Fourier neural operator, tensorised Fourier neural operator, U-Net, ConvNeXt U-Net *(partly checked)* |
| Error metrics | RMSE, normalised RMSE, maximum error, RMSE of conserved quantities, RMSE on the boundary, RMSE in low, middle and high Fourier bands; RMSE against the number of rolled-out steps *(partly checked)* | not named in the abstract | variance-scaled RMSE, per field and per frequency band; losses averaged over rollout windows (steps 6–12 and 13–30) *(partly checked)* |
| Cost | inference time against classical solvers (section not read) | "without major degradation of computational cost" (abstract) | efficiency named as a concern in the introduction; no cost metric found in the part read |

The name PDEArena for [2] comes from its code repository (`microsoft/pdearena`), which the abstract calls "our PyTorch
benchmark framework"; the paper's title does not use the name.

**What these suites measure that stokes reuses.** Error against rollout length (PDEBench's per-step RMSE, The Well's
rollout windows) is the established form of stokes's first metric, error against horizon; stokes should report one of
their normalised errors next to its own so that results can be compared. PDEBench's error on the boundary is close to
what matters at the interfaces between regions.

**What they leave out for stokes's question** (as far as checked): all of them treat the model as one network over the
whole grid. None of the parts read reports (a) accelerator-side operations and memory, or a hardware bound on them;
(b) bytes exchanged between parts of the model, or between sensors and the model; (c) model size against the limits of a
small device; (d) regions where a classical solver is used instead of the learned model; (e) sparse sensors as input
(the inputs are full fields from simulations). These are the measurements stokes adds. Whether the sections not read
(PDEBench's runtime comparison, The Well's appendix of metrics) cover (a) is to be checked.

### 3.5 Work already in PENA

From Dyne (checked in the Dyne repository on 2026-12-02):

- Classical solver components for 2D heat and 2D waves, and a learned component that runs a small multilayer
  perceptron per region (`crates/heat2d-mlp-actor`, `crates/mlp-core`).
- Model size limits of `mlp-core`: at most 8192 parameters (2048 in the reduced build for microcontrollers), 16
  layers, 256 values per layer, and 1024 (reduced: 256) input and output values. Activation functions in the model
  file (`.dynm`, version 1): codes 0–5, ELU and LeakyReLU added on 2026-12-03, plus an optional clip of the output
  (pena-meta `contracts.md`, checked 2026-12-07).
- An error bound for mixing learned and classical regions (Dyne issue 197): for the explicit 2D heat scheme with
  `r ≤ 1/4`, with learned and classical regions in any arrangement of rectangular blocks, if each learned step differs
  from the exact step by at most `δ`, the error after `n` steps is at most the initial error plus `n·δ`.
- A limit set by the network: with neighbour-only exchange, information crosses one region per exchange, so fast
  phenomena (for example sound) cannot be followed in real time with today's radio delays.

## 4. Fields and tasks

- **2D heat with sources**: explicit finite differences, stable for `r = αΔt/h² ≤ 1/4`. Sources move or switch,
  so some regions change fast and others slowly.
- **2D waves**: explicit second-order scheme, stable up to Courant number `1/√2` on an unbounded grid.
  Waves cross regions quickly, so they stress neighbour-only exchange more than heat.
- Sensors: a sparse subset of grid points, the same for every arm. Proposed placement and noise in section 6.1.

## 5. Metrics

Proposed definitions, written on 2026-12-08 for the maintainer to fix in the design record before any experiment.
They are derived here and cite no outside source except where stated; numbers in them (horizons, thresholds, hardware
parameters) are placeholders until fixed. Notation: the field `u` on an `N × N` grid, reference time step `Δt` of the
finite-difference reference, a prediction made at time `t` from the information available at `t` (sensor readings up
to `t`, and the model's own state), and its value `û(t + kΔt)` at horizon `k`.

1. **Prediction error against horizon.**
   - *Numerical error* (against the finite-difference reference on the same grid, sources and boundary):
     `e_num(k) = ‖û(t+kΔt) − u_FD(t+kΔt)‖₂ / ‖u_FD(t+kΔt) − mean(u_FD(t+kΔt))‖₂`, averaged over test start times `t`.
     The denominator subtracts the mean because a heat field with a large uniform offset would otherwise make any error
     look small; this is the same idea as the variance-scaled error of [3] *(partly checked)*. The maximum pointwise
     error is reported next to it.
   - *Estimation error* (against the noise-free field), only in runs where sensor noise is added; same formula with the
     noise-free field in place of `u_FD`. Every table says which of the two it shows.
   - Horizons: `k ∈ {1, 4, 16, 64, 256}` reference steps (placeholder). Reported as curves of error against `k`, and
     as the **horizon at which the error first exceeds a threshold `ε`** (`ε` to be fixed by the maintainer), which
     turns the curve into one number per arm.
   - For comparison with published work, PDEBench's normalised RMSE [1] is reported as well.
2. **Accelerator-side operations and memory, with a roofline bound.**
   - Counted per prediction, on a CPU, for the part of each arm that would run on a central computer: the whole model
     for arm 2.1, the small global model for arm 2.3, nothing for arm 2.2. The part on the devices is counted the same
     way, per device, and reported separately (metric 3).
   - *Operations* `W`: multiply-adds, counted layer by layer from the model's shapes and cross-checked by a counter in
     the forward pass on a small grid (the two must agree exactly). Floating-point operations are `2W`.
   - *Memory*: parameters in bytes, and the largest set of values alive at once during one prediction (peak activation
     memory), at the stated precision.
   - *Bytes moved* `Q`: a lower bound, every parameter, input and output read or written once per prediction.
   - *Roofline bound* on the time of one prediction: `T ≥ max(2W / P, Q / B)`, with `P` the peak arithmetic rate and
     `B` the memory bandwidth of a stated device; `2W / Q` (arithmetic intensity) says which term binds. `P` and `B`
     are parameters taken from published specifications for two or three reference devices, fixed in the design record;
     this is a bound, not a measurement of any GPU.
3. **Local model size against Dyne's microcontroller limits.** For the model that one device holds: number of
   parameters, widest layer, number of input and output values, and layers, each compared with `mlp-core`'s limits
   (section 3.5; reduced build: 2048 parameters, 256 input and output values; 256 values per layer; 16 layers), as
   "fits" or "exceeds by a factor". Bytes of parameters at the precision of the model file. For per-region models
   (section 8, question 2): size per device and total over all regions.
4. **Share of regions where a classical solver is good enough.** For a given threshold `ε` and horizon `k`: the share of
   regions in which replacing the learned model by the finite-difference solver keeps `e_num(k) ≤ ε` over the test set.
   The rule that chooses those regions is part of the result and is fixed in advance: either (a) fixed by the scenario
   (for example regions without sources), or (b) an indicator computed online (for example how fast the field changes
   in the region over the last steps, against a fixed threshold). The classical solver's own cost is counted with
   metric 2: an explicit scheme needs several steps per prediction step when the prediction step exceeds its stability
   limit (`r ≤ 1/4` for 2D heat, Courant number `≤ 1/√2` for 2D waves; section 4).
5. **Bytes exchanged per prediction step.** Counted from the arm's data flow, at the stated precision:
   - between neighbouring regions: for a border `w` cells wide (a model with reach `w`, section 3.1, item 2), a square
     region of side `n` sends at most `4nw` values per step to its four neighbours (plus corners if the model needs
     them). Example: `n = 16`, `w = 1`, 8-byte values: 512 bytes per region per step;
   - between regions and the global model (arm 2.3): the coarse summary sent up and the correction sent back;
   - from sensors to the model that reads them, in every arm (for arm 2.1 all sensors go to one place).
   Reported as the total per step and the largest amount any one device sends or receives, which is what a slow radio
   limits (Dyne's network limit, section 3.5).

A first observation to check: a dense model that maps a whole 16 × 16 region (256 values plus a one-cell border of 64)
to its next state needs about 320 × 256 ≈ 82 000 weights, far above `mlp-core`'s limits. Local models within the
limits must therefore be applied point by point (a small stencil network shared by every point of the region) or be
much smaller. This shapes arm 2.2.

## 6. Design of the first comparison (G1-P/G2-P)

Proposal, to be fixed by the maintainer in a design record before any experiment.

**Corrected on 2026-12-03.** The first version of this section used G1-P and G2-P as labels for the two fields (heat
and waves). That was wrong: the names were fixed across the PENA repositories in pena-meta
`decisions/2026-12-03-comparison-names-and-g2r.md`, and they name two questions, each asked with both fields:

- **G1-P**: does splitting the prediction into per-region models that exchange values with their neighbours, with a
  small global model above them, lower what one central computer (and its GPU) must carry, at the same prediction
  error? Arms compared: one global model; local swarm only; local swarm + small global model.
- **G2-P**: does a classical solver with a small learned correction need less training and a smaller model than an
  all-learned model, at the same prediction error? Arms compared: the all-learned arms of G1-P; swarm with some regions
  replaced by a classical solver; and, proposed here, a classical solver on every region with a small learned
  correction (an arm not in the first list of arms; added on the coordinator's answer, see section 8).

The finite-difference reference serves both.

| | Proposed |
|---|---|
| Fields | 2D heat with sources; 2D waves (both used in G1-P and G2-P) |
| Grids | 128 × 128 and 256 × 256 |
| Regions | 16 × 16 and 32 × 32 points (8 × 8 or 4 × 4 regions on 128², 16 × 16 or 8 × 8 regions on 256²) |
| Arms | one global model; local swarm only; local swarm + small global model; swarm with some regions replaced by a classical solver; classical solver with a small learned correction (proposed, G2-P); reference finite differences |
| Budget held equal | training data, total training compute, sensors and sources given (section 6.1); parameters reported, not equalised (proposed) |
| Hardware | CPU only; a small version of each arm runs in CI |

### 6.1 Set-up (proposed 2026-12-09, placeholders until the design record)

Everything below is a proposal derived here; numbers are placeholders for the maintainer to fix in the design record
before any experiment. No outside source is cited.

**The task every arm solves.** At time `t`, given (i) the sensor readings up to `t`, (ii) the positions and strengths
of the sources up to `t`, and (iii) the boundary, predict the whole field at `t + kΔt` for the horizons of metric 1.
Sources are given, not inferred: where they come from (people or machines located by perception) is phot's side of the
boundary (section 1), and stokes takes them as inputs. No arm sees the true full field after the start of a test
trajectory.

**How arms with a classical solver get a state.** A finite-difference solver needs the whole field in its region, which
no arm is given. Proposed: classical regions start from the same initial estimate as the learned arms and are pulled
toward the sensor readings by nudging (assimilation, as in Dyne; pena-meta `glossary.md`), with the nudging strength
fixed in the design record. Learned arms instead take a window of the last `H` sensor readings (placeholder `H = 8`) or
keep their own state; which one is part of each arm's description.

**Data.** All data comes from the finite-difference reference on the same grid, with seeds recorded:

| | 2D heat with sources | 2D waves |
|---|---|---|
| Domain and boundary | unit square; fixed temperature on part of the boundary, insulated elsewhere | unit square; absorbing boundary (Dyne's wave solver `crates/wave2d-actor` has one) |
| Initial field | random smooth field (a few low Fourier modes) | at rest, or a few Gaussian pulses |
| Sources | 1–4 Gaussian sources with random position and strength, switching on and off at random times, some moving at constant speed | 1–4 point sources oscillating in a band of frequencies, switching on and off |
| Time step | `r = αΔt/h² = 0.2` (below the limit 1/4) | Courant number 0.5 (below the limit `1/√2`) |
| Trajectories | 1000 for training, 100 for validation, 100 for test, `T = 2000` steps each | same |

Test sets also hold two shifts from training, reported separately: (a) more sources than seen in training, and (b) the
256² grid for models trained on 128² only, where an arm can be applied unchanged (a shared local model can; a global
model may need retraining, which is then counted).

**Sensors.** The same positions for every arm: a regular lattice with small random offsets, at a density of one sensor
per 8 × 8 or per 16 × 16 grid points (so at least one sensor per 16² region); read every reference step. Two noise
levels: none, and Gaussian noise with standard deviation 1 % of the field's spread over the training set. Results
without noise give numerical errors, results with noise estimation errors (metric 1).

**Training budget.** The same for every arm: the same training trajectories, and the same total training compute,
measured as multiply-adds summed over training (counted as in metric 2), with the number of optimiser steps reported
too. Parameters are not equalised; they are reported (metrics 2 and 3) next to the error, because a small model is
part of what a split arm claims. For per-region models, the total over all regions gets the same budget (section 8,
question 2).

**Seeds.** Three training seeds per arm; results report the mean and the spread. Data seeds are fixed and published.
Same seed and same machine give the same result (checked by a test); whether results must also match bit for bit
across operating systems is decided in the first implementation issue (CLAUDE.md).

**Choosing classical regions.** Both rules of metric 4 are run: (a) fixed by the scenario (regions that hold no source
over the trajectory), and (b) an online indicator with a threshold fixed in advance. The share of classical regions and
the error are reported for each rule.

**Small version for CI.** A 32 × 32 grid, 8 × 8 regions, 10 trajectories of 100 steps, one seed, models a few hundred
parameters in size: it checks that every arm runs and that the counts of metrics 2, 3 and 5 match hand counts, not
that it learns well.

**Open for the maintainer** (fixed in the design record): every number above; whether sources are given or must be
inferred; whether parameters should also be equalised.

## 7. Pass conditions (proposals for the maintainer)

Proposed on 2026-12-10. These are **proposals only**: the maintainer fixes them, with their numbers, in a design record
before any experiment, and none is changed after results are seen. Numbers are placeholders. Pass conditions here are
of two kinds: checks that an experiment is valid at all, and rules for how each question is answered. **No condition
says that an architecture, PENA's included, must win**; an answer in either direction is a result.

### 7.1 Validity checks (all must pass before any result is reported)

| # | Check | Pass when |
|---|---|---|
| V1 | Reference split over regions | the finite-difference reference run over the regions equals the single-domain run bit for bit, on every grid and region size (as Dyne checks its solvers) |
| V2 | Reference accuracy | on grid refinement (64², 128², 256²) the reference converges at second order in space, within a stated margin |
| V3 | Counted metrics | operations, memory, model size and bytes exchanged (metrics 2, 3 and 5) counted by the code equal hand counts on the CI grid exactly |
| V4 | Whole-and-split control | split and whole predictions equal bit for bit, or within the tolerance fixed in advance with its reason recorded (section 8, question 3) |
| V5 | Determinism | the same seed on the same machine gives identical results, checked by a test |
| V6 | Training budget | every arm's counted training compute lies within a stated band of the common budget (placeholder: 95–100 %) |
| V7 | Classical sub-steps | every classical region steps within its stability limit (`r ≤ 1/4` for heat, Courant number `≤ 1/√2` for waves) |
| V8 | Consistency with Dyne's bound | for heat with classical and learned regions, the measured numerical error stays at or below the initial error plus `n·δ`, with `δ` the largest measured one-step deviation of the learned regions (Dyne issue 197, section 3.5). Applies only where the bound's assumptions hold: explicit heat with `r ≤ 1/4`, learned regions stepping at the reference step, rectangular regions. A violation means a bug or a broken assumption and is reported, not hidden |

If a check fails, the affected results are not reported as results; the failure and its cause are reported instead.

### 7.2 How each question is answered

*Same prediction error* is defined once for both questions: two arms have the same error at horizon `k` when the
difference of their mean `e_num(k)` is no larger than the spread over seeds (largest minus smallest of the three seeds)
of either arm. Placeholder; the maintainer may fix a stated tolerance instead.

- **G1-P** (central load at the same error). For each field, grid and region size: the error-against-horizon curves of
  every G1-P arm, the horizon at which each first exceeds `ε`, and the central-side operations, memory and roofline
  bound (metric 2) of each. The answer is stated as the ratio of central cost (split arm ÷ global arm) at the largest
  horizon where the two have the same prediction error, together with the device-side size (metric 3) and bytes per
  step (metric 5) that the split arm needs instead. If the split arms never reach the same error, the answer is that
  horizon gap, reported as such.
- **G2-P** (training and model size at the same error). For each field: the training compute and the number of
  parameters at which each G2-P arm first reaches `e_num(k) ≤ ε` on the validation set at a fixed horizon `k`
  (placeholder: `k = 64`), read from training curves recorded at fixed intervals. The answer is the ratio (classical
  with correction ÷ all-learned) of both quantities, and the share of classical regions (metric 4) for the
  replaced-regions arm. An arm that never reaches `ε` within the budget is reported as such.

### 7.3 Reporting rules

- Every arm, field, grid, region size and seed that was run is reported, including those where a split arm or the
  classical arms do worse. No configuration is dropped after results are seen.
- Every error is labelled numerical or estimation error (metric 1).
- Results from the small CI version are never reported as results of the comparison.

## 8. Open questions

Questions for the coordinator (level 1) or the maintainer (level 2), each with options and a recommendation.

1. **Arm for G2-P** — *answered by the coordinator on 2026-12-03 (issue #2): option (c).* The first list of arms had
   only "some regions replaced by a classical solver", where the classical regions get no learned correction, so it did
   not test G2-P's "classical solver with a small learned correction". Both arms are kept:
   - **classical solver on every region with a small learned correction**: tests G2-P itself;
   - **some regions replaced by a classical solver** (no correction): gives the share of regions where a classical
     solver is good enough on its own, the baseline the correction must beat.

   Both are posed on the same task, with the same accuracy target and the same budget, and for each the model size and
   the number of training steps are counted. Design only until 2027-02-21.

2. **One model shared by all regions, or one model per region, in the local swarm** (choice within the decided scope;
   level 1). Options: (a) shared model only; (b) per-region models only; (c) shared model as the main swarm arm, and
   per-region models as a variant where the budget allows. Recommendation: (c). A shared model is what a small device
   can hold (section 3.2, item 1) and gets all regions' data for training; per-region models show the cost named in [9]
   (less data per part) and are what a swarm of different devices may end up with. Cost of (c): one more variant to
   train and count.

   *Answered by the coordinator on 2026-12-07 (issue #2): option (c).* The shared model is the main swarm arm in G1-P
   and G2-P; per-region models are one variant. For a fair count, the variant gets the same total training budget
   (steps or samples summed over regions) as the shared model; both the size per device and the total size over all
   regions are reported; and the design record states whether the per-region models start from the shared model or from
   scratch. If the budget runs short, the variant is dropped before any arm of the main list.

3. **The same model run whole and split, as a control** (choice within the decided scope; level 1). Section 3.1,
   item 2. Options: (a) no control; (b) add one message-passing model run on one machine and split over regions, with
   identical predictions, counting only placement, bytes and per-device cost. Recommendation: (b), because without it a
   difference between arms 2.1 and 2.2 mixes the effect of the architecture with the effect of where it runs. Cost: one
   more model to train (the split run reuses it), and a check that the split predictions equal the whole ones bit for
   bit, as Dyne checks its solvers.

   *Answered by the coordinator on 2026-12-08 (issue #2): option (b).* Conditions for the control:
   - Bit-for-bit equality of the split and whole predictions holds only if every grid point's arithmetic is done in
     the same order in both runs: the same reductions, the same order of summing over neighbours, the same precision.
     The design record states how the implementation guarantees this.
   - If it cannot be guaranteed (for example, a library kernel that sums in a different order per batch), a tolerance
     is fixed in advance and the record says why bit-for-bit equality was not possible.
   - The control reports bytes exchanged per prediction and cost per device for both placements, the only quantities it
     is meant to change.

More questions to be written.

## References

Checked as described in the section that cites them; access dates 2026-12-02 ([1]–[3]), 2026-12-05 ([4]–[7]), 2026-12-06 ([8]–[13]; [7] rechecked) and 2026-12-07 ([14]–[17]).

1. M. Takamoto, T. Praditia, R. Leiteritz, et al. "PDEBench: An Extensive Benchmark for Scientific Machine Learning."
   NeurIPS 2022, Track on Datasets and Benchmarks. arXiv:2210.07182.
2. J. K. Gupta, J. Brandstetter. "Towards Multi-spatiotemporal-scale Generalized PDE Modeling." arXiv:2209.15616, 2022.
3. R. Ohana, M. McCabe, L. Meyer, et al. "The Well: a Large-Scale Collection of Diverse Physics Simulations for Machine
   Learning." NeurIPS 2024, Track on Datasets and Benchmarks. arXiv:2412.00568.
4. A. Klawonn, M. Lanser, J. Weber-Hamacher. "Learning Adaptive Coarse Spaces Using Transferable Neural Network Models
   for Linear and Nonlinear Overlapping Domain Decomposition Methods." arXiv:2607.06261, 2026.
5. Y. Liu, T. S. A. Yeung, E. T. Chung, S. See. "Graph-Based Meshfree Multi-scale Coarse Space Approximation for
   Two-Level Schwarz Methods." arXiv:2603.26149, 2026.
6. C. Bao, C. Cui, R. Li. "Learning Coarse Spaces for Two-Grid Methods from Smoothed Errors with Applications to
   High-Contrast Porous Media Flow." arXiv:2611.05837, 2026.
7. V. Dolean, A. Heinlein, S. Mishra, B. Moseley. "Finite basis physics-informed neural networks as a Schwarz domain
   decomposition method." arXiv:2211.05560, 2022.
8. B. Moseley, A. Markham, T. Nissen-Meyer. "Finite Basis Physics-Informed Neural Networks (FBPINNs): a scalable domain
   decomposition approach for solving differential equations." DOI 10.1007/s10444-023-10065-9 (journal not read).
   arXiv:2107.07871, 2021.
9. Z. Hu, A. D. Jagtap, G. E. Karniadakis, K. Kawaguchi. "When Do Extended Physics-Informed Neural Networks (XPINNs)
   Improve Generalization?" SIAM Journal on Scientific Computing 44(5), 2022. arXiv:2109.09444.
10. K. Li, K. Tang, T. Wu, Q. Liao. "D3M: A deep domain decomposition method for partial differential equations."
    IEEE Access 8, 2019. arXiv:1909.12236.
11. H. Wang, R. Planas, A. Chandramowlishwaran, R. Bostanabad. "Mosaic Flows: A Transferable Deep Learning Framework
    for Solving PDEs on Unseen Domains." DOI 10.1016/j.cma.2021.114424 (journal not read). arXiv:2104.10873, 2021.
12. S. W. Chung, Y. Choi, C. Miller, H. K. Springer, K. T. Sullivan. "Latent Space Element Method." arXiv:2601.01741, 2026.
13. H. Wang, C.-W. Shu, Q. Tang. "LGNO: A Local-Global Neural Operator for Hyperbolic Conservation Laws."
    arXiv:2606.18221, 2026.
14. Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. Stuart, et al. "Fourier Neural Operator for
    Parametric Partial Differential Equations." arXiv:2010.08895, 2020.
15. L. Lu, P. Jin, G. E. Karniadakis. "DeepONet: Learning nonlinear operators for identifying differential equations
    based on the universal approximation theorem of operators." DOI 10.1038/s42256-021-00302-5 (journal not read).
    arXiv:1910.03193, 2019.
16. T. Pfaff, M. Fortunato, A. Sanchez-Gonzalez, P. W. Battaglia. "Learning Mesh-Based Simulation with Graph Networks."
    ICLR 2021. arXiv:2010.03409.
17. M. Fortunato, T. Pfaff, P. Wirnsberger, A. Pritzel, P. Battaglia. "MultiScale MeshGraphNets." 2nd AI4Science
    Workshop at ICML 2022. arXiv:2210.00612.
