# State of the field, and the design of the first comparison

Date: 2026-12-02. Issue: [#2](https://github.com/physical-edge-native/stokes/issues/2). Written by an AI assistant
(Claude Code). **Status: outline; section 3.4 written; comparison names corrected in section 6 (2026-12-03).** Scheduled runs fill in one section at a time, each as a pull request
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

Sections 3.1 to 3.3 are to be written; their starting points are all *(not checked)*:

### 3.1 Learned solvers on the whole domain

Neural operators (Fourier neural operator, DeepONet), mesh- and graph-based networks (MeshGraphNets) and their
multiscale variants (message passing on a hierarchy of coarser graphs). Questions: how their cost grows with grid
size; how far information travels per layer, compared with how far the physics travels per step.

### 3.2 Domain-decomposed learned solvers

Physics-informed networks per subdomain (XPINNs, finite-basis PINNs), learned subdomain surrogates combined by
Schwarz iterations, and learned models that are trained on one patch size and tiled over larger domains. Questions:
what is exchanged between subdomains and how often; whether a coarse level is used; how error grows with the number of
subdomains.

### 3.3 Coarse spaces in classical domain decomposition

Why one-level Schwarz methods slow down as the number of subdomains grows (information moves one subdomain per
iteration) and how a coarse space fixes it (two-level methods, spectral coarse spaces such as GenEO), and learned
coarse spaces or learned preconditioners. This is the classical counterpart of arm 2.3 and gives the expected scaling.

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
  layers, 256 values per layer, and 1024 (reduced: 256) input and output values.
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
- Sensors: a sparse subset of grid points, the same for every arm. Placement and noise to be fixed in the design record.

## 5. Metrics

Definitions to be written; each with unit, how it is computed, and which arm it is expected to favour or penalise.

1. **Prediction error against horizon**: error at 1, 10, 100, ... steps ahead, against the finite-difference
   reference (numerical error) and, where noise is added, against the noise-free field (estimation error). Always say
   which one.
2. **Accelerator-side operations and memory**: multiply-adds and bytes moved, counted exactly on a CPU, then turned
   into a lower bound on time with a roofline model (time ≥ max(operations ÷ peak rate, bytes ÷ memory bandwidth))
   for stated hardware parameters. Not a measurement of any real GPU.
3. **Local model size against Dyne's microcontroller limits** (section 3.5).
4. **Share of regions where a classical solver is good enough**, for a stated error threshold.
5. **Bytes exchanged per step**: between regions, and between regions and the global model.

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
| Budget held equal | training data, training compute, sensors, number of parameters in total (to be decided: total or per arm) |
| Hardware | CPU only; a small version of each arm runs in CI |

To be written: data generation, training budget, how regions are chosen for a classical solver (fixed in advance or
chosen from a criterion), and seeds.

## 7. Pass conditions (proposals for the maintainer)

To be written. They are proposals only and are fixed in a design record by the maintainer before any experiment.
Candidates: the reference reproduces itself bit for bit across region splits (as in Dyne); each arm's error stays
below a stated bound up to a stated horizon, or the horizon where it crosses the bound is reported; counted operations
match a hand count on a small grid exactly.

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

More questions to be written.

## References

Checked as described in the section that cites them; access date 2026-12-02.

1. M. Takamoto, T. Praditia, R. Leiteritz, et al. "PDEBench: An Extensive Benchmark for Scientific Machine Learning."
   NeurIPS 2022, Track on Datasets and Benchmarks. arXiv:2210.07182.
2. J. K. Gupta, J. Brandstetter. "Towards Multi-spatiotemporal-scale Generalized PDE Modeling." arXiv:2209.15616, 2022.
3. R. Ohana, M. McCabe, L. Meyer, et al. "The Well: a Large-Scale Collection of Diverse Physics Simulations for Machine
   Learning." NeurIPS 2024, Track on Datasets and Benchmarks. arXiv:2412.00568.
