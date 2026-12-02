# State of the field, and the design of the first comparison

Date: 2026-12-02. Issue: [#2](https://github.com/physical-edge-native/stokes/issues/2). Written by an AI assistant
(Claude Code). **Status: outline only.** Scheduled runs fill in one section at a time, each as a pull request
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

To be written. Starting points, all *(not checked)*:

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

Suites such as PDEBench, PDEArena and The Well: which equations, grid sizes, metrics (error against rollout length is
common), and what they leave out for stokes's question: cost on the accelerator side bounded by hardware, bytes
exchanged between regions, model size per region, and learned and classical regions mixed.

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

Proposal, to be fixed by the maintainer in a design record before any experiment. Working labels: **G1-P** for 2D
heat with sources and **G2-P** for 2D waves (the labels' assignment is itself a proposal).

| | Proposed |
|---|---|
| Fields | 2D heat with sources (G1-P); 2D waves (G2-P) |
| Grids | 128 × 128 and 256 × 256 |
| Regions | 16 × 16 and 32 × 32 points (8 × 8 or 4 × 4 regions on 128², 16 × 16 or 8 × 8 regions on 256²) |
| Arms | one global model; local swarm only; local swarm + small global model; swarm with some regions replaced by a classical solver; reference finite differences |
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
To be written.

## References

None checked yet.
