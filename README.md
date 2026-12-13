# stokes

For predicting a physical field from sensors spread in a space, what does each model architecture gain and
lose? Part of the [Physical-Edge Native Architecture](https://physical-edge-native.github.io/) project (PENA).

**Status: early; a first comparison is being built and run in simulation, on a CPU only: reference heat and wave solvers checked bit for bit against Dyne's, seeded data with given sources, and counters for operations and bytes exchanged. No results yet.**

## The question

Heat, air, humidity, waves and vibration in a room or a structure can be predicted from sensors placed in it by
very different model architectures:

- **one large global model** that sees every sensor and predicts the whole field;
- **a swarm of local models**, one per region of the space, each small enough for a CPU or a microcontroller,
  exchanging values only with neighbouring regions, **with or without a small global model** that corrects what
  local models cannot see;
- **local classical solvers** (for example finite differences) in regions where the field changes slowly, mixed
  with learned models elsewhere.

stokes aims to measure, on the same fields and the same sensors, what each of these gains and loses:

- prediction error against how far ahead the prediction goes (the horizon);
- the operations and memory the model needs on the accelerator side (for example a GPU), counted on a CPU and
  bounded from below by a roofline model (a simple bound from arithmetic throughput and memory bandwidth);
- the size of each local model, compared with what a small microcontroller can hold;
- the share of regions where a classical solver is good enough;
- the bytes exchanged between regions in each step.

stokes does not claim that any architecture, PENA's included, is better. The measured and derived differences,
including those where PENA's approach is worse, are the result.

## Plan

1. December 2026 to February 2027: a research note on the state of the field (domain-decomposed and multiscale
   learned solvers, coarse corrections in domain decomposition) and the design of the first comparison, in
   [`docs/research/`](docs/research/). The metrics and the conditions for each result are fixed before any
   experiment.
2. After 2027-02-21: a small comparison runnable on a CPU — 2D heat with sources and 2D waves, against a
   finite-difference reference.

stokes may use components of [Dyne](https://github.com/physical-edge-native/dyne), PENA's implementation, but does
not replace it. Models that perceive the state of a space (geometry, objects, people) are evaluated in a sister
repository, phot. The decision that started stokes:
[pena-meta `decisions/2026-12-02-evaluation-repositories-and-erg-comparison.md`](https://github.com/physical-edge-native/pena-meta/blob/main/decisions/2026-12-02-evaluation-repositories-and-erg-comparison.md).

This README was written by an AI assistant (Claude Code) for the maintainer.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
