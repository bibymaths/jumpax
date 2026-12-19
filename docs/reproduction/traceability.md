# Traceability

Every equation, algorithm and table of Pfohl et al. (2026),
[arXiv:2505.23215v2](https://arxiv.org/abs/2505.23215v2), maps to code and to executable tests.

## Equations to code

| Source | Implementation |
|---|---|
| Eqs. (2.1), (2.2), Algorithm 2 | `rollout` uses nested scans, freezes history within a bridge, and updates it at the right endpoint. |
| Eqs. (3.1)–(3.3), (3.5), (A.1)–(A.13) | `generators.apply` and `validation` provide generator and forward-equation checks. |
| Eq. (3.4), Remark 3.2, Theorem 3.3, Eqs. (3.6)–(3.7) | `bridges` uses physical time, stabilized Gaussian marginals, the signed density derivative, and exact rejection sampling for the reference jump destination. |
| Proposition 3.4, Eqs. (3.8)–(3.13), Theorem 3.5, Eq. (A.14), S1 | `models`, `losses`, and `training` implement the drift regression and finite-measure Gaussian jump loss with Optax Adam. |
| Theorem 3.6 and Eqs. (A.15)–(A.22) | `moments` computes 1D truncated-Gaussian and 2D full-covariance moments. `validation` independently integrates the defining densities. |
| Remarks 3.1 and 3.7, Algorithm 1 | `sampling` implements the Bernoulli branch and Euler branch. A rate vector activates coordinatewise jumps with every coordinate conditioned on the same pre-step state. |
| Section 4 and Eq. (4.1) | `training.sample_batch` samples physical time and draws bridge states directly from the analytic Gaussian. Observed right endpoints are available to reference targets only. |
| Theorem 4.1, Lemma B.1, Theorem B.2 | `validation.joint_w2_bound` evaluates the squared Wasserstein propagation bound. |
| Tables 1, 2, S1–S3 and Figs. 1–4, S1–S7 | `benchmarks` implements data, regimes, training protocols and trajectory metrics. `figures` plots recorded paths and frames. |

## Reproduction decisions

- The true midpoint jump kernel for distinct endpoints follows Eqs. (3.6)–(3.7). Only the zero signed score uses the standard-normal destination convention. At a zero source rate, the Gaussian matching loss is the predicted total rate.
- The 2D moments use incomplete gamma functions with a finite Poisson sum on moderate shifts. Near the midpoint they use a degree-36 moving-boundary expansion of the defining moment integrals, with analytic Gaussian coefficients. Tests compare these finite numerical evaluations against independent quadrature. The exact linear formula handles the midpoint itself.
- A simulation fails on invalid Bernoulli probabilities and reports the failing time and rate. Deliberate refinement uses a smaller declared step and starts a new run. The Black–Scholes paper grid is fixed at `h=0.001`.
- The Black–Scholes training sampler draws one uniform physical time per trajectory each epoch, with interval-duration weighting. `--uniform-pairs` exposes the adjacent-pair sensitivity check. The analytic bridge starts from the smoothed marginal and the benchmark starts from the observed initial value.
- The moving-box U-Net width, optimizer schedule, internal integration step, split sizes, and other settings absent from the paper are explicit defaults. A moving-box endpoint is binarized before feedback and the raw frame is kept for inspection. Candidate moving-box noise and weights use validation position MMD, while individual checkpoint selection uses held-out training loss.
- The TFM baseline uses Zhang et al.'s endpoint-prediction loss and Brownian-bridge drift with the supplied next timestamp and fixed tuned diffusion. The irregular SDE-matching baseline follows Bartosh et al.'s simulation-free variational objective with a time-interpolated reverse-GRU posterior, diagonal state-dependent diffusion, Gaussian emission, and forecasting conditioned on the initial observation. The Pfohl paper does not provide its baseline adaptations or private experiment code. [TFM](https://arxiv.org/abs/2410.21154) · [SDE Matching](https://proceedings.mlr.press/v267/bartosh25a.html)
- `metrics.trajectory_mmd` defaults to the exact negative-Euclidean half-energy with equal sample weights. Benchmark runs use the GeomLoss tensorized energy backend’s minimum distance of `1e-4`, including self-pairs. Each new manifest records the metric convention. Older manifests contain exact-kernel scores.

## Verification evidence

| Matrix items | Executable checks |
|---|---|
| Eqs. (2.1)–(2.2), Algorithm 2 | A two-step binary fixture compares all eight joint masses with the kernel product. Its last transition depends on the earliest observation even when the immediately preceding value is fixed. An irregular deterministic fixture checks frozen history, endpoint feedback, and evaluation-grid alignment. `test_mathematical_contracts.py`, `test_pipeline.py` |
| Eqs. (3.1)–(3.3), Appendix A through (A.13) | Constant, affine, and quadratic generator probes. Analytic, autodiff, and independently integrated forward identities test the time coefficients, zero net mass, asymmetric source/destination order, and zero-rate midpoint. `test_mathematical_contracts.py`, `test_bridges.py` |
| Eq. (3.4), Remark 3.2, Theorem 3.3, Eqs. (3.6)–(3.7) | Exact unstabilized endpoints, the vanishing terminal variance, mixture smoothing, equal-endpoint zero rate, and tilted midpoint support and moments. Diffrax and the production Euler sampler check the same diffusion bridge against analytic marginals. `test_bridges.py`, `test_mathematical_contracts.py` |
| Eq. (3.5), Proposition 3.4, Eqs. (3.8)–(3.9), §4 superposition | Independent Bayes weights and finite-destination objectives check the conditional drift and rate-measure minimizers. Superposition checks `alpha` of 0, 0.4, and 1, including the scaled diffusion coefficient and shared forward law. `test_mathematical_contracts.py`, `test_bridge_rollout.py` |
| Eqs. (3.10)–(3.13), (4.1), Theorem 3.5, (A.14), S1 | Hand-computed drift batches, finite differences, direct Optax updates, physical-time interval frequencies, and checks that features exclude the unobserved endpoint. Direct integrations of both finite-measure KLs check the loss difference before, at, and after the midpoint. Dense solves support the full-covariance loss, the eigenvalue gap, and the factorized objective. `test_mathematical_contracts.py`, `test_pipeline.py` |
| Theorem 3.6, Theorems A.1–A.2, Eqs. (A.15)–(A.22) | Float32/float64 comparison, truncated and complementary Gaussian moments, the four numerical fixtures, independently integrated angular and Cartesian moments, rotations, the 2D series switch, and common coefficient scales from `1e-140` to `1e140` in float64. A physical bridge fixture checks a variance of `1e-18`. `test_bridges.py`, `test_moment_envelope.py` |
| Remarks 3.1 and 3.7, Algorithm 1 | Shared-draw branches, constant-rate frequencies, pre-step cross-coordinate dependence, invalid-rate diagnostics, and a case where a smaller timestep restores valid probabilities. The full pure-jump, mixed, and pure-diffusion bridge tests compare means, second moments, and sampled CDFs at five times on a non-unit interval. `test_pipeline.py`, `test_mathematical_contracts.py`, `test_bridge_rollout.py` |
| Theorem 4.1, Lemma B.1, Theorem B.2, Eqs. (B.1)–(B.2), S1 | Finite-support optimal transport tests the squared Wasserstein bound over complete trajectories. Edge cases cover zero steps, zero Lipschitz constant, smoothing, and both disintegration axes. `test_mathematical_contracts.py` |
| Tables 1, 2, S1–S3 | Configuration and reference checks cover 50 distinct table cells. Separate tests cover seed counts, candidate selection, checkpoint objectives, observation masks, Black–Scholes increments, moving-box motion and memory, trajectory MMD, and representative training and rollout smoke runs. The repeated reference-smoothing column of S2 is checked against Table 1. `test_benchmark_contracts.py`, `test_pipeline.py` |
| Figs. 1–4 and S1–S7 | Plot-level checks use numerical fields, observed timestamps, bridge boundaries, discontinuous paths, and video frame arrays with raw and binarized output. `test_benchmark_contracts.py` |

Run the suite with `pixi run test`. The direct GeomLoss parity test additionally requires PyTorch and GeomLoss on Python’s import path. It was exercised with CPU PyTorch 2.7.1 and GeomLoss 0.3.1. The independent half-energy calculation runs in the base test suite.

The benchmark protocol and figure checks use controlled fixtures and smoke runs. Agreement with the paper’s reported MMD means, spreads, and learned valid-box fractions requires the full multi-seed training sweeps.
