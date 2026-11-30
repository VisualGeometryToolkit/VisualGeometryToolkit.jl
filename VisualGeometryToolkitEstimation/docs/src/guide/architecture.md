# Architecture

<!-- R22: contract guide -->

## Type Hierarchy

### Block Coordinate Descent

```
AbstractBlockCoordinateMethod (VGC)          model block of BlockCoordinateDescent
├── PosteriorIrlsMethod                      weighted-refit IRLS (Irls{K}, ResidualMixture, …)
└── (LocalOptimizationDoneRight)             joint-(θ,z) loss lifts (HQ{K}) and GNC (Gnc{S})

AbstractWeightPolicy (VGC)                   nuisance + weight updates driven by BlockCoordinateDescent
└── PosteriorLikelihood                      Student-t + uniform mixture (one of several policies)
```

The generic block-coordinate-descent loop, VisualGeometryToolkitCore's
`BlockCoordinateDescent(method; likelihood)` algorithm (`robust/block_coordinate_descent.jl`),
dispatches on an `AbstractBlockCoordinateMethod` and a weight policy
(`AbstractWeightPolicy`). `PosteriorIrlsMethod` is the weighted-refit plug-in:
paired with `PosteriorLikelihood` and VisualGeometryToolkitCore's
`PosteriorWeightState` it is the Student-t + uniform EM of
[`ResidualMixture`](@ref) and [`DivisionCameraFit`](@ref) (and of
LocalOptimizationDoneRight's `StudentTUniform`); `Irls{K}` runs the same
method under a loss weight policy. The half-quadratic lifts and GNC are
LocalOptimizationDoneRight's and bring their own methods and policies.

### RANSAC Problems

```
AbstractRansacProblem{K}                     RANSAC problem interface, K = minimal sample size
├── LineFittingProblem
├── InhomLineFittingProblem
├── HandEyeProblem, RadialCameraProblem, RelposeBundleProblem
└── AbstractCorrespondenceProblem{K}                 Correspondence-based problems
    └── MinimalSolveProblem{M, K, T, ...}    the one parametric problem struct
        ├── HomographyProblem{T, ...}        alias: M = HomographyMat{T}, K = 4
        ├── FundMatProblem{T, ...}           alias: M = FundMat{T},       K = 7
        ├── EssentialProblem{T, ...}         alias: M = EssentialMat{T},  K = 5
        ├── AbsolutePoseProblem{...}         alias: M = `CameraExtrinsics`,      K = 3 (3D-2D)
        └── RadialHomographyProblem{T, K, ...}
```

`HomographyProblem`, `FundMatProblem`, `EssentialProblem`,
`AbsolutePoseProblem` and `RadialHomographyProblem` are exported `const`
aliases of the single parametric `MinimalSolveProblem{M, K, T, ...}` struct
(defined in `src/estimators/ransac/problems/correspondence.jl`). The model matrix type `M`
selects per-model behaviour (codimension, minimal solver, Sampson whitening)
via Holy traits like `_model_codim(::Type{<:HomographyMat}) = 2`.

RANSAC problems implement: `minimal_sample_size`, `data_size`, `model_type`,
`codimension`, `solve`, `mahalanobis_distances!`, and optionally `test_sample`,
`test_model`, `test_consensus`, `refine!`, `constraint_with_jacobians` and, for
predictive scoring, `provides_solver_covariance` (the covariance itself is RVG's
one `solver_covariance`, the constraint sandwich over an index set).

### Scoring Functions

```
AbstractScoring (VGC)                        the scoring contract
├── MsacScoring{DG, T}, RansacScoring{DG, T} VGC's baseline scorers at a threshold
│                                            (MSAC is every class's default)
└── StudentTUniformScoring{P, DG}            VisualGeometryToolkitCore's Student-t + uniform marginal
                                             (one downstream implementation)
```

The loop reads a scorer only through VisualGeometryToolkitCore's scoring contract:
`scoring_workspace(scoring, n, d_g)` builds its scratch once, `score!` scores a
model's residuals, `inlier_count` and `consensus_order` give its consensus
set; the optional verbs (`is_predictive`, `scored_model`, `scale_prior`,
`outlier_halfwidth`, `decision_boundary`, `check_workspace`) default in VGC. The
derived verbs `score_model!`, `consensus_set` and
`inlier_probabilities!`, and the consensus scale's estimator `ConsensusScale`, are stated once in VGC and serve every scorer. See
[Scoring Functions](scoring.md).

### The composed workspace

```
RansacWorkspace{K, M, T, W, L}             built once, reused across trials and calls
├── buf::ScoreBuffers{T, W}                residuals, per-point scores, consensus mask,
│                                          the scorer's workspace W, a freshness epoch
├── lo_ws::L                               lo_workspace(P, T, lo, n): for the core strategies a
│                                          LoBuffers (refit_workspace(P, n) + kept BCD caches)  
└── best_* / sample_indices                the incumbent (model, residuals, scores, mask, order)
```

`RansacWorkspace(problem, scoring, local_optimization_strategy)` (or
`RansacWorkspace(P, n_max, scoring, local_optimization_strategy)`) composes it; the
no-scoring form `RansacWorkspace(P, n)` builds the default MSAC scorer's. The
storage eltype is an optional leading positional on each form,
`RansacWorkspace(T, …)` (default `Float32`). All dispatch on `W` and `L` is
static.

## Design decisions

**The loop knows contracts, not types.** The RANSAC loop
(`src/estimators/ransac/loop.jl`) calls only VisualGeometryToolkitCore's contract
verbs: `scored_model`, `score_model!`, `inlier_count`, `consensus_order`,
`consensus_set`, `ConsensusScale`, `inlier_probabilities!`, `is_predictive` and
`locally_optimize!`. It names no scorer or strategy type. Any scorer therefore
composes with any local optimizer and any problem, including the ones that
live in other packages.

**Dispatch is static.** `RansacWorkspace{K, M, T, W, L}` carries the type of
the scorer's workspace `W` and of the local optimizer's workspace `L`. The
loop compiles once for each combination of problem, scorer and local
optimizer, with no runtime dispatch. On a reused workspace (`init` → `solve!`),
a run does not allocate.

**Finds and refines are algorithms on Core's problems.** VisualGeometryToolkitCore
owns `solve`/`init` (the kind law, the default algorithm, the problem recorded on
the result); this package adds `__init` for its [`Ransac`](@ref) and
[`LocalOptimization`](@ref) and the cache's `solve!`/`reinit!`
([`RansacCache`](@ref VisualGeometryToolkitEstimation.RansacCache)). Its family problems are the problems' `f`: they hold
the data and their construction context, and implement VisualGeometryToolkitCore's
chart contract (`model_chart`, `chart_rows`, `chart_model`, `chart_size`,
`default_optimization_strategy`), so Core's one host `LevenbergMarquardt`
refines them; the bundles implement its block contract (`block_variables` and
`residual_blocks`, or `block_structure` — the camera-poses and robot-world
bundles, each stated once per solve —, `fixed_variables`, `residual_summary`,
`block_result`, `with_robustifier`), from which Core builds and solves the
multi-block LM. A
problem's class (`[<problem>.ransac]`, `[<problem>.levenberg_marquardt]`) names its
configuration of record.

**A width is resolved once.** A strategy that carries a loss width, such as
`Irls{K, W}`, has one of three width modes. With no width it follows the
scorer's `decision_boundary`. `EfficiencyConstant(m)` anchors the width at `m` times
the consensus set's scale, and `LossWidth(w)` fixes it. VisualGeometryToolkitCore's
`loss_at` resolves the mode once per call. Following a scorer that defines no
threshold is refused at entry by `check_composition`.

**Local optimization goes through `refine!`.** A problem implements
VisualGeometryToolkitCore's `refine!(ws, problem, θ, weights)` on the workspace
`refit_workspace(P, n)`. It is the weighted refit from the current model, and
the problem's `refit_kind` trait routes it. For the homography, fundamental
matrix, essential matrix, absolute pose and hand-eye problems, the refit is
Levenberg–Marquardt on a minimal chart about the current model. The chart is
sl(3) with 8 degrees of freedom for a homography, Bartoli–Sturm with 7 for a
fundamental matrix, and so(3)⊕R³ with 6 for the two poses. The same chart
problems provide VisualGeometryToolkitCore's chart-rows contract
(`rows_provider`), which the half-quadratic lifts of
LocalOptimizationDoneRight consume.

**Cardinality and uncertainty are in the types.** The number of solutions a
minimal solver returns is carried by `FixedModels{N, M}`. A model with a
covariance is an `Uncertain{M}`, which the predictive scorers read. Covariances
are propagated back through the problem's normalization, so they come back in
the caller's units.

## Local Optimization (LO-RANSAC)

Local optimization refines promising hypotheses during the RANSAC loop through
VisualGeometryToolkitCore's local-optimization contract:
`locally_optimize!(L, lo, problem, θ, cs::ConsensusSet, buf::ScoreBuffers,
scoring)` on the strategy's workspace `L`, returning `lo_estimate(θ′, code, rule;
iterations, residuals_current)` (its termination record). The core strategies are:

- `nothing` — no local optimization anywhere; the default of a problem without
  a class. When selected, `_finalize` does **not** run LO either — the
  contract is "no LO, period."
- `Irls{K}` — static IRLS on a VGC loss shape `K` at a frozen width.
  `Irls{TLSShape}()` with no width (it follows the scorer's
  `decision_boundary`) is `Ransac()`'s class default for most classes
  (`[<problem>.ransac]` in `configs/default.toml`).

Every other strategy — the half-quadratic lifts `HQ{K}`, `Gnc{S}`, the
Student-t + uniform IRLS `StudentTUniform`, the score-matched
block-coordinate ascent, the Barron arms and the PoseLib refiners — is
LocalOptimizationDoneRight's and plugs into the same contract.

### Block-coordinate-descent extension interface

Downstream packages (e.g., BlobBoards) implement their own methods by
extending a small set
of `public`-declared interface methods: `init_state!`, `update_model!`,
`update_residuals!`, `update_nuisance!`, `update_weights!`, `post_iteration!`,
`stopping_criterion` (with `stop_reason` for a new criterion, returning a
`(ReturnCode.T, StopRule)` termination record, `CONTINUE` while the run goes on),
`block_coordinate_result(state, method, problem, θ, code, final_iter, rule)`. The
loop runs as `solve(RefineProblem(problem, θ₀), BlockCoordinateDescent(method;
likelihood); stops = StopAfterIteration(max_iter))` — the method and likelihood configuration, the state (built by
`init_state!`, owned by the cache `init` returns, re-seeded in place by `reinit!`, read with `solver_state`) the
run's; the likelihood's hooks take the state, `update_nuisance!(state, lh)` — and it dispatches
on the method and calls through these hooks generically. (There is no trust-region hook: each model update carries its
own damping.)

### Workspace buffers

Problems that support LO-RANSAC implement `refine!(ws, problem, θ, weights)`,
the local optimization's one step from the current model. The generic `refine!`
routes through the problem's `refit_kind` trait to `_refine!(::NonlinLsq, …)` — there is no
fit-strategy marker. Each `NonlinLsq` refit is Levenberg–Marquardt on a
minimal chart anchored at `θ`:

- `HomographyProblem`: 8-dof sl(3) chart, whitened transfer residual with
  the Sampson shape `Σ̃_{gᵢ}` computed from the current `θ` and frozen for
  the solve; VisualGeometryToolkitCore's chart LM, the summary-free refine
  `init(RefineProblem(p, zero(M)), LevenbergMarquardt(; optimization_strategy =
  nothing); weights, summary = nothing)` held in the problem's `RefitSlot`
  (`refit_workspace(problem)`, in the local optimizer's workspace), each refit
  `solve!(reinit!(c, θ; f = p, weights = w)).u`.
- `FundMatProblem`: 7-dof Bartoli–Sturm chart, signed Sampson residual; the
  same core.
- `AbsolutePoseProblem`: 6-dof left-perturbation chart (VGC `LeftRigidManifold6`),
  reprojection residual; the same core.
- `HandEyeProblem`: 6-dof decoupled chart (VGC `RigidExpManifold6`, the chart
  of its constraint and covariance); the same core with a ForwardDiff Jacobian. Each hand-eye hypothesis is Tsai–Lenz
  fitted on its two motions (`sample_hypothesis`).

The posterior-weight buffers (the posterior, the residuals, the incumbent's) are the state of the
block-coordinate cache the core strategies' `LoBuffers` keeps beside the refit workspace (`lo_cache!`: one cache per
type, re-seeded per call), so a posterior-seeded local optimization is zero-allocation per hypothesis.

## Dependency on VisualGeometryToolkitCore

VisualGeometryToolkitEstimation imports geometry types, minimal solvers, the robust-loss
shapes (the `AbstractLossShape` family: `WelschShape`, `GemanMcclureShape`,
`CauchyShape`, `SmoothTLSShape`, `TLSShape`, `HuberShape`, `GaussianShape`,
`BarronShape`) and the generic block-coordinate-descent loop (`BlockCoordinateDescent`,
`robust/block_coordinate_descent.jl`) from VGC. It extends VGC's `test_model`,
`test_sample`, `test_consensus`, `constraint_with_jacobians`, the estimation
interface's `__init` (for its own algorithms), the refine's chart contract and
the loop's extension verbs with new methods. The loss shapes and the
local-optimization trait vocabulary (`ScaleInterface`, `optimization_path`, …)
are VGC's, exported by VGC; RVG re-exports nothing. The problem protocol
(`data_size`, `codimension`, `minimal_sample_size`, `mahalanobis_distances!`, `refine!`,
`refit_workspace`), the scoring and local-optimization contracts, the baseline
scorers and the Student-t / posterior-weighting toolkit are VGC's too; RVG
implements them for its problems and strategies.

Geometry-level model feasibility checks (`test_model` for `HomographyMat`,
`FundMat`) live in VGC and dispatch on model type. RVG problem wrappers
extract sample points and delegate to these VGC methods.

```
VisualGeometryToolkitCore (types, solvers, loss shapes, contracts, toolkit, MSAC/RANSAC scorers)
        ↓                                   ↓                         ↓
VisualGeometryToolkitEstimation              RANSACScoringDoneRight     LocalOptimizationDoneRight
(the RANSAC loop, problems,       (paper scorers; VGC only)  (paper strategies; VGC + RVG)
 Irls{K}, Triggs{K})
```

The user composes them: `Ransac(; scoring = <a RANSACScoringDoneRight scorer>,
local_optimization_strategy = <a LocalOptimizationDoneRight strategy>)`. VisualGeometryToolkitEstimation depends on
neither downstream package.
