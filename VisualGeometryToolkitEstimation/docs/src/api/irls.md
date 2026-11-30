# IRLS & Posterior Weighting

<!-- R22: contract guide -->

```@meta
CurrentModule = VisualGeometryToolkitEstimation
```

## Generic Block-Coordinate-Descent Loop

The generic loop is VisualGeometryToolkitCore's
[`BlockCoordinateDescent`](@extref VisualGeometryToolkitCore.BlockCoordinateDescent)
algorithm, `solve(RefineProblem(problem, θ₀), BlockCoordinateDescent(method; likelihood); stops = StopAfterIteration(max_iter))`,
dispatching on
[`AbstractBlockCoordinateMethod`](@extref VisualGeometryToolkitCore.AbstractBlockCoordinateMethod).
Concrete methods plug in by extending a small set of interface methods (all
declared `public`): `init_state!`, `update_model!`, `update_residuals!`,
`update_nuisance!`, `update_weights!`, `post_iteration!`, `stopping_criterion`
(a VGC `StoppingCriterion` value, composed with `|`; a new criterion implements
`stop_reason`, which returns a `(ReturnCode.T, StopRule)` termination record, or
[`CONTINUE`](@extref VisualGeometryToolkitCore.CONTINUE) while the run goes on), and
`block_coordinate_result`, which receives that record's code and rule. Every local-optimization strategy in this package plugs into
the `BlockCoordinateDescent` loop through this interface, and a new one does the same.

The RANSAC LO refinement uses the loop via [`PosteriorIrlsMethod`](@ref)
(the iteration of [`Irls`](@extref VisualGeometryToolkitCore.Irls), [`posterior_irls!`](@ref); downstream,
LocalOptimizationDoneRight's Student-t + uniform IRLS). `posterior_irls!` is a contract step for strategy
authors, called only inside a `locally_optimize!` method; outside RANSAC the posterior weighting is
`solve(EstimationProblem(PosteriorWeightState, d, (; model_dof)), ResidualMixture())` (a held model's residuals) or
`solve(RefineProblem(f, θ), LocalOptimization(strategy; scoring))` (a seeded local optimization). Its model block is a bound, named update —
[`WeightedRefine`](@ref) (the problem's weighted `refine!`, the default) or
[`KeepModel`](@ref) (the model held: EM of the noise model on fixed residuals,
stopping on the mixture NLL) — its stop rule a value too —
[`NoImprovementStop`](@ref) (the incumbent's cost, returning the incumbent: the
RANSAC local optimization's) or [`ParameterChangeStop`](@ref) (the relative
change of the problem's [`change_parameters`](@ref), returning the last iterate:
[`DivisionCameraFit`](@ref)'s) — its seeding policy a field (the consensus set of a [`ScoredProblem`](@ref), a fit's
own seed), and its state a [`PosteriorIrlsState`](@ref) that owns the posterior and the residual buffers, built and
re-seeded by its `init_state!`.

```@docs
PosteriorIrlsMethod
PosteriorIrlsState
posterior
shape_parameter
WeightedRefine
KeepModel
LossPlainWeights
StopWhenNoImprovement
iterations_without_improvement
NoImprovementStop
ParameterChangeStop
StopWhenParameterChangeLess
change_parameters
```

## Classifying a held model's residuals

Regression and classification apart: whatever fitted the model, its residuals
are FIXED here. The fit's `weighting` — its Student-t + uniform E-step, any
scorer with a uniform outlier model (`outlier_halfwidth`), e.g.
VisualGeometryToolkitCore's `StudentTUniformScoring`; a fit takes no `scoring` —
seeds the mixture from its consensus set, EM fits it with the model held, and
each residual's MAP label is VisualGeometryToolkitCore's `is_map_inlier` of its
posterior. The result records the posteriors as its `weights`
(`PosteriorWeights`, so `inlier_mask(result)` is the MAP labels) and the
E-step's ŝ as its `noise_scale` (`ScaleEstimated`).

`solve(EstimationProblem(PosteriorWeightState, distances, p), ResidualMixture(; weighting, config))`
is that classification.

```@docs
ResidualMixture
ResidualMixtureMetadata
MixtureEmConfig
mixture_em_from_toml
```

## Student-t + Uniform Mixture

The inlier likelihood of the posterior-weight iteration and of direct
posterior weighting calls: the predictive Student-`t` density obtained by
marginalising the inlier scale `σ²` under the scorer's prior (`scale_prior`,
Jeffreys by default), against a uniform outlier density of half-width
`outlier_halfwidth(scoring)`.

A VisualGeometryToolkitCore
[`PosteriorWeightState`](@extref `VisualGeometryToolkitCore.PosteriorWeightState-Tuple{AbstractVector{Float64}, Int64, Int64, Int64}`)
is seeded from a consensus set:

- **In the RANSAC loop**: [`consensus_posterior!`](@ref) squares the seed
  model's residuals (already in the score buffers) into the run's state's posterior and seeds `(ν₀, ŝ²₀)` from
  the scorer's `consensus_order` and `inlier_count` — no re-score, no sort. The run's data is a
  [`ScoredProblem`](@ref) (the family problem, the consensus set, the score's buffers, the scorer and the refit
  workspace); the run is the local optimizer's kept cache ([`lo_cache!`](@ref)).
- **Residuals only**: [`ResidualMixture`](@ref) scores the residuals once
  with the scorer and seeds from its consensus set. The outlier half-width is
  the scorer's; a scorer without one is refused
  ([`required_outlier_halfwidth`](@ref)).

VisualGeometryToolkitCore's [`ConsensusScale`](@extref VisualGeometryToolkitCore.ConsensusScale) gives the consensus
set's scale alone — the scale a consensus-anchored loss runs at — for a refiner outside the loop:
`solve(EstimationProblem(SquaredScale, problem, (; model)), ConsensusScale(scoring))`,
its cache reused across models with `reinit!(cache; p = (; model))`.

[`PosteriorLikelihood`](@ref) updates the three nuisance parts — the scale, the
inlier prior and the Student-t dof — each under its policy: `Estimated()`, or
held at a value (VisualGeometryToolkitCore's `FixedS2(s2)`, `FixedPrior(π)`,
`FixedNu(ν)` and `ConsensusDof()`).

Every weight policy here is configuration: what it moves is its run's state's (`update_nuisance!(state, policy)`,
`update_weights!(state, policy)`), and its readings take that state (`robust_weight(policy, state)`,
`inlier_weight(policy, state)`, `is_inlier(policy, state, i)`).

```@docs
PosteriorLikelihood
consensus_posterior!
posterior_irls!
ScoredProblem
lo_cache!
required_outlier_halfwidth
```

## The reweighted fits' termination record

Every reweighted fit ([`ReweightedLeastSquares`](@ref) on a linear model, a
rotation, a rigid alignment and a robot–world calibration;
[`RotationAveraging`](@ref)) records its stop through
one pair of functions, `irls_retcode` and `irls_stop_rule`, read back as the
result's `r.retcode` and `r.stop_rule` like a `LevenbergMarquardt` refine's (e.g.
`(Success, IncrementSize)` a converged IRLS, `(MaxIters, IterationCap)` the
iteration cap); a downstream reweighted loop calls them too.

```@docs
ReweightedLeastSquares
irls_retcode
irls_stop_rule
```

## Posterior Weighting

Lower-level posterior weighting utilities used by both the RANSAC inner loop
and stand-alone EM-style refinement. They are VisualGeometryToolkitCore's toolkit
(import them from there): spec arguments (`log_two_outlier_halfwidth`,
`model_dof`, `codimension`) are supplied explicitly, and the partition is a
consensus order and its size `k`, as a scorer's `consensus_order` and
`inlier_count` give them:
[`inlier_probabilities!`](@extref VisualGeometryToolkitCore.inlier_probabilities!) and
[`update_nu!`](@extref `VisualGeometryToolkitCore.update_nu!-Tuple{VisualGeometryToolkitCore.PosteriorWeightState, Int64}`).
A median-seeded posterior is a scale solve and one weight update: σ =
`solve(EstimationProblem(NoiseScale, norms, (; codimension)), MedianNormScale()).u`,
then `PosteriorWeightState(n; s_hat_sq = σ^2, …)`, the squared residuals into its
`sq_distances`, and `update_weights!(pws, n)`.

## Scale and Mixture Estimation

The scale fit, the Student-t + uniform mixture and its ECM cycle, and the
degrees-of-freedom policies the posterior weighting above draws on. They are
VisualGeometryToolkitCore's (import them from there):
[`ScaleMAP`](@extref VisualGeometryToolkitCore.ScaleMAP) (the scale MAP, `solve(EstimationProblem(SquaredScale, (; rss, dof)), ScaleMAP(prior))`),
[`update_scale!`](@extref `VisualGeometryToolkitCore.update_scale!-Tuple{VisualGeometryToolkitCore.PosteriorWeightState, Int64}`),
[`StudentTMixture`](@extref VisualGeometryToolkitCore.StudentTMixture),
[`inlier_posterior`](@extref VisualGeometryToolkitCore.inlier_posterior),
[`posterior_weight`](@extref VisualGeometryToolkitCore.posterior_weight),
[`mixture_nll`](@extref `VisualGeometryToolkitCore.mixture_nll-Tuple{VisualGeometryToolkitCore.PosteriorWeightState, AbstractVector, Int64}`),
[`update_inlier_prior!`](@extref `VisualGeometryToolkitCore.update_inlier_prior!-Tuple{VisualGeometryToolkitCore.PosteriorWeightState, Int64}`),
[`sq_distances`](@extref VisualGeometryToolkitCore.sq_distances), and the
policies [`Estimated`](@extref VisualGeometryToolkitCore.Estimated),
[`FixedS2`](@extref VisualGeometryToolkitCore.FixedS2),
[`FixedPrior`](@extref VisualGeometryToolkitCore.FixedPrior),
[`FixedNu`](@extref VisualGeometryToolkitCore.FixedNu) and
[`ConsensusDof`](@extref VisualGeometryToolkitCore.ConsensusDof).
One ECM cycle is four updates in order: `square_distances!`, `update_weights!`,
`update_scale!` and `update_inlier_prior!`.

## Robust Losses

The loss SHAPES are VisualGeometryToolkitCore's (`robust/losses.jl`; import them
from there); they parameterize the loss-parametric LO strategies (the core
`Irls{K}`; downstream, LocalOptimizationDoneRight's `HQ{K}` and `Gnc{S}`), so
the loss is what carries the objective. A shape is
the ρ profile alone — it gains a width only when
`deploy(shape, ŝ²; efficiency_constant)` composes the scale and the efficiency constant
onto it, and it is that deployed loss every function below takes. See the
VisualGeometryToolkitCore documentation for the full API.

- `AbstractLossShape` — abstract supertype
- `GaussianShape` — no redescending (plain least squares)
- `HuberShape` — linear beyond the elbow
- `CauchyShape` — logarithmic penalty (heavy-tailed)
- `WelschShape` — exponential penalty; the paper's recipe deploys it as
  LocalOptimizationDoneRight's `HQ{WelschShape}` at its cross-validated scale
  multiples
- `GemanMcclureShape` — smooth redescender
- `TLSShape` / `SmoothTLSShape` — truncated least squares, hard and smoothed;
  `Irls{TLSShape}()` following the scorer's threshold is `Ransac()`'s class
  default for most classes (least squares on the inliers)
- `BarronShape` — the α-parameterized family

`Irls{K}` refuses at construction a shape its mechanism cannot run:
`BarronShape` carries its α — the Barron family runs as
LocalOptimizationDoneRight's `BarronHQ` and `BarronAdaptive`.

Key functions: `weight(shape, s, sq_loss_width)` (equivalently
`lift_weight(loss, s)` on a deployed loss) and, for the half-quadratic lift,
`lift_rho` / `lift_weight` / `lift_zblock` / `lift_cost` — each on a
DEPLOYED loss, which carries the width, so no scale argument is supplied at
the call site. An efficiency constant is always the plain multiple,
`loss_width = efficiency_constant·ŝ`, for every shape.
`decision_width(shape, decision_boundary)` converts the residual at which a
decision flips (a scorer's decision boundary, which a strategy with no width
of its own follows) into the shape's loss width, and takes the bare shape
because that is the conversion that produces a width in the first place.

!!! note "Retired API"
    The `AbstractLoss` family (`HuberLoss`, `CauchyLoss`, `TukeyLoss`,
    `WelschLoss`, `L2Loss`, `GemanMcClureLoss`, `FairLoss`) and the
    `AbstractScaleEstimator` family (`MadScale`, `WeightedScale`,
    `SpatialMadScale`) were deleted from VisualGeometryToolkitCore
    along with the file that held them. The loss shapes above replace the first;
    scale is estimated from the scorer's consensus set (VisualGeometryToolkitCore's `ConsensusScale`)
    rather than by a standalone estimator object. (`FixedScale` is not
    retired: it is VisualGeometryToolkitCore's `ScaleInterface` label of a strategy
    deployed at an absolute width, `LossWidth`.)
