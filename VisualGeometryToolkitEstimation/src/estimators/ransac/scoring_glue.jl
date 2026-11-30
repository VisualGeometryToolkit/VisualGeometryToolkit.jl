# =============================================================================
# Scoring glue — the RANSAC-harness side of the local-optimization contract
# =============================================================================
#
# The scoring contract, the local-optimization contract and the robust-
# statistics toolkit are VisualGeometryToolkitCore's. This file holds the two
# local-optimization strategies of the core — the static M-estimator `Irls{K}`
# and the robustified LM `Triggs{K}` (no local optimization is `nothing`) — with their width modes, the weight-policy
# adapters of the posterior-weight iteration (`PosteriorLikelihood`,
# `LossPlainWeights`) and the strategy registry with its keyword constructor.
# The paper's strategies (the half-quadratic lifts, GNC, the Student-t +
# uniform IRLS, the score-matched BCD, the Barron arms) are
# LocalOptimizationDoneRight's; they build on the public pieces here.
# =============================================================================

# -----------------------------------------------------------------------------
# Local-optimization strategies (a `Ransac`'s or a `LocalOptimization`'s strategy, dispatched in the loop)
# -----------------------------------------------------------------------------

"""
    TerminalLO(inner::AbstractOptimizationStrategy) <: AbstractOptimizationStrategy
    TerminalLO(; inner)

The TERMINAL placement of a local optimization: `ransac` decides its incumbent
race on raw-hypothesis scores alone, exactly as with
no local optimization (`nothing`; same trials, scores and `on_improvement`
events on the same rng), and after the loop runs `inner` ONCE on the final
incumbent through the seeded path of [`LocalOptimization`](@ref) — the same
scorer, inside `ransac`'s wall time. The result is that seeded refine's:

- `estimate`: the refined model, or the raw incumbent when the refined model
  fails `test_consensus` (as a `LocalOptimization` keeps its seed) or the
  incumbent's consensus set is too thin to refine (its refit's record `(InitialFailure, NoRule)`).
  The refined model is kept even if it scores below the raw incumbent (there is
  no `score_guard` at the terminal placement);
- `lo_retcode`, `lo_stop_rule`: the inner strategy's record (`(ReturnCode.Default, NoRule)`
  when no local optimization ran for the reported model);
- `residuals`, `weights`, `quality`, `scale`, `dof`, `n`, `rms`:
  the reported model re-scored under the scorer;
- `iterations` and `sample_acceptance_rate`: the raw race's.

A race that keeps no hypothesis returns its no-model result (`(Failure, TrialBudget)`) unrefined, and
an incumbent the scorer cannot score as a seed (a predictive scorer with no
covariance on its consensus set) the raw race's result. `score_guard = true` is
an `ArgumentError`: the guard is a per-candidate acceptance rule and the
terminal placement has no candidate to accept. A seeded `LocalOptimization`
with a `TerminalLO` runs `inner` (a seed has no race).

Every hook the loop, the composition check, the reporting and an external
refit read answers as `inner`'s (width, scale interface, loss family, path,
marker, workspace, `RefitFamily` and the external-refit bracket), except
the label, `"<inner label> (terminal)"`, so result records tell the
placements apart. TOML: `{ type = "terminal_lo", inner = { … } }`, the inner
table any registered strategy's. Counting: `CountedLO(TerminalLO(inner))` and
`TerminalLO(CountedLO(inner))` both count the one terminal call per run that
keeps a hypothesis (no LO runs inside the race). A wrapper of `TerminalLO`
must forward [`lo_placement`](@ref), or `ransac` runs it in the loop.
"""
struct TerminalLO{L <: AbstractOptimizationStrategy} <: AbstractOptimizationStrategy
    inner::L
end

"""
    InLoopPlacement()

The placement ([`lo_placement`](@ref)) of a strategy `ransac` runs on every
candidate that enters the local-optimization gate: every strategy's default.
"""
struct InLoopPlacement end

"""
    TerminalPlacement()

The placement ([`lo_placement`](@ref)) of a strategy `ransac` runs once, on the
final incumbent of a raw race: [`TerminalLO`](@ref).
"""
struct TerminalPlacement end

"""
    lo_placement(lo) -> InLoopPlacement() | TerminalPlacement()

Where `ransac` runs the strategy `lo`, dispatched statically in the loop:
[`InLoopPlacement`](@ref)`()` by default, [`TerminalPlacement`](@ref)`()` for a
[`TerminalLO`](@ref). A wrapper must forward it to the strategy it wraps (as
[`CountedLO`](@ref) does): a wrapper of a [`TerminalLO`](@ref) that does not
runs it in the loop's placement.
"""
lo_placement(::Union{Nothing, AbstractOptimizationStrategy}) = InLoopPlacement()
lo_placement(::TerminalLO) = TerminalPlacement()

"""
    default_local_optimization_strategy(scoring::AbstractScoring) -> AbstractOptimizationStrategy

Default local-optimization strategy for a scoring function: `nothing` (no local optimization).
"""
default_local_optimization_strategy(::AbstractScoring) = nothing

# -----------------------------------------------------------------------------
# PosteriorLikelihood — AbstractWeightPolicy adapter for the `BlockCoordinateDescent` loop
# -----------------------------------------------------------------------------

"""
    PosteriorLikelihood(; scale_update = Estimated(), prior_update = FixedPrior(1/2), nu_update = Estimated())
        <: NormalizedWeightPolicy

The Student-t + uniform posterior as the weight policy of [`BlockCoordinateDescent`](@extref
VisualGeometryToolkitCore.BlockCoordinateDescent) under a [`PosteriorIrlsMethod`](@ref): configuration only — the
posterior it moves (a VisualGeometryToolkitCore `PosteriorWeightState`) is its run's state's (`state.rws`, the
`PosteriorIrlsState` the cache owns), at the state's data size.

The nuisance is a composite block of three parts, each with its own update
policy (VisualGeometryToolkitCore's): the scale ŝ² (`Estimated()` or `FixedS2(s2)`),
the inlier prior π (`Estimated()` or `FixedPrior(π)`) and the Student-t dof ν
(`Estimated()`, `FixedNu(ν)` or `ConsensusDof()`). The
defaults are the Student-t + uniform posterior of the RANSAC local
optimization: ŝ² and ν estimated, π held at 1/2 (the value every seeding starts it at). A held part takes its value
at the first nuisance update.
"""
struct PosteriorLikelihood{S, P, N} <: NormalizedWeightPolicy
    scale_update::S
    prior_update::P
    nu_update::N
end
PosteriorLikelihood(; scale_update = Estimated(), prior_update = FixedPrior(0.5), nu_update = Estimated()) =
    PosteriorLikelihood(scale_update, prior_update, nu_update)

# The nuisance here is a composite block with three parts, all VGC's to move,
# each under its policy: `update_scale!(pws, n, policy)` (ŝ² from the weighted
# RSS, or held), then `update_nu!(pws, n, policy)` (ν at that new ŝ² — in that
# order, since ν reads ŝ²), then `update_inlier_prior!(pws, n, policy)` (π from
# the E-step's posteriors, which neither of the others writes). All three are
# VisualGeometryToolkitCore's toolkit functions on the state's posterior, DIFFERENT from the verb defined here
# (`update_nuisance!(state, policy)`, the loop's), which calls the parts. The E-step `update_weights!` below is the
# same VGC generic on the policy and the run's state, and on the posterior and its size (`update_weights!(pws, n)`:
# VGC's E-step): the state argument is a `PosteriorIrlsState`, never an `Int`.
# (Methods on `PosteriorIrlsState`, defined with it: local_optimization.jl.)

"""
    LossPlainWeights(loss::DeployedLoss, restricted::Bool = false)

Frozen-scale plain-IRLS weight policy for [`Irls{K}`](@extref VisualGeometryToolkitCore.Irls): ONE
weight policy generic over the loss, replacing the former per-loss
Welsch/Geman–McClure/Huber/L2 quadruplet whose bodies differed only in the
weight formula — which is exactly `VisualGeometryToolkitCore.weight` on the shape. Configuration only: the weights
it writes are its run's state's (the posterior buffers of the `PosteriorIrlsState`, `robust_weight(state.rws)` over
`sq_distances(state.rws)`). The loss carries its OWN squared width (`sq_loss_width`, Huber: elbow²), committed by the
strategy from the seed partition's Student-t scale and **frozen** — `update_nuisance!` is a no-op.

Two rules hold for every weight it writes:

- a datum whose squared residual is not finite (an out-of-reach point, an
  infinite Sampson distance, a NaN) weighs 0 under every shape — the shape's
  own weight there is 1 (the Gaussian) or NaN, either of which would make
  the cost Σwᵢrᵢ² non-finite and stop the iteration at its seed;
- `restricted = true` restricts the weights to the scorer's consensus set (the state's `consensus`, the mask its
  seed rebuilt from the scorer's workspace, `consensus_mask!`): a datum outside it weighs 0 and is no inlier.
  `locally_optimize!(L, ::Irls{GaussianShape}, …)` restricts: least squares is not robust, so the Gaussian refit
  sees the inliers only (LO-RANSAC's least squares on the inliers). Unrestricted, every datum weighs its shape's
  weight.
"""
struct LossPlainWeights{L <: DeployedLoss} <: AbstractWeightPolicy
    loss::L            # shape + (efficiency_constant, ŝ²); `sq_loss_width` = efficiency_constant²·ŝ², never stored
    restricted::Bool   # whether the weights are restricted to the scorer's consensus set (the state's `consensus`)
end
LossPlainWeights(loss::DeployedLoss) = LossPlainWeights(loss, false)

# Whether datum `i` may weigh at all: its residual (squared or not: only its
# finiteness is read) finite, and inside the consensus set when one is given.
@inline _weighs(::Nothing, sq_r, _i) = isfinite(sq_r)
@inline _weighs(consensus::BitVector, sq_r, i) = isfinite(sq_r) & @inbounds(consensus[i])

# (VGC's weight-policy reading contract on these policies — the readings take the run's state: local_optimization.jl,
# beside `PosteriorIrlsState`.)


# This package's strategies (the core ones, Irls and Triggs, are
# VisualGeometryToolkitCore's STRATEGY_TAGS).
#   type                 tag                      path   scale          family   label                     shape              parametric
const _LO_REGISTRY = (
    # Every identity fact of the terminal placement is its inner strategy's
    # (local_optimization.jl, beside CountedLO).
    (TerminalLO,          "terminal_lo",           nothing, nothing,     nothing, nothing,                  nothing,           false),
)

"""
    OPTIMIZATION_STRATEGY_TAGS

The optimization-strategy registry (VisualGeometryToolkitCore's `TagRegistry`):
TOML tag → strategy type or loss-parametric family — VisualGeometryToolkitCore's
`STRATEGY_TAGS` (`"irls"`, `"triggs"`) merged with this package's
(`"terminal_lo"`, built by `@lo_registry`) and `"none"` → `nothing` (no local
optimization). The tag is `snake_case` of the type's name; retired tags name
their successor.
"""
const OPTIMIZATION_STRATEGY_TAGS = merge(STRATEGY_TAGS, @lo_registry _LO_REGISTRY defaults = _TOML_DEFAULTS["optimization_strategy"] retired = ("no_local_optimization" => "none",) none = true)
