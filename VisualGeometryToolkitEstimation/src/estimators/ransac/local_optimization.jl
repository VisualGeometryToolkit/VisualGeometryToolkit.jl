# =============================================================================
# The local-optimization strategies' contract methods — VisualGeometryToolkitCore's
# `locally_optimize!(L, lo, problem, θ, cs, buf, scoring)` for the strategies
# the core hosts — the null strategy and the static M-estimator `Irls{K}` — and
# the posterior-weight iteration they and LocalOptimizationDoneRight's
# posterior-IRLS arms (the Student-t + uniform IRLS, Barron-adaptive) run on.
# =============================================================================
#
# On entry (the contract): `residuals(buf)` holds θ's residuals and
# `consensus_mask(buf)` the consensus set `cs` of the score that just ran on
# `buf`; `consensus_order(scoring, scoring_workspace(buf))[1:inlier_count(cs)]`
# is that set and `scale_s2(cs)` its Student-t scale. A method may overwrite
# `buf`'s residuals, scores and mask; on exit the mask is the set the returned
# model was refit on. It refines only — the loop re-scores and keeps the
# incumbent.
# =============================================================================

# No local optimization is `nothing`: VisualGeometryToolkitCore's
# `locally_optimize!(L, ::Nothing, …)` returns the model unchanged (`:no_lo`).

# =============================================================================
# The posterior-weight iteration via the generic BlockCoordinateDescent loop
# =============================================================================

# The model block of a `PosteriorIrlsMethod` is a bound, named callable —
# `model_update(refine_ws, problem, θ, weights) -> θ′` (`nothing` = the solve
# failed) — so WHAT the iteration does to the model is a value of the method,
# not a second method type: the weighted refit of every posterior-IRLS LO arm,
# or the model held while the noise model is fitted to its fixed residuals.

"""
    WeightedRefine()

The model update of a [`PosteriorIrlsMethod`](@ref) that REFITS the model under
the current weights: `refine!(refine_ws, problem, θ, weights)` — the problem's own
weighted solve (its chart LM). The RANSAC local optimization's, and the default.
"""
struct WeightedRefine end
(::WeightedRefine)(refine_ws, problem, θ, weights) = refine!(refine_ws, problem, θ, weights)

"""
    KeepModel(tol)
    KeepModel(; tol)

The model update of a [`PosteriorIrlsMethod`](@ref) that HOLDS the model: it
returns `θ` unchanged, so an iteration moves only the noise model (the
nuisance, then the E-step) — EM of the Student-t + uniform mixture on the
model's fixed residuals. The iteration's cost is then the mixture negative
log-likelihood (`mixture_nll`), which that EM never raises, and the loop
converges once an iteration lowers it by no more than `tol` relative.
"""
Base.@kwdef struct KeepModel
    tol::Float64
    KeepModel(tol::Real) = new(VgtkCore.checked_float(tol, isfinite(tol) && tol >= 0, "KeepModel: tol must be finite and ≥ 0"))
end
(::KeepModel)(_refine_ws, _problem, θ, _weights) = θ

# The stop rule of a `PosteriorIrlsMethod` is a value of the method too, selected in
# the EM's table (`stop`, [`STOP_TAGS`](@ref)): the incumbent's cost, or the change
# of the parameters.

"""
    NoImprovementStop()

The stop rule of a [`PosteriorIrlsMethod`](@ref) that ends the iteration once
an iteration fails to lower the INCUMBENT's cost
([`StopWhenNoImprovement`](@ref): from the second iteration under
[`WeightedRefine`](@ref), the cost Σ wᵢrᵢ²; from the first under
[`KeepModel`](@ref), the mixture NLL at its `tol`), and returns the incumbent.
The RANSAC local optimization's rule, and `[residual_mixture.config]`'s. TOML tag
`"no_improvement"`.
"""
struct NoImprovementStop end

"""
    ParameterChangeStop(rtol)
    ParameterChangeStop(; rtol)

The stop rule of a [`PosteriorIrlsMethod`](@ref) that ends the iteration once
an iteration moves the parameters by less than `rtol` RELATIVE,
`‖p − p_old‖ / ‖p_old‖ < rtol` with `p` the problem's
[`change_parameters`](@ref) of the iterate, and returns the LAST iterate. For a
fixed-point iteration with no fixed objective to track — one that re-linearizes
its residuals at every iterate ([`DivisionCameraFit`](@ref)), where the cost of one
iteration is not comparable to the next. TOML tag `"parameter_change"`.
"""
Base.@kwdef struct ParameterChangeStop
    rtol::Float64
    ParameterChangeStop(rtol::Real) =
        new(VgtkCore.checked_float(rtol, isfinite(rtol) && rtol >= 0, "ParameterChangeStop: rtol must be finite and ≥ 0"))
end

"""
    change_parameters(problem, θ) -> AbstractVector

The parameters of the model `θ` that [`ParameterChangeStop`](@ref) compares
between iterations — a problem's own measure of how far an iteration moved its
model ([`DivisionCameraFit`](@ref)'s: the focal length and the division coefficients,
pixels). The default is the model's `parameter_vector`.
"""
change_parameters(_problem, θ) = parameter_vector(θ)

"""
    StopWhenParameterChangeLess(rtol)

`(Success, ParameterChange)` once the last iteration moved the problem's
[`change_parameters`](@ref) by less than `rtol` relative to their previous
value, [`CONTINUE`](@extref VisualGeometryToolkitCore.CONTINUE) before. The criterion of [`ParameterChangeStop`](@ref).
"""
struct StopWhenParameterChangeLess <: StoppingCriterion
    rtol::Float64
end
function stop_reason(c::StopWhenParameterChangeLess, state, method, prob, θ, θ_old, iter)
    p, p_old = change_parameters(prob, θ), change_parameters(prob, θ_old)
    Δ = sqrt(sum(abs2(a - b) for (a, b) in zip(p, p_old))) / max(sqrt(sum(abs2, p_old)), eps())
    return Δ < c.rtol ? (ReturnCode.Success, ParameterChange) : CONTINUE
end
# A failed model block (θ = `nothing`) is `StopWhenSolveFailed`'s to end.
stop_reason(::StopWhenParameterChangeLess, state, method, prob, ::Nothing, θ_old, iter) = CONTINUE

"""
    PosteriorIrlsMethod(model_update, stop, seed)

The block-coordinate method of the posterior-weight iteration (VGC
`BlockCoordinateDescent`), configuration only: the model block is `model_update(refine_ws, problem, θ,
robust_weight(state.rws))` ([`WeightedRefine`](@ref) or [`KeepModel`](@ref)); the residuals block is the
problem's distances; the nuisance and weight blocks are the likelihood's; `stop` the stop rule and the result
([`NoImprovementStop`](@ref): the incumbent, the RANSAC local optimization's; [`ParameterChangeStop`](@ref): the last
iterate); `seed` the seeding policy its `init_state!` applies — the consensus set of a [`ScoredProblem`](@ref)
([`posterior_irls!`](@ref)), a fit's own seed. A [`MixtureEmConfig`](@ref) states `model_update` and `stop` in its
table.

Its state, a `PosteriorIrlsState`, OWNS the posterior (the `PosteriorWeightState` the nuisance and weight blocks
move) and the residual buffers; the `BlockCoordinateDescent` cache that runs the method owns the state (read with
`solver_state`), and `reinit!(c, θ; f, alg)` re-seeds it in place. The workspace the model block refits on is the
problem's ([`ScoredProblem`](@ref)'s `refine`; none for a fit's problem).
"""
struct PosteriorIrlsMethod{U, S, D} <: AbstractBlockCoordinateMethod
    model_update::U
    stop::S
    seed::D
end


"""
    ScoredProblem(problem, cs::ConsensusSet, buf::ScoreBuffers, scoring, refine)

The data a block-coordinate local optimization starts from, as the problem of its `BlockCoordinateDescent`: the
family `problem`, the consensus set `cs` of the score that just ran on `buf` (whose residuals, mask and scorer
workspace hold that score), the scorer `scoring`, and `refine`, the local optimizer's refit workspace (`LoBuffers`'
`refine`) the model block refits on. Read by field. A method's `init_state!` seeds from it (the posterior-weight
iteration's [`consensus_posterior!`](@ref); LocalOptimizationDoneRight's score-matched ascent and mixture lifts).
Freshness contract: `cs` must come from the most recent score on `buf`.
"""
struct ScoredProblem{P, B <: ScoreBuffers, S, R}
    problem::P
    cs::ConsensusSet
    buf::B
    scoring::S
    refine::R
end

"""
    consensus_posterior!(pws::PosteriorWeightState, problem, cs::ConsensusSet, buf::ScoreBuffers, scoring, a::Float64)
        -> pws

The Student-t + uniform posterior of the consensus set `cs`, re-seeded in place on `pws` (a run's state's posterior;
its buffers at least `data_size(problem)` long), at the uniform outlier half-width `a` — the ONE
seeding of every local optimization that starts from the posterior (the
posterior-weight iteration, [`posterior_irls!`](@ref); LocalOptimizationDoneRight's
mixture lifts). Freshness contract: `cs` must come from the most recent score
on `buf`; its consensus order is read from the scorer's workspace. The seed
model's residuals are already in `buf`, so squaring them into the posterior
buffer avoids a redundant mahalanobis_distances!() sweep. The Student-t scale contributes
one extra DOF on top of the minimal sample size (ν = (k − m)·dg). A datum whose
squared residual is not finite weighs 0 (robust weight and inlier posterior: Core's
E-step, `seed_posterior!`).
"""
function consensus_posterior!(pws::PosteriorWeightState, problem, cs::ConsensusSet, buf::ScoreBuffers, scoring, a::Float64)
    check_fresh(cs, buf)
    n = data_size(problem)
    square_distances!(sq_distances(pws), buf.residuals, n)
    return seed_posterior!(
        pws, sq_distances(pws), n, minimal_sample_size(problem) + 1, inlier_count(cs);
        order = consensus_order(scoring, buf.scoring_ws),
        prior = scale_prior(scoring),
        log_two_outlier_halfwidth = log(2 * a),
        codimension = codimension(problem)
    )
end

"""
    required_outlier_halfwidth(scoring) -> Float64

The uniform outlier model a posterior-weight fit needs: the scorer's
`outlier_halfwidth`, refused (`ArgumentError`) when the scorer has none.
"""
required_outlier_halfwidth(scoring) = required_outlier_halfwidth(outlier_halfwidth(scoring), scoring)
required_outlier_halfwidth(a::Float64, _scoring) = a
required_outlier_halfwidth(::Nothing, scoring) = throw(
    ArgumentError(
        "$(nameof(typeof(scoring))) has no uniform outlier model (outlier_halfwidth); a " *
            "posterior-weight local optimization needs one — score with a scorer that has it"
    )
)

# -----------------------------------------------------------------------------
# The weight policies' blocks on the posterior-weight iteration's state (the policies are configuration,
# scoring_glue.jl; what they move is the run's `PosteriorIrlsState`)
# -----------------------------------------------------------------------------

function update_nuisance!(state::PosteriorIrlsState, lh::PosteriorLikelihood)
    update_scale!(state.rws, state.n, lh.scale_update)
    update_nu!(state.rws, state.n, lh.nu_update)
    update_inlier_prior!(state.rws, state.n, lh.prior_update)
    return nothing
end
# The E-step is VisualGeometryToolkitCore's: a datum whose squared residual is not finite
# (Inf or NaN) gets robust weight and inlier posterior 0 there (Core's posterior weights, its E-step `update_weights!`).
update_weights!(state::PosteriorIrlsState, lh::PosteriorLikelihood) = (update_weights!(state.rws, state.n); nothing)
current_s2(::PosteriorLikelihood, state::PosteriorIrlsState) = s_hat_sq(state.rws)   # the posterior's ŝ² (VGC `Recorded`)

update_nuisance!(::PosteriorIrlsState, ::LossPlainWeights) = nothing   # scale FROZEN at the seed
current_s2(lh::LossPlainWeights, ::PosteriorIrlsState) = scale_s2(lh.loss)   # the scale the loss runs at (VGC `Recorded`)
function update_weights!(state::PosteriorIrlsState, lh::LossPlainWeights)
    rws = state.rws
    # Read the shape and its width ONCE. `sq_loss_width` is
    # `efficiency_constant²·ŝ²`, computed from the two stored slots, so calling it
    # per point re-multiplies every iteration for a value that is frozen by definition.
    shape = loss_shape(lh.loss)
    width2 = sq_loss_width(lh.loss)
    w, sq = robust_weight(rws), sq_distances(rws)
    consensus = state.consensus
    @inbounds for i in 1:state.n
        s = sq[i]
        w[i] = _weighs(consensus, s, i) ? weight(shape, s, width2) : 0.0
    end
    return nothing
end

# --- VGC's weight-policy reading contract, on the run's state ---------------
# Both policies weigh in the SAME `PosteriorWeightState` buffers (the state's), and WHICH
# quantity `robust_weight(rws)` holds depends on the policy: the mixture fills it with
# `inlier_posterior * u`, `LossPlainWeights` overwrites it with the loss's psi(r)/r.
# That is precisely why these are typed verbs and not a field access.
inlier_weight(::PosteriorLikelihood, state::PosteriorIrlsState) = view(inlier_weight(state.rws), 1:state.n)
robust_weight(::PosteriorLikelihood, state::PosteriorIrlsState) = view(robust_weight(state.rws), 1:state.n)

# An M-estimator: one weight does both jobs. `inlier_weight(rws)` on this state is STALE
# seed data — never read it here.
inlier_weight(::LossPlainWeights, state::PosteriorIrlsState) = view(robust_weight(state.rws), 1:state.n)
robust_weight(::LossPlainWeights, state::PosteriorIrlsState) = view(robust_weight(state.rws), 1:state.n)

# There is no membership to threshold, so `is_inlier` states the loss's own
# rule — but only a loss that REDESCENDS has a rule to state. VGC publishes
# that axis as `bounded(shape)`, so route through it rather than naming the
# exceptions one at a time:
#
#   bounded == true  (Welsch, GM, TLS, …) — inside the loss width frozen by the strategy
#     (`sq_loss_width`, from the seed partition's Student-t scale).
#   bounded == false (l2 AND Huber)       — nothing is rejected, so every
#     point counts. Their width is a placeholder that the frozen-scale
#     machinery needs only to stay generic over the loss; l2 is deployed at
#     `1.0` and Huber's elbow bounds the quadratic CORE, not the influence.
#     Thresholding r² against either would invent a consensus set in whatever
#     units the problem happens to use — 1 px² for a homography, ~1 rad² for a
#     calibrated essential.
#
# `bounded(lh.loss)` folds at compile time (the shape is a type parameter),
# so this costs nothing at runtime and — unlike a per-shape exemption method —
# cannot go stale when a shape is added.
#
# A datum that cannot weigh (`_weighs`: a non-finite residual, or outside the
# consensus set the state holds) is no inlier under any shape.
function is_inlier(lh::LossPlainWeights, state::PosteriorIrlsState, i::Integer)
    s = @inbounds sq_distances(state.rws)[i]
    return _weighs(state.consensus, s, i) && (!bounded(lh.loss) || s <= sq_loss_width(lh.loss))
end

# -----------------------------------------------------------------------------
# The seeding policies of a `PosteriorIrlsMethod` (its `seed` field): what its `init_state!` seeds the posterior,
# the residuals and the incumbent from. A seed that runs a policy's nuisance and weight blocks names that policy.
# -----------------------------------------------------------------------------

# The RANSAC local optimization's (a `ScoredProblem`): the consensus set's posterior at the outlier half-width, and
# — a frozen-width policy `reweigh` (`nothing`: the posterior's own) — that policy's weights in place of the seed's.
struct _ConsensusSeed{W}
    reweigh::W
    outlier_halfwidth::Float64
end
# The state's model type and residual storage: a scored problem's are its family's model type (the storage boundary's
# `convert`: a labeled alias of an unlabeled seed is held as that type) and its score's storage; a fit's, the guess's
# type and Float64.
_irls_state_type(prob::ScoredProblem, _θ₀) = PosteriorIrlsState{model_type(typeof(prob.problem)), eltype(prob.buf.residuals)}
_irls_state_type(_prob, θ₀) = PosteriorIrlsState{typeof(θ₀), Float64}

# The problem the blocks read, and the refit workspace the model block hands `refine!` (a fit's problem has none).
_inner(prob::ScoredProblem) = prob.problem
_inner(prob) = prob
_refine_ws(prob::ScoredProblem) = prob.refine
_refine_ws(_prob) = nothing

# The state of a run: built on fresh buffers (`init` and the one-shot solve), seeded in place by the method's seed
# (`reinit!`); a recorded seed's state recorded (VGC's `Recorded`, re-seeded in place by VGC; a DivisionCameraFit
# verbose fit's).
# (No seed reads the run's stops: the posterior-weight iteration lays nothing out over its budget.)
init_state!(m::PosteriorIrlsMethod, prob, θ₀, stops) =
    _recorded(m.seed, init_state!(_irls_state_type(prob, θ₀)(), m, prob, θ₀, stops))
init_state!(state::PosteriorIrlsState, m::PosteriorIrlsMethod, prob, θ₀, _stops) = _seed!(state, m, m.seed, prob, θ₀)
_recorded(_seed, state) = state

# The buffers at the run's data size (the posterior's at `n`, the residuals' at `nr`): a no-op on reuse at one size.
function _size_buffers!(state::PosteriorIrlsState, n::Int, nr::Int = n)
    rws = state.rws
    resize!(robust_weight(rws), n); resize!(inlier_weight(rws), n); resize!(sq_distances(rws), n)
    resize!(state.residuals, nr); resize!(state.best_residuals, nr)
    state.n = n; state.α[] = 2.0
    return state
end
# The incumbent at the seed `θ₀`, its cost the seed's.
function _reset_incumbent!(state::PosteriorIrlsState{M}, θ₀, cost) where {M}
    state.best = _with_cost(M, θ₀, cost)
    state.current_cost = Float64(cost)
    state.improved = false
    return state
end

# The consensus seed: the set's posterior on the state's buffers, at the cost Σ wᵢ·rᵢ² of its weights, a zero-weight
# term exactly 0 (`weighted_rss`: an excluded point may carry a ±Inf residual, and 0·Inf = NaN would poison the cost,
# the best-tracking and the stop rule). The residuals are copied into the state's buffers: `update_residuals!` mutates
# `state.residuals` in place each iteration, and `best_residuals` is the incumbent's. A frozen-width policy then
# replaces the seed weights before the first solve: its nuisance block, then its weight block, and the cost re-seeded
# under those weights so the best-tracking/stop rule compares like with like.
function _seed!(state::PosteriorIrlsState, _m::PosteriorIrlsMethod, seed::_ConsensusSeed, prob::ScoredProblem, θ₀)
    (; problem, cs, buf, scoring) = prob
    n = data_size(problem)
    _size_buffers!(state, n, length(buf.residuals))
    state.consensus = _lo_consensus(seed.reweigh, cs, buf, scoring)
    rws = consensus_posterior!(state.rws, problem, cs, buf, scoring, seed.outlier_halfwidth)
    cost = weighted_rss(robust_weight(rws), sq_distances(rws), n)
    copyto!(state.residuals, buf.residuals)
    copyto!(state.best_residuals, buf.residuals)
    _reset_incumbent!(state, θ₀, cost)
    _reweigh!(state, seed.reweigh)
    return state
end
_reweigh!(::PosteriorIrlsState, ::Nothing) = nothing
function _reweigh!(state::PosteriorIrlsState{M}, lh::AbstractWeightPolicy) where {M}
    update_nuisance!(state, lh)
    update_weights!(state, lh)
    cost = weighted_rss(robust_weight(state.rws), sq_distances(state.rws), state.n)
    state.best = _with_cost(M, state.best.value, cost)
    state.current_cost = cost
    return nothing
end

# The seed's cost: the mixture NLL of a held model's fixed residuals (`KeepModel`), else Σ wᵢrᵢ² of the seed weights.
_seed_cost(::PosteriorIrlsMethod{KeepModel}, rws::PosteriorWeightState, r, n::Int) = mixture_nll(rws, r, n)
_seed_cost(::PosteriorIrlsMethod, rws::PosteriorWeightState, _r, n::Int) = weighted_rss(robust_weight(rws), sq_distances(rws), n)

update_model!(state::PosteriorIrlsState, method::PosteriorIrlsMethod, problem, θ) =
    method.model_update(_refine_ws(problem), _inner(problem), θ, robust_weight(state.rws))

function update_residuals!(state::PosteriorIrlsState{M, T}, method::PosteriorIrlsMethod, problem, θ) where {M, T}
    n = state.n
    mahalanobis_distances!(state.residuals, _inner(problem), θ)
    rws = state.rws
    square_distances!(sq_distances(rws), state.residuals, n)
    state.current_cost = weighted_rss(robust_weight(rws), sq_distances(rws), n)
    return nothing
end

function post_iteration!(state::PosteriorIrlsState, method::PosteriorIrlsMethod, prob, θ, iter)
    state.best, state.improved = keep_best(state.best, θ, state.current_cost)
    state.improved && copyto!(state.best_residuals, state.residuals)
    return nothing
end

# Converged when an iteration fails to lower the incumbent cost (the first
# iteration always runs a second). A pure query of the verdict
# `post_iteration!` stored.
stopping_criterion(::PosteriorIrlsMethod) = StopWhenNoImprovement(1, 2)
current_cost(state::PosteriorIrlsState) = state.current_cost

# The model HELD: the cost is the mixture NLL at the noise model the iteration
# just reached (after its nuisance and E-step), the incumbent is the held model
# at that cost, and the verdict is whether the NLL fell by more than `tol`
# relative. The residuals never move, so there is nothing to copy.
function post_iteration!(state::PosteriorIrlsState{M}, method::PosteriorIrlsMethod{KeepModel}, prob, θ, iter) where {M}
    nll = mixture_nll(state.rws, state.residuals, state.n)
    previous = state.best.cost
    state.improved = previous - nll > method.model_update.tol * abs(previous)
    state.current_cost = nll
    state.best = _with_cost(M, θ, nll)
    return nothing
end
# (the incumbent's rule: a parameter change, held model or not, is the method below — one method each, no ambiguity)
stopping_criterion(::PosteriorIrlsMethod{KeepModel, NoImprovementStop}) = StopWhenNoImprovement(1, 1)

# Under a held model the no-improvement stop is the mixture NLL falling by ≤ `tol` (its `StopWhenNoImprovement` is a
# cost-decrease test): its record's rule.
_no_improvement_rule(::PosteriorIrlsMethod{KeepModel}) = CostDecrease

block_coordinate_result(state::PosteriorIrlsState, method::PosteriorIrlsMethod, prob, θ, code::ReturnCode.T, final_iter, rule::StopRule) =
    lo_estimate(state.best.value, code, rule; iterations = final_iter)

# The parameter-change rule: its criterion, and the LAST iterate as the result (on
# a failed model block, `(Failure, NonFinite)`, the last model the model block produced).
stopping_criterion(m::PosteriorIrlsMethod{<:Any, ParameterChangeStop}) = StopWhenParameterChangeLess(m.stop.rtol)
block_coordinate_result(::PosteriorIrlsState, method::PosteriorIrlsMethod{<:Any, ParameterChangeStop}, prob, θ, code::ReturnCode.T, final_iter, rule::StopRule) =
    lo_estimate(θ, code, rule; iterations = final_iter)

"""
    posterior_irls!(likelihood::AbstractWeightPolicy, L::LoBuffers, problem, model, cs::ConsensusSet,
                    buf::ScoreBuffers, scoring, a::Float64; max_iter) -> FitResult

THE posterior-weight iteration of every posterior-IRLS local optimization:
seeded from the consensus set `cs` of the score that just ran on `buf` (its
order reused, no fresh sort) at the uniform outlier half-width `a`, then
VisualGeometryToolkitCore's `BlockCoordinateDescent` with a
[`PosteriorIrlsMethod`](@ref) on the problem's weighted refit ([`ScoredProblem`](@ref): the run's data and `L`'s
refit workspace). A strategy contributes only its weight policy `likelihood` (configuration):

- [`PosteriorLikelihood`](@ref): the Student-t + uniform posterior,
  self-scaling — its seed weights are the posterior's own;
- any other policy (a frozen-width loss, [`LossPlainWeights`](@ref)) REPLACES
  the seed weights before the first solve: its `update_nuisance!` then
  `update_weights!`, and the cost re-seeded under those weights.

Under every policy a datum whose squared residual is not finite at the seed
weighs 0, and each weight refresh (`update_weights!`) gives 0 to a datum whose
residual has become non-finite, so one out-of-reach point cannot make the seed's
cost Σwᵢrᵢ² infinite and stop the iteration there. A refit that puts a datum
still weighed out of reach costs Inf and is not accepted.

The run is `L`'s kept block-coordinate cache ([`lo_cache!`](@ref)): its state, which owns the posterior and the
residual buffers, is built once per cache type and re-seeded per call. The best iterate's residuals are handed back
to `buf` (`residuals_current = true`), so the loop skips a redundant mahalanobis_distances!() sweep.

A local-optimization contract step: a strategy author calls it inside a `locally_optimize!` method, never a user.
"""
function posterior_irls!(
        likelihood::AbstractWeightPolicy, L::LoBuffers, problem, model, cs::ConsensusSet, buf::ScoreBuffers, scoring,
        a::Float64; max_iter::Int
    )
    seed = _ConsensusSeed(_reweigh(likelihood), a)
    alg = BlockCoordinateDescent(PosteriorIrlsMethod(WeightedRefine(), NoImprovementStop(), seed); likelihood)
    c = lo_cache!(L, RefineProblem(ScoredProblem(problem, cs, buf, scoring, L.refine), model), alg;
                  stops = StopAfterIteration(max_iter))
    result = solve!(c)
    copyto!(buf.residuals, solver_state(c).best_residuals)
    return lo_estimate(result.u, result.retcode, result.stop_rule; iterations = result.stats.nsteps, residuals_current = true)
end
# The policy whose weights replace the consensus seed's: none for the posterior (its seed weights are its own).
_reweigh(::PosteriorLikelihood) = nothing
_reweigh(lh::AbstractWeightPolicy) = lh

"""
    locally_optimize!(L, lo::Irls, problem, model, cs, buf, scoring) -> FitResult

Static M-estimation on the posterior-weight iteration ([`posterior_irls!`](@ref)):
VGC's `weight` on the loss the width mode deploys (`lo_loss`), frozen
([`LossPlainWeights`](@ref)). The seed state's outlier model is the scorer's
when it has one; any finite value serves otherwise (MSAC), since the frozen
weights replace the seed's before the first solve.

A datum whose squared residual is not finite weighs 0 under every shape.
`Irls{GaussianShape}` (least squares, which no outlier may enter) weighs only
the scorer's consensus set `cs` — `consensus_mask!(buf, scoring)`, the first
`inlier_count(cs)` of the scorer's `consensus_order` — at unit weight: the
LO-RANSAC refit on the inliers. The robust shapes weigh every datum.
"""
function locally_optimize!(
        L::LoBuffers, lo::Irls, problem, model,
        cs::ConsensusSet, buf::ScoreBuffers, scoring
    )
    lh = LossPlainWeights(lo_loss(lo, cs, scoring, buf), _restricted(lo))
    return posterior_irls!(lh, L, problem, model, cs, buf, scoring, something(outlier_halfwidth(scoring), 1.0);
                           max_iter = lo.max_iter)
end

# Whether a strategy's weights are restricted to the scorer's consensus set: least squares' are, a robust shape's
# weigh every datum.
_restricted(::Union{Irls, Triggs}) = false
_restricted(::Union{Irls{GaussianShape}, Triggs{GaussianShape}}) = true

# The data a strategy's (or a seed's policy's) weights are restricted to: the scorer's consensus set for a restricted
# one, every datum otherwise. The mask is rebuilt from the scorer's own workspace (`consensus_mask!`) rather than read
# as it stands: a caller that scored with `mask = false` leaves the previous score's mask in `buf` under a fresh epoch,
# which `check_fresh` cannot see.
_lo_consensus(lo::Union{Irls, Triggs}, cs::ConsensusSet, buf::ScoreBuffers, scoring) =
    _restricted(lo) ? _consensus_mask(cs, buf, scoring) : nothing
_lo_consensus(lh::LossPlainWeights, cs::ConsensusSet, buf::ScoreBuffers, scoring) =
    lh.restricted ? _consensus_mask(cs, buf, scoring) : nothing
_lo_consensus(_reweigh, _cs, _buf, _scoring) = nothing
function _consensus_mask(cs::ConsensusSet, buf::ScoreBuffers, scoring)
    check_fresh(cs, buf)
    return consensus_mask(consensus_mask!(buf, scoring))
end

"""
    lo_cache!(L::LoBuffers, prob::RefineProblem, alg; stops) -> cache

The local optimizer's kept cache of `alg` on `prob` (a `BlockCoordinateDescent` run of a strategy: the
posterior-weight iteration's, LocalOptimizationDoneRight's lifts and ascents), one per cache type: `init(prob, alg;
stops)` at the first call of its type, then `reinit!(cache, prob.u0; f = prob.f, alg, stops)` — the cache's state
(the run's buffers, owned by the cache) re-seeded in place — so a strategy's reuse allocates nothing. Typed by what
`init` returns (inferred), so `solve!` of it is type-stable. A workspace built for one solve, or pre-allocated by type
(`lo_workspace`), keeps none of its own: the task's (VGC's `task_buffers`). The cache is valid until the next call of
its type on the same workspace or task.

A local-optimization contract step: a strategy author calls it inside a `locally_optimize!` method, never a user.
"""
function lo_cache!(L::LoBuffers, prob::RefineProblem, alg; stops)
    C = Core.Compiler.return_type(_init_lo_cache, Tuple{typeof(prob), typeof(alg), typeof(stops)})
    return _lo_cache!(_kept_caches(L), C, prob, alg, stops)::C
end
_init_lo_cache(prob, alg, stops) = init(prob, alg; stops)
_kept_caches(L::LoBuffers) = L.bcd === nothing ? task_buffers(IdDict{Any, Any}, IdDict{Any, Any}, :vgtk_lo_caches) : L.bcd
function _lo_cache!(kept::IdDict{Any, Any}, ::Type{C}, prob, alg, stops) where {C}
    c = get(kept, C, nothing)
    c === nothing && return (kept[C] = _init_lo_cache(prob, alg, stops))::C
    return reinit!(c::C, prob.u0; f = prob.f, alg, stops)
end

# =============================================================================
# CountedLO — instrumentation around any local-optimization strategy
# =============================================================================

"""
    CountedLO(inner::AbstractOptimizationStrategy)

Instrumentation wrapper: counts the `locally_optimize!` invocations (`calls[]`)
and the iterations they report (`iterations[]`, the sum of
`r.stats.nsteps`), and records each invocation's termination in
`call_records`, one `FitResult` per call holding its termination record: its
`retcode`, `stop_rule`, `stats` (`stats.nsteps` its iterations), `rms` and `n`,
with no model, residuals or metadata (`u`, `resid` and `metadata` are `nothing`: a
local optimization's own result aliases its cache's buffers, so it is not kept).
It answers every hook the RANSAC loop, the scorer
composition check, the reporting and an external refit read on a strategy
exactly as `inner` does — its `RefitFamily`, placement and external-refit
bracket included — so a run with `CountedLO(inner)` returns the model a run
with `inner` returns. An external refit (`external_refit!`) is forwarded
uncounted. It is not a registered strategy (no TOML tag): it carries counters,
not configuration. A counter is shared by every run that is handed the same
wrapper — the counters are `Threads.Atomic{Int}` and `call_records` is appended
under a lock, so runs on several threads (a threaded sweep over pairs) add up
exactly (the records then in the threads' order); build a fresh one per
experiment, and read `call_records` once its runs have returned.
"""
struct CountedLO{L <: Union{Nothing, AbstractOptimizationStrategy}} <: AbstractOptimizationStrategy
    inner::L
    calls::Threads.Atomic{Int}
    iterations::Threads.Atomic{Int}
    call_records::Vector{FitResult{Nothing, Nothing, Nothing, Nothing, Nothing, Nothing}}
    call_records_lock::ReentrantLock
end
CountedLO(inner::Union{Nothing, AbstractOptimizationStrategy}) =
    CountedLO(inner, Threads.Atomic{Int}(0), Threads.Atomic{Int}(0),
              FitResult{Nothing, Nothing, Nothing, Nothing, Nothing, Nothing}[], ReentrantLock())

function locally_optimize!(L, lo::CountedLO, problem, model, cs::ConsensusSet, buf::ScoreBuffers, scoring)
    r = locally_optimize!(L, lo.inner, problem, model, cs, buf, scoring)
    Threads.atomic_add!(lo.calls, 1)
    Threads.atomic_add!(lo.iterations, r.stats.nsteps)
    @lock lo.call_records_lock push!(lo.call_records, FitResult(nothing, r.retcode, r.stop_rule, r.stats, r.rms, r.n, nothing))
    return r
end

VgtkCore.with_width(lo::CountedLO, w) =
    CountedLO(VgtkCore.with_width(lo.inner, w), lo.calls, lo.iterations, lo.call_records, lo.call_records_lock)
# the solve's stop settings reach the counted strategy; the counters are kept
with_stops(lo::CountedLO, stops) =
    CountedLO(with_stops(lo.inner, stops), lo.calls, lo.iterations, lo.call_records, lo.call_records_lock)
with_stops(lo::CountedLO, ::Nothing) = lo
VgtkCore.lo_label(lo::CountedLO) = VgtkCore.lo_label(lo.inner)
# A counter around a terminal placement is terminal, and counts the terminal call (its `locally_optimize!` counts, then forwards).
lo_placement(lo::CountedLO) = lo_placement(lo.inner)

# =============================================================================
# TerminalLO — the terminal placement (scoring_glue.jl); every hook is inner's
# =============================================================================
#
# The loop never calls `locally_optimize!` with a `TerminalLO` (its race runs
# `nothing`, its terminal call `inner`); a seeded `LocalOptimization`
# does, and runs `inner`.

locally_optimize!(L, lo::TerminalLO, problem, model, cs::ConsensusSet, buf::ScoreBuffers, scoring) =
    locally_optimize!(L, lo.inner, problem, model, cs, buf, scoring)
VgtkCore.with_width(lo::TerminalLO, w) = TerminalLO(VgtkCore.with_width(lo.inner, w))
with_stops(lo::TerminalLO, stops) = TerminalLO(with_stops(lo.inner, stops))
with_stops(lo::TerminalLO, ::Nothing) = lo
VgtkCore.lo_label(lo::TerminalLO) = VgtkCore.lo_label(lo.inner) * " (terminal)"

# =============================================================================
# The two wrappers' identity hooks — every one is `inner`'s
# =============================================================================
#
# What the loop, the composition check and the reporting read on a strategy
# (workspace, width, scale interface, loss family, path, marker), answered for
# `CountedLO` and `TerminalLO` alike by their `inner`; each wrapper's own
# methods above (`locally_optimize!`, `with_width`, `lo_label`, `lo_placement`)
# are where they differ.
const _WrappedLO = Union{CountedLO, TerminalLO}
# The strategy a wrapper runs (its refit workspace is the inner strategy's).
_unwrap_strategy(lo) = lo
_unwrap_strategy(lo::_WrappedLO) = _unwrap_strategy(lo.inner)
lo_workspace(::Type{P}, ::Type{T}, lo::_WrappedLO, n::Int) where {P <: AbstractRansacProblem, T} =
    lo_workspace(P, T, lo.inner, n)
lo_width(lo::_WrappedLO) = lo_width(lo.inner)
strategy_loss(::Type{<:CountedLO{L}}) where {L} = strategy_loss(L)
strategy_loss(::Type{<:TerminalLO{L}}) where {L} = strategy_loss(L)
VgtkCore.optimization_path(lo::_WrappedLO) = VgtkCore.optimization_path(lo.inner)
VgtkCore.scale_interface(lo::_WrappedLO) = VgtkCore.scale_interface(lo.inner)
VgtkCore.loss_family(lo::_WrappedLO) = VgtkCore.loss_family(lo.inner)
VgtkCore.lo_marker(lo::_WrappedLO) = VgtkCore.lo_marker(lo.inner)
# The refit family and the external-refit bracket (VGC `lo_contract.jl`): an
# external strategy (PoseLib's LM/LZ arms) wrapped is routed, prepared and
# refined as `inner` is, so the wrapper returns the model `inner` returns.
# `CountedLO` counts `locally_optimize!` only: an external refit is forwarded
# uncounted. (A fixed noise scale reaches the `LossWidth` method through VGC's
# `FixedS2` default.)
VgtkCore.RefitFamily(lo::_WrappedLO) = VgtkCore.RefitFamily(lo.inner)
VgtkCore.external_workspace(lo::_WrappedLO, problem, frame, scoring) =
    VgtkCore.external_workspace(lo.inner, problem, frame, scoring)
VgtkCore.prepare_external!(ws, lo::_WrappedLO, problem, θ, width, scoring) =
    VgtkCore.prepare_external!(ws, lo.inner, problem, θ, width, scoring)
VgtkCore.external_refit!(ws, lo::_WrappedLO, problem, θ, width::LossWidth, scoring) =
    VgtkCore.external_refit!(ws, lo.inner, problem, θ, width, scoring)
