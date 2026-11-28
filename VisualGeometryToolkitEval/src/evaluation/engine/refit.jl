# =============================================================================
# evaluation/engine/refit.jl — one refit layer for every local optimizer.
#
# `RefitFamily(lo)` (VisualGeometryToolkitCore's Holy trait) routes a strategy to its
# execution path; `guarded_refit` is the single seed-fallback + non-finite-
# fallback + timing bracket; `refit_imc!` is the one call every consumer
# (budget selectors, LO matrices, the basin ladder) makes. Written against the
# contracts only:
#
#   NativeRefit   — the default: the strategy runs in VisualGeometryToolkitEstimation's
#                   production `LocalOptimization` (VisualGeometryToolkitCore's
#                   `locally_optimize!`), seeded by the refit scoring at the
#                   refit's own outlier half-width — the caller's scoring
#                   TEMPLATE rebuilt `with_width(template, OutlierHalfwidth(nat′))`.
#                   Its loss width comes from its width mode (the consensus
#                   scale), or from an absolute scale `s2` the caller supplies
#                   (`with_width(lo, fixed_width(lo, s2))`).
#   ExternalRefit — a third-party solver's model → model refine at an absolute
#                   loss width, through the same front end: a `LocalOptimization`
#                   cache of the external strategy (VisualGeometryToolkitEstimation's;
#                   `init` builds the refiner's per-pair `external_workspace`,
#                   `reinit!` runs `prepare_external!`, `solve!` the bracketed
#                   `external_refit!`): PoseLib's truncated refiners, the adaptive-width
#                   arm (LocalOptimizationDoneRight), RansacLib's classical LO (a paper
#                   project's).
# =============================================================================

"""
    ScoreGuarded(inner::AbstractOptimizationStrategy)

LO-RANSAC best-so-far monotonicity wrapper for IRLS-family arms.
The inner LO runs unchanged, but the refined model is kept only if its SELECTION score (the
same marginal that seeded it) does not drop below the seed's
(VisualGeometryToolkitEstimation's `score_guard`). It preserves score monotonicity while
the optimizer descends a different objective.

Its `RefitFamily` and the external-refit bracket (`external_workspace`,
`prepare_external!`, `external_refit!`) are `inner`'s, as on
VisualGeometryToolkitEstimation's `CountedLO` and `TerminalLO`: a guarded external
arm is routed, prepared and refined as the bare arm. The guard is
`score_guard` on the native path, so an external refit is forwarded unguarded.
"""
struct ScoreGuarded{L<:AbstractOptimizationStrategy} <: AbstractOptimizationStrategy
    inner::L
end
VgtkCore.RefitFamily(g::ScoreGuarded) = RefitFamily(g.inner)
VgtkCore.external_workspace(g::ScoreGuarded, problem, frame, scoring) =
    external_workspace(g.inner, problem, frame, scoring)
VgtkCore.prepare_external!(ws, g::ScoreGuarded, problem, θ, width, scoring) =
    prepare_external!(ws, g.inner, problem, θ, width, scoring)
# (A fixed noise scale reaches the `LossWidth` method through VGC's `FixedS2` default.)
VgtkCore.external_refit!(ws, g::ScoreGuarded, problem, θ, width::LossWidth, scoring) =
    external_refit!(ws, g.inner, problem, θ, width, scoring)
# the solve's stop settings reach the guarded strategy (VisualGeometryToolkitCore's `with_stops`)
VgtkCore.with_stops(g::ScoreGuarded, stops) = ScoreGuarded(with_stops(g.inner, stops))
VgtkCore.with_stops(g::ScoreGuarded, ::Nothing) = g
# Identity + interface traits are forwarded to the guarded strategy.
VgtkCore.optimization_path(g::ScoreGuarded) = optimization_path(g.inner)
VgtkCore.scale_interface(g::ScoreGuarded) = scale_interface(g.inner)
VgtkCore.loss_family(g::ScoreGuarded) = loss_family(g.inner)
VgtkCore.lo_label(g::ScoreGuarded) = lo_label(g.inner)
VgtkCore.lo_marker(g::ScoreGuarded) = lo_marker(g.inner)
_unwrap_lo(lo::Union{Nothing, AbstractOptimizationStrategy}) = lo
_unwrap_lo(lo::ScoreGuarded) = lo.inner
_is_guarded(::Union{Nothing, AbstractOptimizationStrategy}) = false
_is_guarded(::ScoreGuarded) = true

"""
    NativeAxis

The native width axes, `Union{OutlierHalfwidth, LossWidth}` (VisualGeometryToolkitCore
`WidthAxis`): what a selector grid, a selection sweep or a refiner's own native
lives on. `EfficiencyConstant()` is a width parameterization, never a native.
"""
const NativeAxis = Union{OutlierHalfwidth, LossWidth}

"""
    consumed_axis(lo) -> NativeAxis

The native axis refiner `lo` consumes, by its refit family: a native refiner
its scoring outlier half-width (`OutlierHalfwidth()`), an external one its
truncated loss's width (`LossWidth()`).
"""
consumed_axis(lo::Union{Nothing, AbstractOptimizationStrategy}) = consumed_axis(RefitFamily(lo), lo)   # `nothing` (no LO): the native loop's
consumed_axis(::NativeRefit, lo) = OutlierHalfwidth()
consumed_axis(::ExternalRefit, lo) = LossWidth()
# VisualGeometryToolkitEstimation's wrappers and ScoreGuarded consume what their
# inner strategy does (a strategy may state its own axis, not only its family's)
consumed_axis(lo::Union{CountedLO, TerminalLO, ScoreGuarded}) = consumed_axis(lo.inner)

"""
    consumed_native(lo, axis::NativeAxis, native::Real;
                    operating_efficiency_constant = OPERATING_EFFICIENCY_CONSTANT, d_g) -> Float64

The native width THIS refiner consumes ([`consumed_axis`](@ref)), given a
selector grid value `native` on native axis `axis`. Same-axis is identity;
cross-axis converts at the `operating_efficiency_constant` crossover
(VisualGeometryToolkitCore `outlier_halfwidth_to_loss_width` /
`loss_width_to_outlier_halfwidth`) for residual codimension `d_g`
(`codimension(problem_type)`: 1 for E/F, 2 for H).
"""
consumed_native(lo, axis::NativeAxis, native::Real;
                operating_efficiency_constant::Real = OPERATING_EFFICIENCY_CONSTANT, d_g::Integer) =
    _convert_native(axis, consumed_axis(lo), Float64(native), Float64(operating_efficiency_constant), Int(d_g))
_convert_native(::A, ::A, x, operating_efficiency_constant, d_g) where {A<:NativeAxis} = x
_convert_native(::OutlierHalfwidth, ::LossWidth, x, operating_efficiency_constant, d_g) =
    outlier_halfwidth_to_loss_width(x; operating_efficiency_constant, d_g)
_convert_native(::LossWidth, ::OutlierHalfwidth, x, operating_efficiency_constant, d_g) =
    loss_width_to_outlier_halfwidth(x; operating_efficiency_constant, d_g)

"""
    guarded_refit(opt, score, on_fail) -> (err::Float64, lo_ns::Int64)

The seed-fallback + timing bracket.

- `opt() -> Union{Nothing, M}` — the bracketed optimizer call (data-in →
  result-out); `nothing` signals bail / no consensus / no model (the refit's
  record is read inside `opt`: `found_model(r)`, so a budget-capped refit's
  model counts). A refit failure is its record, never an exception: only an
  external refiner, a third-party solver, may throw, and its own `opt` catches
  it (`refit_imc!`'s external path). A NATIVE strategy that throws aborts the
  evaluation, by design: native strategies report failure through their
  retcodes, so an exception is a bug and must surface.
- `score(m::M) -> Float64` — GT scoring of the refined model, NOT timed.
  A non-finite score falls back to `on_fail` (a GT-free decision: the refit
  produced an unusable model).
- `on_fail` policy is the caller's (`refit_imc!`'s fallback): budget/producer supply the seed's error
  (LO-RANSAC invariant — refinement never worsens the running best); the
  basin ladder supplies `NaN` (a failed refit did not travel).
- `lo_ns` spans exactly `opt()`.
"""
function guarded_refit(opt::F, score::G, on_fail::Float64) where {F,G}
    t0 = time_ns()
    m = opt()
    lo_ns = Int64(time_ns() - t0)
    m === nothing && return (on_fail, lo_ns)
    e = Float64(score(m))
    return (isfinite(e) ? e : on_fail, lo_ns)
end

"""
    refit_imc!(ctx::PairCtx, lo, seed, nat′::Float64;
               scoring = ctx.scoring, on_fail = nothing, refit_on = PoolFrameProblem(),
               s2 = nothing) -> (imc::Float64, lo_ns::Int64)

Refine the seed model `seed` with strategy `lo` at ITS native parameter `nat′`
(see [`consumed_native`](@ref)) and return the refined model's imc error [deg]
plus the bracketed optimizer wall-clock.

- `scoring` (NativeRefit): the scoring TEMPLATE the refit is seeded under,
  rebuilt at `nat′` (`with_width(scoring, OutlierHalfwidth(nat′))`) — the
  context's refit template by default; `ctx.solo_scoring` for an
  absolute-width (solo) refit.
- `on_fail`: value on optimizer bail / non-finite refit. Default = the seed's
  own imc (never-worsen); the ladder supplies `NaN`.
- `refit_on`: the problem a native refit runs on, [`PoolFrameProblem`](@ref)`()` (`ctx.ep`, the pose-only
  pool-frame problem) or [`ReprojectionBundle`](@ref)`()` (`ctx.bp`, the Schur reprojection bundle).
- `s2`: an externally supplied squared scale — the one conduit for a
  non-consensus width:
  * NativeRefit: the strategy is deployed at the absolute width
    `with_width(lo, fixed_width(lo, s2))` (its efficiency constant at the scale
    `√s2`) — the role-isolated controls (solo CV, oracle-scale controls, the
    anchoring ablation). The seed sweep still runs; only the LO's width moves.
  * ExternalRefit: the fixed scale `FixedS2(s2)` replaces `nat′` (by default
    the loss width `√s2`).
"""
function refit_imc!(ctx::PairCtx, lo::Union{Nothing, AbstractOptimizationStrategy}, seed, nat′::Float64;
                    scoring = ctx.scoring, on_fail = nothing, refit_on::RefitProblem = PoolFrameProblem(),
                    s2 = nothing)
    fallback = on_fail === nothing ? model_imc(seed, ctx) : Float64(on_fail)
    refit_imc!(ctx, RefitFamily(lo), lo, seed, nat′, scoring, fallback, refit_on, s2)
end

"""
    refit_imc!(ctx, family::RefitFamily, lo, seed, nat′, scoring, fallback, refit_on, s2)
        -> (imc::Float64, lo_ns::Int64)

The execution path of one `RefitFamily` (VisualGeometryToolkitCore's Holy trait:
`NativeRefit`, `ExternalRefit`). [`refit_imc!`](@ref)`(ctx, lo, seed, nat′; …)`
resolves the keywords and calls this with `RefitFamily(lo)`. A new strategy
plugs in through the contracts (`locally_optimize!`, or `external_refit!`
with its `external_workspace`), never by a method here.
"""
function refit_imc!(ctx, ::NativeRefit, lo, seed, nat′, scoring, fallback, refit_on, s2)
    scoring === nothing && throw(ArgumentError(
        "refit_imc!: a native refit needs a scoring template (build_pair_ctx(…; scoring))"))
    prob = _refit_problem(ctx, refit_on)
    alg = _refit_algorithm(lo, with_width(scoring, OutlierHalfwidth(nat′)), s2 === nothing ? nothing : Float64(s2))
    # One cache per (problem variant, scoring template, algorithm type, seed type), built once per pair outside the
    # bracket and `reinit!`'d per call with the call's seed and algorithm (the scorer at its width): the workspace is
    # reused, as SciML's `init`/`reinit!`/`solve!`.
    key = (refit_on, _template_tag(ctx, scoring), typeof(alg), typeof(seed))
    cache = get!(() -> init(RefineProblem(prob, seed), alg), ctx.lo_ws, key)
    # Function barrier: the cache arrives abstractly typed; inside `_native_refit_imc` it is concrete, so the local
    # optimization specializes statically per (problem, scoring, LO) triple.
    _native_refit_imc(cache, seed, alg, m -> model_imc(m, ctx), fallback, lo)
end

# The cache-key tag of a refit's scoring template: the context's refit
# template, its solo template, or another (keyed by its value at unit width).
# A scorer's workspace may depend on its configuration (the marginal's log Γ
# table on its prior), so templates never share one.
_template_tag(ctx, scoring) =
    scoring === ctx.scoring ? :refit :
    scoring === ctx.solo_scoring ? :solo :
    Symbol(:sc, hash(with_width(scoring, OutlierHalfwidth(1.0))))

# The native refit's algorithm: `lo` (its guard as `score_guard`) under the scorer `sc`, at the absolute squared scale
# `s2` when one is given (`with_width(lo, fixed_width(lo, s2))`; no LO has no width to fix).
function _refit_algorithm(lo, sc, s2::Union{Nothing, Float64})
    lo_run = _unwrap_lo(lo)
    lo_run = (s2 === nothing || lo_run === nothing) ? lo_run : with_width(lo_run, fixed_width(lo_run, s2))
    return LocalOptimization(lo_run; scoring = sc, score_guard = _is_guarded(lo))
end

# The bracketed call: the pair's cache pointed at this seed and algorithm, solved; the model read before the cache's
# next solve! overwrites what its result aliases. A native local optimization records its failures (no model: its
# record), so nothing is caught: a native strategy's throw is a bug and aborts the evaluation.
function _native_refit_imc(cache, seed, alg, imcf::F, fallback::Float64, lo) where {F}
    opt = () -> (r = solve!(reinit!(cache, seed; alg)); found_model(r) ? r.u : nothing)
    guarded_refit(opt, imcf, fallback)
end

# --- ExternalRefit: the solver's own model → model refine at an absolute loss
# width — the refiner's own native `nat′`, or a fixed scale `FixedS2(s2)` when
# the caller supplies one (by default the loss width `√s2`; an adaptive arm
# reads the scale itself) — through the front end: the pair's `LocalOptimization`
# cache of the strategy (`init` once per (scoring template, algorithm type, seed
# type), its `external_workspace` on the pair's frame), `reinit!` per call with the
# call's seed, width and algorithm (the refiner's `prepare_external!`, a
# consensus-scale bootstrap, OUTSIDE the bracket), `solve!` the bracketed refit.
# A preparation that declines the seed makes no refit (the record of a local
# optimization that did not run): neither timed nor counted.
function refit_imc!(ctx, ::ExternalRefit, lo, seed, nat′, scoring, fallback, refit_on, s2)
    width = s2 === nothing ? LossWidth(Float64(nat′)) : FixedS2(Float64(s2))
    alg = LocalOptimization(_unwrap_lo(lo); scoring)   # a guard is a native refit's: an external refit runs unguarded
    key = (:external, _template_tag(ctx, scoring), typeof(alg), typeof(seed))
    cache = get!(() -> init(RefineProblem(ctx.ep, seed, (; frame = ctx.geom)), alg; width), ctx.lo_ws, key)
    _external_refit_imc(cache, seed, alg, width, m -> model_imc(m, ctx), fallback, lo)
end
function _external_refit_imc(cache, seed, alg, width, imcf::F, fallback::Float64, lo) where {F}
    reinit!(cache, seed; alg, width)
    made = Ref(true)
    # a third-party solver may throw: its throw, and only its, is a fallback (with a warning)
    opt = () -> try
        r = solve!(cache)
        made[] = _refit_made(r)
        found_model(r) ? r.u : nothing
    catch e
        @warn "external refine ($(nameof(typeof(lo)))) failed (fallback applied)" exception = e
        nothing
    end
    e, ns = guarded_refit(opt, imcf, fallback)
    return made[] ? (e, ns) : (fallback, Int64(0))
end
# Whether an external refit ran: its preparation declined the seed is the record of no refit (`u = nothing`,
# `(InitialFailure, NoRule)`, no iteration; VisualGeometryToolkitEstimation's `LocalOptimization`).
_refit_made(r) = !(r.u === nothing && r.retcode === ReturnCode.InitialFailure && r.stop_rule === NoRule && r.stats.nsteps == 0)

# --- An ABSOLUTE loss width `w` (the solo validations, the loss-width tuning
# columns): a native refiner sweeps its seed at `nat′` under the context's solo
# template and runs at `with_width(lo, fixed_width(lo, w²))` (its scale
# multiple at the scale `w` — the unit-multiple strategy runs at exactly `w`);
# an external refiner refines at `w` itself.
_width_refit_imc!(ctx, ::NativeRefit, lo, seed, w::Float64, nat′::Float64; kw...) =
    refit_imc!(ctx, lo, seed, nat′; scoring = ctx.solo_scoring, s2 = w^2, kw...)
_width_refit_imc!(ctx, ::ExternalRefit, lo, seed, w::Float64, nat′::Float64; kw...) =
    refit_imc!(ctx, lo, seed, w; kw...)

# -----------------------------------------------------------------------------
# The refit half-width INSIDE a RANSAC loop (live end-to-end runs; any loop that
# hands its LO a scoring, e.g. an absolute-pose race)
# -----------------------------------------------------------------------------
"""
    RefitHalfwidth(lo, outlier_halfwidth, scoring_of)
    RefitHalfwidth(lo, outlier_halfwidth, template::AbstractScoring)

`lo` refitting under the refit scoring at ITS OWN outlier half-width instead of
the selection's: the in-loop form of the refit layer's native port
(`refit_imc!`'s `nat′`). The self-scaled arms (Stu-tU IRLS, BCD)
read their half-width from the scoring the loop hands them, so inside a RANSAC
loop they would otherwise refit at the SELECTION half-width — not the refit
half-width their sequential CV tuned at the fixed a*. `scoring_of(problem)`
builds the refit scoring; the template form is `with_width(template,
OutlierHalfwidth(outlier_halfwidth))`.

In the loop, each call re-scores the model under the refit scoring in the
loop's own buffers and runs the loop's own Phase-2 step on that consensus set
(VisualGeometryToolkitEstimation's `rescore_and_optimize!`): at `outlier_halfwidth` =
the selection's it is the score the loop just ran, so the wrapped arm
reproduces the bare arm exactly. The refined model goes back to the loop, which
re-scores it under the SELECTION scoring and keeps it only if it beats the
incumbent.
"""
struct RefitHalfwidth{L <: AbstractOptimizationStrategy, F} <: AbstractOptimizationStrategy
    lo::L
    outlier_halfwidth::Float64
    scoring_of::F
    function RefitHalfwidth(lo::L, outlier_halfwidth::Real, scoring_of::F) where {L <: AbstractOptimizationStrategy, F <: Function}
        isfinite(outlier_halfwidth) && outlier_halfwidth > 0 ||
            throw(ArgumentError("RefitHalfwidth: the refit outlier half-width must be finite and positive, got $outlier_halfwidth"))
        return new{L,F}(lo, Float64(outlier_halfwidth), scoring_of)
    end
end
# `template` is any scoring with an outlier half-width (`with_width(template,
# OutlierHalfwidth(a))`); the function form above is more specific.
function RefitHalfwidth(lo::AbstractOptimizationStrategy, outlier_halfwidth::Real, template)
    a = OutlierHalfwidth(Float64(outlier_halfwidth))::OutlierHalfwidth{Float64}
    sc = with_width(template, a)
    return RefitHalfwidth(lo, outlier_halfwidth, _ -> sc)
end
VgtkCore.lo_workspace(::Type{P}, ::Type{T}, r::RefitHalfwidth, n::Int) where {P <: AbstractRansacProblem, T} =
    lo_workspace(P, T, r.lo, n)
VgtkCore.with_stops(r::RefitHalfwidth, stops) = RefitHalfwidth(with_stops(r.lo, stops), r.outlier_halfwidth, r.scoring_of)
VgtkCore.with_stops(r::RefitHalfwidth, ::Nothing) = r
function VgtkCore.locally_optimize!(L, r::RefitHalfwidth, problem, model,
                                              ::ConsensusSet, buf::ScoreBuffers, _scoring)
    # Model-certain scoring only: the re-score scores the PLAIN model; a
    # predictive scoring would need its covariance-wrapped form.
    return rescore_and_optimize!(L, r.lo, problem, model, buf, r.scoring_of(problem))
end
