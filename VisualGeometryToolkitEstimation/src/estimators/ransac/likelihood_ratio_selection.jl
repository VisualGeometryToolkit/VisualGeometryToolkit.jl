# =============================================================================
# LikelihoodRatioSelection — the refine of several starts, the most likely kept
# =============================================================================

"""
    LikelihoodRatioSelection(refine::LocalOptimization; stop_on_failed_first = false, undecided_keeps_later = false)

A [`RefineKind`](@extref VisualGeometryToolkitCore.RefineKind): model selection between refines. Each candidate start
of `solve(RefineProblem(f, (θ₁, θ₂, …), p), LikelihoodRatioSelection(refine))` is refined by the SAME seeded local
optimization, `solve(RefineProblem(f, θᵢ, p), refine)`, in start order, so the candidates' scores at their optima are
one scorer's (their difference a log-likelihood ratio for a marginal scorer). The kept candidate is the found model of
highest score (`metadata.quality` of its local optimization), the first on a tie: a later candidate replaces an earlier
only by a strictly higher score. With no found model the first candidate's record is returned, `selected = 0`.

Two options, each off by default (the rule above):

- `stop_on_failed_first`: a first candidate whose refine finds no model ends the selection: the later starts are not
  refined, `metadata.candidates` holds the first's result alone and `selected = 0` (a seed whose own refine fails is
  kept as the caller's, and its alternatives are not tried).
- `undecided_keeps_later`: a later candidate replaces the kept one unless the kept score minus the later's is `≥ 0`,
  so a comparison the scores leave undecided (their difference NaN: a NaN score, or equal infinite scores) keeps the
  later candidate. On scores whose difference is a number it is the rule above (a strictly higher score replaces).

The result is the kept refine's (`u`, termination record, `rms`, `n`, `resid`) with `metadata = (; candidates,
selected)`: every refined candidate's own result (recorded by the front end, in start order) and the kept one's index.
A caller that rules on the candidates (a branch that refined back into another's basin) reads them there. Every
candidate is a model of the problem's family; a candidate set is a tuple.
"""
struct LikelihoodRatioSelection{A <: LocalOptimization} <: AbstractEstimationAlgorithm
    refine::A
    stop_on_failed_first::Bool
    undecided_keeps_later::Bool
end
LikelihoodRatioSelection(refine::LocalOptimization; stop_on_failed_first::Bool = false, undecided_keeps_later::Bool = false) =
    LikelihoodRatioSelection(refine, stop_on_failed_first, undecided_keeps_later)
estimator_kind(::LikelihoodRatioSelection) = RefineKind()

# Whether candidate `r` replaces the kept candidate `kept` (both found models)
_replaces(alg::LikelihoodRatioSelection, r, kept) =
    alg.undecided_keeps_later ? !(kept.metadata.quality - r.metadata.quality >= 0) : r.metadata.quality > kept.metadata.quality

function __solve(prob::RefineProblem{<:AbstractRansacProblem, <:Tuple}, alg::LikelihoodRatioSelection)
    isempty(prob.u0) && throw(ArgumentError("LikelihoodRatioSelection: no candidate start"))
    refined(θ) = solve(RefineProblem(prob.f, θ, prob.p), alg.refine)
    if alg.stop_on_failed_first
        r1 = refined(first(prob.u0))
        found_model(r1) || return FitResult(r1.u, r1.retcode, r1.stop_rule, r1.stats, r1.rms, r1.n,
                                            (; candidates = (r1,), selected = 0); resid = r1.resid)
        rs = (r1, map(refined, Base.tail(prob.u0))...)
    else
        rs = map(refined, prob.u0)
    end
    i = 0
    for (k, r) in enumerate(rs)
        found_model(r) || continue
        (i == 0 || _replaces(alg, r, rs[i])) && (i = k)
    end
    r = rs[max(i, 1)]
    return FitResult(r.u, r.retcode, r.stop_rule, r.stats, r.rms, r.n, (; candidates = rs, selected = i); resid = r.resid)
end
