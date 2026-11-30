@testitem "quality_gates" begin
    import VisualGeometryToolkitCore as VgtkCore
# =============================================================================
# Quality gates — Aqua, ExplicitImports, JET (VisualGeometryToolkitCore's
# `test_quality_gates`, the stack's one statement of them)
# =============================================================================
#
# These are RATCHETS, not aspirations: every bound below is the value the
# package actually meets today, and each may only ever move DOWN. If a change
# trips one of these, the fix is the code, not the bound.
#
# Baselines (2026-10-05; first set 2026-09-03): Aqua clean (no piracy
# exemptions), 0 ambiguities involving an RVG method, 0 implicit imports, 0 stale explicit imports (no exemptions),
# 0 JET reports.
#
# `jet_bound = 0`: the last known report — `refine!(ws, ::LineFittingProblem,
# …)` union-splitting on a free struct parameter — went with the 2026-09-30
# cleanup. Never raise it.
# =============================================================================

using Test, Aqua, ExplicitImports, JET
using VisualGeometryToolkitCore
using VisualGeometryToolkitEstimation

VgtkCore.test_quality_gates(
    VisualGeometryToolkitEstimation;
    jet_bound = 0,
)
end

# Calling conventions (conventions/signatures.md): VisualGeometryToolkitCore's vendored argorder_check.jl — a type
# argument positional in slot (4), never a keyword (the class of `optimization_strategy_from_toml(class, table)`,
# `lo_from_toml(T, class, table)`, the `lo_resolve_efficiency_constant(T, K, class, v)` hook and the problem of
# `scoring_from_toml(problem, table)`; audit4 N1), no public function that mutates an argument without `!`. It finds
# nothing here, so there is no .argorder_allow; an allowlist, if one is ever needed, only shrinks.
@testitem "quality: calling conventions" begin
    using Test
    using VisualGeometryToolkitEstimation
    import VisualGeometryToolkitCore

    include(joinpath(pkgdir(VisualGeometryToolkitCore), "test", "argorder_check.jl"))
    allow = read_allowlist(joinpath(pkgdir(VisualGeometryToolkitEstimation), ".argorder_allow"))
    bad = [f for f in check(VisualGeometryToolkitEstimation) if (f[1], f[2]) ∉ allow]
    isempty(bad) || foreach(f -> @warn("argument-order finding", f), bad)
    @test isempty(bad)
end
