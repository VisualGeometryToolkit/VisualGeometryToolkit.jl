@testitem "LikelihoodRatioSelection: the most likely of several seeded local optimizations" begin
    using Test, StableRNGs, StaticArrays
    using VisualGeometryToolkitCore: solve, RefineProblem, MsacScoring, Irls, TLSShape, HomographyMat, HomographyMap, PerspectiveMap, correspondences,
        found_model, RefineKind, estimator_kind, StudentTUniformScoring, Predictive, JeffreysPrior, FlatLabelPrior
    using VisualGeometryToolkitEstimation: VisualGeometryToolkitEstimation, LikelihoodRatioSelection, LocalOptimization, HomographyProblem

    rng = StableRNG(5)
    H = SMatrix{3, 3, Float64}(1.02, 0.01, 1.0e-5, -0.02, 0.98, 2.0e-5, 3.0, -2.0, 1.0)
    apply = PerspectiveMap() ∘ HomographyMap(H)
    src = [SVector(640 * rand(rng), 480 * rand(rng)) for _ in 1:100]
    tgt = [i <= 80 ? apply(x) + 0.5 * SVector(randn(rng), randn(rng)) : SVector(640 * rand(rng), 480 * rand(rng))
           for (i, x) in enumerate(src)]
    f = HomographyProblem(correspondences(src, tgt))
    lo = LocalOptimization(Irls{TLSShape}(); scoring = MsacScoring(f; threshold = 3.0))
    good = HomographyMat{Float64}(Tuple(H))
    bad = HomographyMat{Float64}(Tuple(SMatrix{3, 3, Float64}(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 60.0, -40.0, 1.0)))

    @test estimator_kind(LikelihoodRatioSelection(lo)) === RefineKind()
    rg = solve(RefineProblem(f, good), lo)
    for (starts, kept) in (((bad, good), 2), ((good, bad), 1))
        r = solve(RefineProblem(f, starts), LikelihoodRatioSelection(lo))
        @test r.metadata.selected == kept
        @test r.u == rg.u                                          # the good start's refine is kept, in either order
        @test length(r.metadata.candidates) == 2 && r.metadata.candidates[kept].u == rg.u
    end
    # a tie keeps the first: two identical starts
    @test solve(RefineProblem(f, (good, good)), LikelihoodRatioSelection(lo)).metadata.selected == 1
    @test_throws ArgumentError solve(RefineProblem(f, ()), LikelihoodRatioSelection(lo))
    @test LikelihoodRatioSelection(lo) == LikelihoodRatioSelection(lo; stop_on_failed_first = false, undecided_keeps_later = false)

    # stop_on_failed_first: a first start whose refine finds no model ends the selection, the later starts not refined.
    # A seeded refine finds no model only when its seed cannot be scored: a predictive scorer on a degenerate consensus
    # (every point on one line: no solver covariance)
    line = [SVector(640 * t, 2.0 + 480 * t) for t in range(0, 1; length = 50)]
    fl = HomographyProblem(correspondences(line, [apply(x) for x in line]))
    lol = LocalOptimization(Irls{TLSShape}(); scoring = StudentTUniformScoring{Predictive}(fl, 5.0; scale_prior = JeffreysPrior(), label_prior = FlatLabelPrior()))
    @test !found_model(solve(RefineProblem(fl, good), lol))
    r = solve(RefineProblem(fl, (good, good)), LikelihoodRatioSelection(lol))
    @test r.metadata.selected == 0 && length(r.metadata.candidates) == 2              # off (the default): every start refined
    r = solve(RefineProblem(fl, (good, good)), LikelihoodRatioSelection(lol; stop_on_failed_first = true))
    @test r.metadata.selected == 0 && length(r.metadata.candidates) == 1 && !found_model(r)
    @test r.retcode == r.metadata.candidates[1].retcode                               # the first's record
    rs = solve(RefineProblem(f, (bad, good)), LikelihoodRatioSelection(lo; stop_on_failed_first = true))   # a found first
    @test rs.metadata.selected == 2 && rs.u == rg.u && length(rs.metadata.candidates) == 2

    # undecided_keeps_later: the later replaces unless kept − later ≥ 0, so a NaN difference keeps the later; on numbers,
    # the default rule (a strictly higher score replaces, the first on a tie)
    replaces = VisualGeometryToolkitEstimation._replaces
    scored(q) = (; metadata = (; quality = q))
    default, undecided = LikelihoodRatioSelection(lo), LikelihoodRatioSelection(lo; undecided_keeps_later = true)
    for (kept, later, by_default, by_undecided) in ((1.0, 2.0, true, true), (2.0, 1.0, false, false), (1.0, 1.0, false, false),
                                                     (Inf, 1.0, false, false), (1.0, Inf, true, true), (-Inf, 1.0, true, true),
                                                     (NaN, 1.0, false, true), (1.0, NaN, false, true),
                                                     (Inf, Inf, false, true), (-Inf, -Inf, false, true), (NaN, NaN, false, true))
        @test replaces(default, scored(later), scored(kept)) == by_default
        @test replaces(undecided, scored(later), scored(kept)) == by_undecided == !(kept - later >= 0)
    end
    # on found models with numeric scores both rules keep the same candidate
    for starts in ((bad, good), (good, bad), (good, good))
        @test solve(RefineProblem(f, starts), undecided).metadata.selected == solve(RefineProblem(f, starts), default).metadata.selected
    end
end
