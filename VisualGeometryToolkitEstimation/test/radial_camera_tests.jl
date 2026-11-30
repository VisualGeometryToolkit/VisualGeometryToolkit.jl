# R22: contract test — the radial camera's lift protocol and refit step (`rows_provider`, `lift_*`, `refine!`)
@testitem "radial_camera" setup = [DivisionBoards, Contamination] begin
    using VisualGeometryToolkitCore: EstimationProblem, solve
    using VisualGeometryToolkitCore: inlier_mask
    import VisualGeometryToolkitCore as VgtkCore
    import VisualGeometryToolkitEstimation as VgtkEstimation
# RadialCameraProblem + Ransac on a RadialCameraProblem — the 1-D radial camera of one board
# (VGC RadialCamera: rows 1–2 of the plane homography, invariant to focal
# length and to radial distortion about the centre). Ground truth: a board
# under a pinhole K with the principal point at the image middle, then the
# division model applied about that middle — the radial camera is untouched
# by it, which is the whole point.
using Test
using StableRNGs
using StaticArrays, LinearAlgebra, Random
using FiniteDiff: FiniteDiff
using Statistics: median
using Rotations: RotXYZ
using VisualGeometryToolkitCore: center, radial_rows
using VisualGeometryToolkitEstimation
using VisualGeometryToolkitEstimation: RadialCameraProblem, mahalanobis_distances!, data_size, codimension
using VisualGeometryToolkitCore: refine!
using VisualGeometryToolkitCore: VisualGeometryToolkitCore, RadialCamera, radial_camera_5pt, constraint_with_jacobians
using VisualGeometryToolkitCore.Synthetic: projective_distance

# The 4000 × 3000 frame, its centre, and the board seen through a division lens
# about it (`radial_board`): the shared DivisionBoards.
const _CW, _CH = RADIAL_BOARD_FRAME
const _CC = RADIAL_BOARD_CENTER

# Radial cameras agree up to scale and sign: their rows' projective distance
# (1 − |cos∠| = d²/2, so d < √(2ε) is |cos∠| within ε of 1).
_pd(a::RadialCamera, b::RadialCamera) = projective_distance(radial_rows(a), radial_rows(b))

@testset "radial camera (RANSAC)" begin
    rng = StableRNG(7)
    P_gt, pairs, gt = radial_board(rng)
    p = RadialCameraProblem(pairs; center = _CC)
    @test data_size(p) == length(pairs) && codimension(typeof(p)) == 1
    # residuals of the truth: zero on inliers, large on outliers
    r = zeros(length(pairs))
    mahalanobis_distances!(r, p, P_gt)
    @test maximum(abs.(r[gt])) < 1.0e-6
    @test minimum(abs.(r[.!gt])) > 1.0
    # the minimal solve on five inliers reproduces the truth up to scale
    idx = findall(gt)[[1, 9, 25, 41, 73]]
    sols = VgtkEstimation.sample_models(p, idx)
    @test length(sols) == 1
    @test _pd(sols[1], P_gt) < sqrt(2 * 1.0e-8)
    # a collinear sample is refused, not returned
    col = [i for i in eachindex(pairs) if gt[i] && pairs[i].first[2] == -100.0][1:5]
    @test length(VgtkEstimation.sample_models(p, col)) == 0
    # the chart refit: from a perturbed seed, the inlier weights bring it back to the truth
    w = Float64.(gt)
    seed = RadialCamera{Float64}(radial_rows(P_gt) + 0.02 * norm(radial_rows(P_gt)) * SMatrix{2, 3, Float64, 6}(0.3, -0.5, 0.8, 0.1, -0.4, 0.6), center(P_gt))
    Pf = refine!(nothing, p, seed, w)
    @test Pf !== nothing && _pd(Pf, P_gt) < sqrt(2 * 1.0e-8)
    @test abs(norm(vec(radial_rows(Pf))) - 1) < 1.0e-12                          # homogeneous: unit norm, no entry pinned
    # the chart Jacobian against ForwardDiff on the residual rows
    ch = VgtkCore.minimal_manifold(seed)      # VGC's SphereManifold on vec(P)
    lm = VgtkEstimation.ChartLm(ch, p, sqrt.(w))
    @test VgtkCore.check_rows_jacobian(lm, SVector(0.01, -0.02, 0.005, 0.0, 0.015), data_size(p); atol = 1.0e-8)
    # RANSAC recovers the inlier set and the camera under distortion it never models
    est = solve(EstimationProblem(RadialCameraProblem(pairs; center = _CC)), Ransac(; scoring = VgtkCore.MsacScoring(RadialCameraProblem; threshold = 5.0)); rng = StableRNG(1))
    @test est !== nothing
    @test _pd(est.u, P_gt) < sqrt(2 * 1.0e-6)
    m = inlier_mask(est)
    @test count(m .& gt) >= count(gt) - 2 && count(m .& .!gt) == 0
    # with noise: still within the noise floor
    P_gt2, pairs2, gt2 = radial_board(StableRNG(3); σ = 0.3)
    est2 = solve(EstimationProblem(RadialCameraProblem(pairs2; center = _CC)), Ransac(; scoring = VgtkCore.MsacScoring(RadialCameraProblem; threshold = 5.0)); rng = StableRNG(2))
    @test est2 !== nothing
    r2 = zeros(length(pairs2)); mahalanobis_distances!(r2, RadialCameraProblem(pairs2; center = _CC), est2.u)
    @test median(abs.(r2[gt2])) < 0.5
    @test let r = solve(EstimationProblem(RadialCameraProblem(pairs[1:4]; center = _CC)), Ransac(); rng = StableRNG(446))
        (r.retcode, r.stop_rule) === (VgtkCore.ReturnCode.Failure, VgtkCore.TrialBudget) && r.stats.nsteps == 0 && r.u === nothing
    end
end

# The chart rows on the 5-dof complement chart (problems/manifold_providers.jl,
# VisualGeometryToolkitCore's rows contract): the chart Jacobian against central
# differences of the provider's own refresh along its retraction, and the
# deployed pipeline (RANSAC + the class default) recovering the truth under
# distortion. (The partition-anchored Welsch-HQ lift on this chart, the old
# default, is LocalOptimizationDoneRight's test.)
@testset "radial camera (chart rows)" begin
    using VisualGeometryToolkitEstimation: TLSShape, MinimalSolveProblem, ManifoldLiftProvider
    using VisualGeometryToolkitCore: Irls
    using VisualGeometryToolkitCore: rows_provider, lift_init, lift_refresh!, lift_jacobian!, lift_retract, lift_model, lift_residuals
    rng = StableRNG(11)
    P_gt, pairs, gt = radial_board(rng; σ = 0.2)
    p = RadialCameraProblem(pairs; center = _CC)
    @test p isa MinimalSolveProblem
    seed = RadialCamera{Float64}(radial_rows(P_gt) + 0.02 * norm(radial_rows(P_gt)) * SMatrix{2, 3, Float64, 6}(0.3, -0.5, 0.8, 0.1, -0.4, 0.6), center(P_gt))
    prov = rows_provider(p)
    @test prov isa ManifoldLiftProvider{<:Any, 5, 1}                # 5-dof chart, codim 1
    θ = lift_init(prov, seed)                                    # the chart (VGC SphereManifold on vec(P))
    @test abs(norm(vec(radial_rows(lift_model(prov, θ)))) - 1) < 1.0e-12
    @test _pd(lift_model(prov, θ), seed) < sqrt(2 * 1.0e-12)
    # residuals at the chart centre are the problem's own
    lift_refresh!(prov, θ)
    r = zeros(data_size(p)); VgtkCore.whitened_residuals!(r, p, seed)    # the signed rows (codim 1)
    @test maximum(abs.(lift_residuals(prov)[1:data_size(p)] - r)) < 1.0e-9
    lift_jacobian!(prov, θ)
    J = copy(VgtkCore.lift_rows(prov).J[1:data_size(p), :])
    lift_rows(v) = (lift_refresh!(prov, lift_retract(prov, θ, v)); lift_residuals(prov)[1:data_size(p)])
    Jc = FiniteDiff.finite_difference_jacobian(lift_rows, zero(SVector{5, Float64}), Val(:central))
    @test maximum(abs.(J - Jc)) < 1.0e-5 * max(1.0, maximum(abs.(Jc)))
    # the deployed pipeline: RANSAC + the class default
    est = solve(EstimationProblem(RadialCameraProblem(pairs; center = _CC)), Ransac(; scoring = VgtkCore.MsacScoring(RadialCameraProblem; threshold = 5.0)); rng = StableRNG(4))
    @test est !== nothing
    @test est.metadata.lo_retcode != VgtkCore.ReturnCode.Default                  # a local optimization ran
    rr = zeros(length(pairs)); mahalanobis_distances!(rr, p, est.u)
    @test median(abs.(rr[gt])) < 0.4
    @test count(inlier_mask(est) .& .!gt) == 0
    # the shipped default: the core's TLS IRLS, following the scorer
    @test VgtkEstimation._dflt_lo(VgtkEstimation.RadialCameraProblem) == Irls{TLSShape}()
end
end
