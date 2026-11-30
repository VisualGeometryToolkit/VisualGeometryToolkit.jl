# =============================================================================
# quality_tests.jl — static quality gates (Aqua + ExplicitImports + JET +
# calling conventions)
#
# Added in the 2026-07-29 release audit; ambiguity and import-owner gates
# added 2026-09-02. These gates keep the audits' wins from regressing: no
# stale deps, no piracy beyond the documented allowlist, no method
# ambiguities, no implicit or stale imports, and a JET report count that may
# only DECREASE. They check the package and its submodules. The extensions are
# separate root modules: the Makie extension (the one with real code) gets its
# own import check below, since nothing else loads Makie in the quality items.
#
# Three items: the shared gate skeleton (test_quality_gates), the calling
# conventions and the Makie extension's imports. A worker runs items in no
# fixed order, so a gate may run after
# an item that extended a package function for its fixtures — the gate's
# ambiguity filter handles that.
# =============================================================================

@testitem "quality: the estimation interface's declarations" begin
    using Test
    import VisualGeometryToolkitCore as VgtkCore
    found = VgtkCore.check_algorithm_traits(VisualGeometryToolkitCore)
    isempty(found) || foreach(println, found)
    @test isempty(found)
    # the gate finds what it is for: a default that is a find, an algorithm without a kind
    @eval module _TraitsProbe
        import VisualGeometryToolkitCore as VgtkCore
        struct NoKind <: VgtkCore.AbstractEstimationAlgorithm end
        struct Search <: VgtkCore.AbstractEstimationAlgorithm end
        VgtkCore.estimator_kind(::Search) = VgtkCore.FindKind()
        abstract type Probe end
        VgtkCore.default_algorithm(::VgtkCore.EstimationProblem{Probe}) = Search()
    end
    probe = VgtkCore.check_algorithm_traits(_TraitsProbe)
    @test any(contains("NoKind: no estimator_kind"), probe)
    @test any(contains("a find is never a default"), probe)
    # R16, R18: the solve methods follow the interface — no front-end method outside Core, a __solve for an owned
    # algorithm only, an `rng` only where the pair draws
    @eval module _SolveProbe
        import VisualGeometryToolkitCore as VgtkCore
        struct Closed <: VgtkCore.AbstractEstimationAlgorithm end
        VgtkCore.estimator_kind(::Closed) = VgtkCore.ClosedFormKind()
        abstract type Tag end
        VgtkCore.solve(::VgtkCore.EstimationProblem{Tag}, ::Closed) = nothing
        VgtkCore.__solve(::VgtkCore.EstimationProblem{Tag}, ::VgtkCore.DLT) = nothing
        VgtkCore.__solve(::VgtkCore.EstimationProblem{Tag}, ::Closed; rng = nothing) = nothing
    end
    probe_of_solves = VgtkCore.check_algorithm_traits(_SolveProbe)
    @test any(contains("R16: solve method"), probe_of_solves)
    @test any(contains("does not own that algorithm type"), probe_of_solves)
    @test any(contains("R18:"), probe_of_solves)
end

@testitem "quality: gates" begin
    import VisualGeometryToolkitCore as VgtkCore
    # The stack's one gate skeleton (VisualGeometryToolkitCore.test_quality_gates, the
    # QualityExt extension): Aqua, ExplicitImports, JET. VGC supplies only its own
    # bounds and allowlists; the history of each is kept here.
    using Test, Aqua, ExplicitImports, JET
    using CoordinateTransformations
    using GeometryBasics

    VgtkCore.test_quality_gates(
        VisualGeometryToolkitCore;
        # Piracy allowlist: deliberate glue extending CoordinateTransformations /
        # GeometryBasics constructors over owned semantics (canonical-frame maps,
        # covariant conic transforms). Each entry is a design decision documented
        # at its definition site — additions to this list require the same, and
        # every entry must clear at least one method.
        treat_as_own = [
            # This stack owns circle/rect SEMANTICS even though the types are
            # GeometryBasics'; the CT constructors are the canonical-frame-map
            # idiom documented in transforms/coord_maps.jl. (`Translation` left
            # this list 2026-09-21 with `ustrip(::Translation)`, its last method.)
            # `transform_deriv(::PerspectiveMap, X)` — the chain-rule leaf the
            # camera's imaging transform needs (cameras/projections.jl).
            CoordinateTransformations.PerspectiveMap,
            GeometryBasics.Point,
            GeometryBasics.HyperRectangle,
            # Circles. Aqua matches a type by its base name and `Circle` is only
            # an alias of `HyperSphere{2}`, so the entry must be `HyperSphere`: it
            # covers the Primitives circle operators (translate, scale, the
            # identity constructor) and the CT callables on circles, such as
            # `(lm::LinearMap)(::Circle)`.
            GeometryBasics.HyperSphere,
        ],
        # pnp_pixel_whitening: imported into the top module solely as the binding
        # VisualGeometryToolkitEstimation imports — unused here by design.
        # epipolar_map / FrameDependence: docstring-scope
        # imports into Cameras (used only by @ref cross-references; see the
        # import sites in cameras.jl).
        stale_ignore = (:pnp_pixel_whitening, :epipolar_map, :FrameDependence),
        # Not run here before the skeleton was shared, and it spawns a process.
        persistent_tasks = false,
        # RATCHET: may only go DOWN. Lower it whenever you fix some.
        # Baseline set 2026-07-29 at 25; lowered to 21 on 2026-09-02 (a real
        # UndefVarError in Synthetic.imc_pose_error fixed, three reports retired
        # with dead code); lowered to 19 on 2026-09-15 (the uncalled
        # zero-allocation path of the generic loop deleted, and its two stub
        # reports with it). RAISED to 21 on 2026-09-19 — the one exception, not a
        # regression: the weight-policy reading interface (`inlier_weight`,
        # `robust_weight`, `is_inlier`, `inlier_mask`) was hoisted into VGC for
        # VisualGeometryToolkitEstimation and RANSACScoringDoneRight, whose VGC defaults
        # each raise one report of the abstract-stub class. Lowered to 20 on
        # 2026-09-21 (the `_remap_sample` union split retired with a real bug).
        # 2026-09-22: KernelAbstractions LAUNCH reports are no longer counted
        # (filtered by signature inside the gate): 9 at the switch — the 4
        # AbstractBlockCoordinateMethod stubs (init_state!/update_model!/
        # is_converged/block_coordinate_result, implemented downstream), the 2
        # weight-policy defaults, the 2 solver-backend fallbacks
        # (homography_4pt/fundamental_7pt on AbstractSolverBackend — PoseLib.jl
        # adds the methods), the FramedImage `window::Any` split. Lowered to 8
        # on 2026-10-06: `is_converged` retired with the stopping criteria
        # (a method's `stopping_criterion` has a default, StopNever).
        # RAISED to 13 on 2026-10-09 with the K+ contracts (net +5, the count
        # of the package ANALYSED ALONE — an item that defines a test problem's
        # protocol methods in the same worker hides three of these): the two
        # weight-policy defaults are gone (−2) and seven reports arrived (+7).
        # Five are the abstract-stub class, with the code that moved here from
        # RANSACScoringDoneRight — the constraint-problem protocol
        # (`data_size`, `codimension` on an instance and on a type,
        # `constraint_with_jacobians`, implemented by each problem) and the
        # predictive scorers' optional `score!(…, ::Uncertain, …)` behind
        # `score_model!` — and two come from the new local-optimization contract
        # (`_loss_at`/`_width_s2` on `lo_width(lo) === missing`, the default of
        # an optimizer without a width mode, which has no method there). Lower
        # it as those go. LOWERED to 12 on 2026-11-10 (plan 1b Task 4b): the report
        # that went away is `FramedImage(::AbstractMatrix, ::AbstractRange)` (a union
        # split on `_rectified_view`'s untyped `window`, rectify.jl), gone once the
        # window is typed `HyperRectangle{2}`; measured with the package analysed
        # alone, 13 at 02dfb2ed and 12 after.
        jet_bound = 12,
        # No call splats a collection whose length is data (check_splat; Features 0.8.3's
        # `zip(map(_identity_fields, ids)...)`, one `zip` per capture size). Core's own sites were
        # fixed in 0.10; the monorepo holds no exception (no DUPLICATION.toml).
        splat = :enforce,
    )
end

@testitem "quality: calling conventions" begin
    # Julia's style-guide argument order and `!` naming, which
    # conventions/signatures.md makes binding for the stack: types
    # positional and out of the data's way, no precision keywords, no public
    # function that mutates an argument without `!`. The mechanical check is
    # package-cleanup's argorder_check.jl, vendored here (downstream packages
    # include it from `pkgdir(VisualGeometryToolkitCore)`); keep the two copies equal.
    # A finding is accepted only when .argorder_allow names it with its reason — the
    # allowlist only shrinks. It is empty today, so the file does not exist
    # (`read_allowlist` returns the empty set for a missing file). The mutation rule is a heuristic over direct calls;
    # the review in package-cleanup Phase 4a covers the rest.
    include(joinpath(pkgdir(VisualGeometryToolkitCore), "test", "argorder_check.jl"))
    allow = read_allowlist(joinpath(pkgdir(VisualGeometryToolkitCore), ".argorder_allow"))
    bad = [f for f in check(VisualGeometryToolkitCore) if (f[1], f[2]) ∉ allow]
    @test isempty(bad)
    isempty(bad) || foreach(f -> @warn("argument-order finding", f), bad)
end

# The check's own regression (audit6 E2): a keyword declared as an optional type, `Union{Nothing, Type}`, is a type
# keyword (TYPE-KEYWORD); a `Union` without a `Type` member is not, and a positional optional type is clean.
@testitem "quality: calling conventions flag an optional type keyword" begin
    using Test
    using VisualGeometryToolkitCore
    include(joinpath(pkgdir(VisualGeometryToolkitCore), "test", "argorder_check.jl"))
    m = Module(:ArgorderProbe)
    Core.eval(m, quote
        export typed_kw, optional_type_kw, optional_int_kw, positional_type
        typed_kw(x; problem::Type = Float64) = x
        optional_type_kw(x; problem::Union{Nothing, Type} = nothing) = x
        optional_int_kw(x; n::Union{Nothing, Int} = nothing) = x
        positional_type(P::Type, x) = x
    end)
    found = Set((f[1], f[2]) for f in check(m))
    @test (:typed_kw, "TYPE-KEYWORD") in found
    @test (:optional_type_kw, "TYPE-KEYWORD") in found
    @test !any(f -> f[1] === :optional_int_kw, found)
    @test !any(f -> f[1] === :positional_type, found)
end

@testitem "quality: Makie extension imports" begin
    # The plotting code (src/plotting/, included by the Makie extension) is
    # checked only when Makie is loaded, which no other quality item does; stale
    # imports there went unseen on CI until a reviewer ran the suite with Makie
    # in the environment (2026-10-17).
    using Test, ExplicitImports
    using Makie
    using VisualGeometryToolkitCore
    ext = Base.get_extension(VisualGeometryToolkitCore, :VisualGeometryToolkitCoreMakieExt)
    @test ext !== nothing
    @test check_no_stale_explicit_imports(ext) === nothing
end

# The monorepo's package list in the Slurm launchers is spelled once (ci/slurm/packages.sh): every other script sources it.
@testitem "quality: the CI package list is defined once" begin
    using Test
    using VisualGeometryToolkitCore
    root = dirname(pkgdir(VisualGeometryToolkitCore))
    scripts = filter(f -> endswith(f, ".sh") || endswith(f, ".sbatch"), readdir(joinpath(root, "ci", "slurm"); join = true))
    lists = [f for f in scripts if occursin(r"VisualGeometryToolkitCore\s+VisualGeometryToolkitIO\s+VisualGeometryToolkitEstimation", read(f, String))]
    @test basename.(lists) == ["packages.sh"]
end
