# =============================================================================
# The stack's package boundaries — who may depend on whom, which names cross
# =============================================================================
#
#   * `stack_dependencies`          — the allow-list, configs/stack_dependencies.toml.
#   * `stack_dependency_violations` — a Project.toml checked against its row.
#   * `private_name_violations`     — `_`-prefixed names reached across a package boundary.
#   * `project_owner`               — the stack package a project's code belongs to.
#   * `CONTRACT_GENERICS`           — the generic functions of VisualGeometryToolkitCore
#                                     another package may add methods to.
#   * `contract_generic_violations` — a package's methods on other stack
#                                     packages' functions that are not contracts.
#
# Pure functions over files and loaded modules: the quality gates
# (ext/VisualGeometryToolkitCoreQualityExt) turn them into tests, and a paper
# project's own suite can call them directly.
# =============================================================================

const _STACK_DEPENDENCIES_FILE = joinpath(dirname(dirname(@__DIR__)), "configs", "stack_dependencies.toml")

"""
    stack_dependencies(; extra = nothing) -> Dict{String, Vector{String}}

The stack's dependency allow-list (`configs/stack_dependencies.toml` in
VisualGeometryToolkitCore): each project's name → the stack packages its Project.toml
may name. A *stack package* is any key of this table.

The table lists the published packages (its top-level rows) and the paper
projects (its `[paper_projects]` rows, named by [`paper_projects`](@ref)), one
dictionary. A project kept elsewhere supplies its own row as `extra`: a path to
a TOML file of rows in the same format, or a dictionary name → packages. Extra
rows add projects; one that repeats a row of the table must be that row (the
same packages, in any order) and is then redundant; a differing one is an
`ArgumentError`.
"""
function stack_dependencies(; extra = nothing)
    table = _stack_rows(TOML.parsefile(_STACK_DEPENDENCIES_FILE))
    extra === nothing && return table
    rows = extra isa AbstractString ? TOML.parsefile(extra) : extra
    for (k, v) in rows
        if haskey(table, k)
            Set(String.(v)) == Set(table[k]) && continue
            throw(ArgumentError("extra stack dependency row \"$k\" differs from the row of $_STACK_DEPENDENCIES_FILE"))
        end
        table[String(k)] = String.(v)
    end
    return table
end

# The rows of the allow-list's file: the top level's and its `[paper_projects]` table's, one dictionary.
function _stack_rows(t::AbstractDict)
    rows = Dict{String, Vector{String}}(k => String.(v) for (k, v) in t if k != _PAPER_PROJECTS_TABLE)
    for (k, v) in get(t, _PAPER_PROJECTS_TABLE, Dict{String, Any}())
        haskey(rows, k) && throw(ArgumentError("$k is both a package and a paper project in $_STACK_DEPENDENCIES_FILE"))
        rows[k] = String.(v)
    end
    return rows
end
const _PAPER_PROJECTS_TABLE = "paper_projects"

"""
    paper_projects() -> Vector{String}

The stack's paper projects, sorted: the `[paper_projects]` rows of the dependency
allow-list ([`stack_dependencies`](@ref)). A paper project is a research project
kept in its own directory at the root of the repository of the package it builds
on (`accv2026/` beside LocalOptimizationDoneRight); its tree is the project's own,
outside the package's naming scope for check_naming's rule R22.
"""
paper_projects() = sort!(collect(keys(get(TOML.parsefile(_STACK_DEPENDENCIES_FILE), _PAPER_PROJECTS_TABLE, Dict{String, Any}()))))

"""
    stack_dependency_violations(project_toml_path, name; extra = nothing) -> Vector{String}

The stack packages the Project.toml at `project_toml_path` names — in `[deps]`,
`[weakdeps]`, `[extras]` or the `test` target — that are not in `name`'s row
of [`stack_dependencies`](@ref) (with the `extra` rows, as there), one
`"section: Package"` per finding. A project absent from the table is an
`ArgumentError`.
"""
function stack_dependency_violations(project_toml_path::AbstractString, name::AbstractString; extra = nothing)
    table = stack_dependencies(; extra)
    haskey(table, name) ||
        throw(ArgumentError("project \"$name\" is not in the stack dependency allow-list ($_STACK_DEPENDENCIES_FILE, or its extra rows)"))
    allowed = Set(table[name])
    proj = TOML.parsefile(project_toml_path)
    out = String[]
    for section in ("deps", "weakdeps", "extras")
        for pkg in sort!(collect(keys(get(proj, section, Dict{String, Any}()))))
            haskey(table, pkg) && pkg ∉ allowed && push!(out, "$section: $pkg")
        end
    end
    for pkg in get(get(proj, "targets", Dict{String, Any}()), "test", String[])
        haskey(table, pkg) && pkg ∉ allowed && push!(out, "targets.test: $pkg")
    end
    return out
end

"""
    private_name_violations(dir, name) -> Vector{String}

A heuristic source scan of the `.jl` files under `dir` (a package's `src/` and
`ext/`) for names that begin with `_` (not `__`: the solve interface's declared extension points
`__solve`/`__init`, SciMLBase's names, public in Core) and are reached from another stack
package (a key of [`stack_dependencies`](@ref) other than `name`): imported
(`using Pkg: _x`, `import Pkg.Sub: _x`) or accessed qualified (`Pkg._x`,
`Pkg.Sub._x`, also through a `const P = Pkg` or `import Pkg as P` alias).
Comments and string literals are not scanned. Each finding is
`"file:line: Pkg._x"`, relative to `dir`. `exclude` names paths relative to
`dir` (a file, or a directory and everything under it) that are not scanned:
a tree the scanned project does not run (`ci/golden`'s record side, the
pre-migration tree's code).

The owner `name` of a project is [`project_owner`](@ref)'s: its own name, or, for
a nameless workspace tooling member, the one stack package it builds on.

The aliases are the PACKAGE's, not a file's: a binding made once in the module file
(`import VisualGeometryToolkitCore as VgtkCore`) reaches every file it `include`s, so
an alias bound in any `.jl` file of the package — `dir` itself, or, when `dir` is a
directory of a package (its `src/`, `ext/`, `test/`: the parent holds a
`Project.toml`), every file under that package — is resolved in every file scanned
(`VgtkCore.Cameras._x` in an included file is found).
"""
function private_name_violations(dir::AbstractString, name::AbstractString; exclude = ())
    pkgs = setdiff(keys(stack_dependencies()), (name,))
    out = String[]
    isdir(dir) || return out
    skipped(path) = any(e -> (r = relpath(path, dir); r == e || startswith(r, rstrip(e, '/') * "/")), exclude)
    # the aliases of a stack package, learned once over the whole package: a module file's binding reaches the files it
    # includes, which never rebind it
    alias = Dict{String, String}(p => p for p in pkgs)
    for path in _package_jl_files(_package_root(dir))
        _learn_aliases!(alias, _blank_spans(read(path, String); strings = true), pkgs)
    end
    for (root, _, files) in walkdir(dir), f in sort(files)
        endswith(f, ".jl") || continue
        path = joinpath(root, f)
        skipped(path) && continue
        src = _blank_spans(read(path, String); strings = true)
        lines = split(src, '\n')
        for (pkg, sub, items, line) in _import_lists(src)
            haskey(alias, pkg) || continue
            for (n, _) in items
                startswith(n, '_') && !startswith(n, "__") && push!(out, "$(relpath(path, dir)):$line: $(alias[pkg])$sub.$n")
            end
        end
        for (k, l) in enumerate(lines), m in eachmatch(r"(?<![\w.])(\w+)((?:\.[A-Za-z]\w*)*)\.(_(?!_)\w*!?)", l)
            pkg = something(m[1])
            haskey(alias, pkg) && push!(out, "$(relpath(path, dir)):$k: $(alias[pkg])$(something(m[2], "")).$(something(m[3]))")
        end
    end
    return out
end

"""
    project_owner(dir) -> String

The stack package a project directory's code belongs to, for the private-name
scan ([`private_name_violations`](@ref)): its Project.toml's `name`, or, for a
nameless project (a workspace's tooling member, such as the monorepo's `ci/`),
the one stack package (a key of [`stack_dependencies`](@ref)) its `[deps]` name —
the package whose own tests and tooling it is. A nameless project that names no
stack package, or several, is an `ArgumentError`.
"""
function project_owner(dir::AbstractString)
    proj = TOML.parsefile(joinpath(dir, "Project.toml"))
    haskey(proj, "name") && return String(proj["name"])
    stack = keys(stack_dependencies())
    owners = sort!([String(p) for p in keys(get(proj, "deps", Dict{String, Any}())) if p in stack])
    length(owners) == 1 ||
        throw(ArgumentError("project $(repr(dir)) has no name and names $(isempty(owners) ? "no stack package" : join(owners, ", ")) in [deps]: no one owner"))
    return only(owners)
end

# The package a scanned directory belongs to: its parent when that holds the package's Project.toml (`dir` is its
# `src/`, `ext/` or `test/`), `dir` itself otherwise (a package root, or a loose tree).
_package_root(dir::AbstractString) = isfile(joinpath(dirname(normpath(dir)), "Project.toml")) ? dirname(normpath(dir)) : dir
_package_jl_files(root::AbstractString) =
    sort!([joinpath(r, f) for (r, _, files) in walkdir(root) for f in files if endswith(f, ".jl")])
# `const P = Pkg` and `import Pkg as P` of a stack package, in a source with its comments and strings blanked.
function _learn_aliases!(alias::Dict{String, String}, src::AbstractString, pkgs)
    for m in eachmatch(r"(?:const\s+(\w+)\s*=\s*(\w+)\s*$|import\s+(\w+)\s+as\s+(\w+))"m, src)
        a, b, c, d = m[1], m[2], m[3], m[4]
        a !== nothing && b !== nothing && b in pkgs && (alias[a] = b)
        c !== nothing && d !== nothing && c in pkgs && (alias[d] = c)
    end
    return alias
end
# Every `using/import Pkg[.Sub]: a, b as c, …` (the list may span lines) in a source with its comments and strings
# blanked, as `(pkg, sub, items, line)`: `items` the `(name, bound name)` pairs, `line` the statement's first line.
function _import_lists(src::AbstractString)
    out = Tuple{String, String, Vector{Tuple{String, String}}, Int}[]
    for m in eachmatch(r"\b(?:using|import)[ \t]+(\w+)((?:\.\w+)*)[ \t]*:[ \t]*((?:[^\n]*,[ \t]*\n)*[^\n]*)", src)
        items = Tuple{String, String}[]
        for nm in split(something(m[3]), ',')
            parts = split(strip(nm), r"\s+as\s+")
            n = String(strip(first(parts)))
            isempty(n) || push!(items, (n, String(strip(last(parts)))))
        end
        push!(out, (something(m[1]), something(m[2], ""), items, count(==('\n'), src[1:prevind(src, m.offset)]) + 1))
    end
    return out
end

# The generic functions of VisualGeometryToolkitCore another package may add methods
# to (see the docstring of CONTRACT_GENERICS, below the list).
const CONTRACT_GENERICS = (
    # the block-coordinate-descent loop's hooks and readers (robust/block_coordinate_descent.jl)
    init_state!, update_model!, update_residuals!, update_nuisance!, update_weights!, post_iteration!,
    stopping_criterion, stop_reason, block_coordinate_result, current_cost, current_s2,
    # the chart LM's row protocol and its reductions (robust/lm_core.jl)
    residual_rows!, residual_jacobian_rows!, residual_cost!, residual_normal_equations!,
    # the RANSAC / LO interface (robust/estimation.jl, robust/losses.jl, robust/width_axes.jl)
    model_type, test_model, test_sample, test_consensus, constraint, constraint_with_jacobians, constraint_rounding_scale,
    inlier_weight, robust_weight, is_inlier,
    loss_family, loss_shape, decision_width, to_native, scale_interface,
    # the loss's half-quadratic lift facet (robust/losses.jl), answered by a tabulated lift too
    lift_wmax, lift_conjugate, lift_zblock,
    lo_label, lo_marker, optimization_path,
    # the constraint-problem protocol (robust/problem.jl)
    data_size, codimension, minimal_sample_size, mahalanobis_distances!, mahalanobis_distance,
    residual_context, whitened_residual,
    observation_covariance, solver_covariance, provides_solver_covariance, refine!, refit_workspace,
    # the scoring contract (robust/scoring_contract.jl, robust/baseline_scorers.jl)
    scoring_workspace, score!, inlier_count, consensus_order, decision_boundary, has_decision_boundary,
    is_predictive, scored_model, scale_prior, outlier_halfwidth, score_bound, check_workspace,
    with_width, width_axis, residual_quality,
    # the robust stages' scale hand-off, answered by a metadata type that records its scale otherwise
    # (base/scale_source.jl)
    noise_scale, scale_source,
    # the strategy registry's hooks and a loss-parametric strategy's loss (robust/strategies.jl)
    lo_tag, lo_defaults, lo_parametric, lo_admits, lo_key, lo_field, lo_field_from_toml, lo_absent, lo_validate,
    lo_efficiency_constant_shape, strategy_loss,
    # the weight kind of a producer or metadata type (robust/weights.jl)
    weight_kind,
    # the Student-t scorer's estimated-support sweep, implemented by another package's outlier model
    # (robust/partition_sweep.jl)
    estimates_outlier_support, outlier_context!, outlier_cost, scored_outlier_halfwidth,
    # the local-optimization contract (robust/lo_contract.jl)
    lo_workspace, locally_optimize!, lo_width, with_stops,
    external_refit!, external_workspace, prepare_external!,
    # selection over a benchmark pool (robust/pool_selection.jl)
    best_pool_model!, selection_staging, stage_selection, select_on_grid!, has_residual_quality, support_sq_loss_width,
    # the chart-rows contract (robust/rows.jl)
    rows_provider, lift_init, lift_refresh!, lift_jacobian!, lift_retract, lift_model,
    lift_valid, lift_rows, lift_residuals, lift_size,
    # the estimation interface (base/solve_interface.jl): a package adds `__solve`/`__init` (and `reinit!` for its
    # caches; `solve!` is CommonSolve's, open to every package) for its OWN algorithm types, declares
    # `estimator_kind` and `supports_solve_rng` for them and `default_algorithm` for its own problem types — never a
    # method of `solve`/`init` (Core's front end)
    __solve, __init, reinit!, estimator_kind, default_algorithm, supports_solve_rng,
    # the LevenbergMarquardt refine's contracts (robust/refine.jl): the chart contract a chart problem's author
    # implements, its class's strategy of record, and the block contract of a bundle
    model_chart, chart_rows, chart_model, chart_size, chart_workspace, guess_model, solution_model, default_optimization_strategy,
    refit_chart, refit_rows, with_robustifier, default_stops, chart_result,
    block_structure, block_variables, residual_blocks, fixed_variables, residual_summary, block_result, prepare_evaluation!,
    # the minimal-solver backends PoseLib.jl implements (geometry/solvers/), and a LevenbergMarquardt backend's damping
    # and refine of raw data (robust/lm_core.jl, robust/refine.jl)
    homography_4pt, fundamental_7pt, essential_5pt, essential_8pt, p3p, default_damping, lm_backend_refine, honored_stops,
    # the per-datum weights, residual dof and variance a metadata answers otherwise (base/fit_result.jl)
    weights, dof, s2,
    # a refinement state's objective and its residuals, which a downstream state answers (RadiometricCamera's calibration state):
    # `cost(state)` ½ Σ‖r‖², a number; `residuals(state)` the residual vectors it sums (robust/losses.jl, robust/scoring_contract.jl)
    cost, residuals,
    # the M-estimator width interface: a shape of another package states its constant (robust/losses.jl)
    efficiency_constant,
    # the TOML config hooks (base/config_toml.jl)
    toml_key, toml_skip_fields, toml_field,
    # geometry and camera accessors other packages implement for their own types
    centroid, region, shape_matrix, feature_frame, geom, correspondences, focal_length, propagate,
    intrinsics, lens, model, extent, bounds_trait, is_posed, Pools.pair_scene, division_coeffs,
    # a field's centre and a length carrier's units, which a downstream type that holds pixels or lengths answers
    # (a vignetting profile's centre, an environment light's centre and radius: VisualRadiometryToolkitCore)
    center, has_units, with_unit,
    free_names,   # a lens family's free coefficients: a calibrator's own lens target (CaliBlobs' LensTarget) answers it
    # the support protocol a node model implements (geometry/cameras/support.jl)
    support_trait, nodes, support, node_position,
    # the spline models' rebuilders and central part (geometry/cameras/noncentral_spline_model.jl),
    # which a downstream wrapper of a spline model forwards (RadiometricCamera's NonCentralAperture)
    with_present, with_directions, with_points, central_model,
    # the parameter protocol downstream lenses and target calibrations implement (geometry/cameras/lens_chart.jl)
    parameter_vector, parameter_names, parameter_bounds, with_parameters,
    # the target-calibration protocol a downstream target implements
    # (geometry/cameras/target_calibration.jl, targets.jl; a calibration's
    # Jacobians are CoordinateTransformations' transform_deriv_params / transform_deriv)
    regularizer, calibration_tag, length_mask, is_planar, is_affine, calibration, design,
    # the surface a ray meets (geometry/primitives/surfaces.jl): a downstream
    # surface primitive answers the queries, a downstream calibration kind `surface`
    intersection, normal, chart, bounds, surface_point, surface,
    # the camera maps a downstream camera, lens or intrinsics implements
    # (geometry/cameras/camera_models.jl, lens_rays.jl), and its float-type conversion
    project, backproject, convert_eltype,
    # the Manifold protocol (base/manifold.jl): what a downstream Manifold subtype
    # must implement (tangent_size, retract, recenter) and may override
    # (local_coordinates, retract_jacobian, action_jacobian, zero_tangent,
    # restrict, tangent_part, transform_covariance), and the two a downstream
    # model type answers: minimal_manifold (its manifold) and ambient_coordinates
    # (what the default retract_jacobian differentiates; `model` is above)
    tangent_size, retract, recenter, local_coordinates, retract_jacobian, action_jacobian,
    zero_tangent, restrict, tangent_part, transform_covariance, minimal_manifold,
    ambient_coordinates,
    # the plotting stubs (visualization_stubs.jl) the Makie extensions implement
    imshow!, poly!, matches, matches!, ellipses!,
)

@doc """
    CONTRACT_GENERICS

The generic functions of VisualGeometryToolkitCore that another package may add
methods to across a package boundary — its extension points. Any stack package
may declare its own `CONTRACT_GENERICS` (a tuple or vector of functions); the
quality gate ([`contract_generic_violations`](@ref)) requires every method a
package adds to another stack package's function to land on one of that
owner's contracts. Functions owned by Base, Core, the standard library or any
package outside the stack are exempt.

VisualGeometryToolkitCore's, by group:
- the block-coordinate-descent hooks and readers (`update_model!`, …, `current_s2`);
- the chart-LM row protocol (`residual_rows!`, `residual_jacobian_rows!`) and its
  reductions (`residual_cost!`, `residual_normal_equations!`);
- the RANSAC / local-optimization interface, the constraint-problem protocol,
  the scoring and local-optimization contracts, pool selection and the
  chart-rows contract;
- the estimation interface's extension points (`__solve`, `__init`, `reinit!`;
  CommonSolve's `solve!` is no Core function) and an algorithm's or a problem type's declarations
  (`estimator_kind`, `default_algorithm`, `supports_solve_rng`);
- the minimal-solver backends PoseLib.jl implements (`essential_8pt` among them) and a Levenberg–Marquardt
  backend's `default_damping` and `lm_backend_refine`;
- the per-datum `weights` a metadata answers otherwise, and the TOML config hooks;
- the geometry and camera accessors other packages implement for their own
  types (`centroid`, `intrinsics`, `lens`, `model`, `division_coeffs`, …);
- the parameter protocol (`parameter_vector`, `parameter_names`,
  `parameter_bounds`, `with_parameters`);
- the target-calibration protocol (`regularizer`,
  `is_planar`) and
  the target accessors `calibration` and `design`;
- the surface protocol (`intersection`, `normal`, `chart`, `surface_point`, `bounds`) and
  `surface`, which builds a posed target's primitive;
- the camera maps `project` and `backproject`, and `convert_eltype`;
- the `Manifold` protocol: `tangent_size`, `retract` and `recenter`
  (required), `local_coordinates`, `retract_jacobian`, `action_jacobian`,
  `zero_tangent`, `restrict`, `tangent_part` and `transform_covariance`
  (optional), and `minimal_manifold` and `ambient_coordinates`, which a
  downstream model type answers (a model that is not a static array or a tuple
  of them adds `ambient_coordinates` rather than overriding `retract_jacobian`);
- the plotting stubs the Makie extensions implement.
""" CONTRACT_GENERICS

"""
    CORE_INTERNAL_DRIVERS

The solver steps of VisualGeometryToolkitCore's block-coordinate loop in Manopt.jl's names
(`initialize_solver!`, `step_solver!`, `stop_solver!`): Core's own drivers, not public, which no other package reaches
— neither qualified nor imported (check_naming R22). A run goes through `solve`/`init` on a `RefineProblem` with
[`BlockCoordinateDescent`](@ref). They keep Manopt's names, unprefixed, so a later Manopt bridge extends Manopt's
functions; every other Core-internal driver is `_`-prefixed and refused as a `_` name.
"""
const CORE_INTERNAL_DRIVERS = (initialize_solver!, step_solver!, stop_solver!)

"""
    SOLVER_HOOKS

The hooks of VisualGeometryToolkitCore's solvers (extension points: every one is in [`CONTRACT_GENERICS`](@ref), a
test holds the inclusion): what an author IMPLEMENTS for a problem, a scorer or a strategy, and what Core's solvers call. User-level code — experiments,
scripts, examples, benchmarks, a README or a docs page, a test that is not a contract test — calls none of them; it
solves through `solve`, `init`, `solve!` and `reinit!` (check_naming R22). Implementing one (a method definition) or
forwarding one (a call inside such a definition) is allowed everywhere. By group: the block-coordinate hooks; the
chart-LM row protocol; the chart, block and row contracts of the LevenbergMarquardt refine; the local-optimization
contract; the scoring contract and pool selection; the chart-rows (lift) contract; a backend's LM; `__solve`,
`__init`. The geometry and camera accessors (`project`, `backproject`, `centroid`, …) are not hooks: users call them.
"""
const SOLVER_HOOKS = (
    # the block-coordinate-descent hooks (robust/block_coordinate_descent.jl)
    init_state!, update_model!, update_residuals!, update_nuisance!, update_weights!, post_iteration!,
    stopping_criterion, stop_reason, block_coordinate_result,
    # the chart LM's row protocol (robust/lm_core.jl)
    residual_rows!, residual_jacobian_rows!, residual_cost!, residual_normal_equations!,
    # the LevenbergMarquardt refine's chart and block contracts (robust/refine.jl)
    model_chart, chart_rows, chart_model, chart_size, chart_workspace, guess_model, solution_model, chart_result, refit_chart, refit_rows,
    with_robustifier, block_structure, block_variables, residual_blocks, fixed_variables, residual_summary, block_result,
    prepare_evaluation!,
    # the local-optimization contract (robust/lo_contract.jl, robust/problem.jl)
    lo_workspace, locally_optimize!, external_refit!, external_workspace, prepare_external!, refine!, refit_workspace,
    # the scoring contract and pool selection (robust/scoring_contract.jl, robust/partition_sweep.jl, robust/pool_selection.jl)
    scoring_workspace, score!, select_on_grid!,
    # the chart-rows (lift) contract (robust/rows.jl)
    rows_provider, lift_init, lift_refresh!, lift_jacobian!, lift_retract, lift_model, lift_valid, lift_rows,
    lift_residuals, lift_size,
    # a LevenbergMarquardt backend's refine of raw data (robust/refine.jl) and the estimation interface's extension points
    lm_backend_refine, __solve, __init,
)

"""
    contract_generic_violations(M::Module) -> Vector{String}

Every function owned by another loaded stack package (a key of
[`stack_dependencies`](@ref)) that has a method defined in `M` or one of its
submodules but is not in its owner's `CONTRACT_GENERICS` (a package without
one has no contracts). Constructors of another package's types are not
counted (Aqua's piracy check covers them). Each finding is
`"Owner.f (file:line)"`, located at the first such method.
"""
function contract_generic_violations(M::Module)
    stack = keys(stack_dependencies())
    mine = Set(_module_tree(M))
    out = String[]
    for owner in Base.loaded_modules_array()
        owner === M && continue
        string(nameof(owner)) in stack && Base.moduleroot(owner) === owner || continue
        contracts = isdefined(owner, :CONTRACT_GENERICS) ? getfield(owner, :CONTRACT_GENERICS) : ()
        seen = Set{Any}()
        for m in _module_tree(owner), n in names(m; all = true)
            isdefined(m, n) && !Base.isdeprecated(m, n) || continue
            f = getfield(m, n)
            f isa Function && !(f isa Type) && f ∉ seen || continue
            push!(seen, f)
            Base.moduleroot(parentmodule(f)) === owner || continue
            any(c -> c === f, contracts) && continue
            hit = findfirst(meth -> meth.module in mine, collect(methods(f)))
            hit === nothing && continue
            meth = collect(methods(f))[hit]
            push!(out, "$(parentmodule(f)).$(nameof(f)) ($(meth.file):$(meth.line))")
        end
    end
    return sort!(out)
end
