# =============================================================================
# TOML configuration — loaders, the strategy-tag registry, and the writer
# =============================================================================
#
# The shipped configs/default.toml is the config of record (see
# config_defaults.jl). This file is the other half of the contract:
#
#   * LOADERS build config values from a TOML a caller supplies —
#     `RansacConfig(path)` and `optimization_strategy_from_toml(table; class)`.
#     Absent keys inherit the shipped file (the ONE default authority); present
#     keys are typed overrides; UNKNOWN keys are refused, never ignored.
#   * The WRITER (`config_dict`) is derived from the structs by walking
#     `fieldnames`, so a new field appears in the table with no edit here and
#     cannot be forgotten. `optimization_strategy_from_toml(config_dict(lo)) == lo`
#     is asserted by the suite.
#
# Included LAST: it dispatches on every config-carrying type in the package.
# =============================================================================

# -----------------------------------------------------------------------------
# Key discipline — shared by every section reader
# -----------------------------------------------------------------------------

# The generic loader/writer machinery is VisualGeometryToolkitCore's (hoisted from
# this fork and BlobBoards' on 2026-09-07): present-keys-only keyword
# overrides, refuse-unknown-keys with retirement, the fieldnames-derived
# table walk and its per-type hooks (the Greek↔ASCII key spelling among
# them), the dotted default lookup, the sorted writer. What stays here is this
# package's: the retired-key set, the tag registries and the hook methods for
# its types.
using TOML: TOML
using VisualGeometryToolkitCore: check_keys, toml_table, read_table,
    allowed_keys, convert_field, tag_of
import VisualGeometryToolkitCore: toml_key, toml_skip_fields, toml_field

# RETIRED keys: knobs removed because nothing read them, which recorded run
# sidecars (immutable provenance) may still contain. Exact (section, key)
# pairs only — a typo still fails loudly; a retired key loads with a warning.
# None yet; the mechanism exists so the first retirement has a home.
const _RETIRED_KEYS = Set{Tuple{String, String}}()

# Reject unknown keys rather than ignoring them. A typo'd knob that silently
# does nothing is the failure this file exists to prevent — a config that
# looks like it set `max_trials` but spelled it `max_trial` would
# otherwise run at the default and report success.
_check_keys(d::AbstractDict, allowed, section::AbstractString) =
    check_keys(d, allowed, section; retired = _RETIRED_KEYS)

# Allowed keys are the struct's fields (VGC's `allowed_keys`) — derived, never
# hand-listed. A strategy's width field is spelled by its two keys,
# `efficiency_constant` and `loss_width` (the strategy types' hook methods follow the
# tag registry below).

# The READER's half of VGC's field walk is VGC's `read_table`: only the keys
# PRESENT in the table become keywords, so absent ones fall through to the
# struct's default (the shipped file), each value converted by `_from_toml`, the
# one per-field hook of this package's types. Every section reader goes through
# it — nothing hand-lists a key.
_table_kwargs(::Type{T}, d::AbstractDict; skip = ()) where {T} = read_table(T, d; skip, from_toml = _from_toml)
_from_toml(::Type{T}, ::Val{F}, v) where {T, F} = convert_field(fieldtype(T, F), v)

# -----------------------------------------------------------------------------
# [ransac] → RansacConfig
# -----------------------------------------------------------------------------

"""
    RansacConfig(path::AbstractString) -> RansacConfig

Load the `[ransac]` table of a TOML file. Keys present in the file override
the shipped defaults; absent keys inherit `configs/default.toml`. An unknown
key is an `ArgumentError`, never ignored — and so is a file with no `[ransac]`
table at all: a misspelled table (`[ransc]`, `[RANSAC]`) would otherwise load
as the shipped defaults and report success. The file's other tables (a shared
run config's `[pipelines.*]`, say) are not this loader's to judge.
"""
function RansacConfig(path::AbstractString)
    d = TOML.parsefile(path)
    haskey(d, "ransac") || throw(
        ArgumentError(
            "$path has no [ransac] table (its tables: $(join(sort!(collect(keys(d))), ", ")))"
        )
    )
    d["ransac"] isa AbstractDict || throw(ArgumentError("$path: `ransac` must be a table"))
    return _ransac_from_toml(d["ransac"])
end

function _ransac_from_toml(d::AbstractDict)
    _check_keys(d, allowed_keys(RansacConfig), "ransac")
    return RansacConfig(; _table_kwargs(RansacConfig, d)...)
end

# -----------------------------------------------------------------------------
# Local-optimization strategies — the tag registry
# -----------------------------------------------------------------------------
#
# A strategy is spelled in TOML as an inline table:
#
#     local_optimization_strategy = { type = "irls", loss = "tls" }
#
# `type` selects the strategy from a tag registry (OPTIMIZATION_STRATEGY_TAGS, or a merge of it
# with a downstream package's); `loss` (Irls) selects the robust loss from
# LOSS_TAGS. A strategy with a width takes it as `efficiency_constant` (the loss
# width as a multiple of the consensus scale, VGC's `EfficiencyConstant`) or
# `loss_width` (an absolute width, `LossWidth`) — both is an error — and with
# neither its width follows the scorer's decision point. Every other key is a
# constructor keyword of that strategy and defaults to its
# `[local_optimization_strategy.<type>]` table. One reader builds every registered
# strategy ([`lo_from_toml`](@ref)), its exceptions stated by its owner's hook
# methods: a downstream package's strategies load through this one entry once
# their tags are merged in.

# `LOSS_TAGS`, the loss-shape registry, is VisualGeometryToolkitCore's (robust/strategies.jl).

# `OPTIMIZATION_STRATEGY_TAGS` (scoring_glue.jl) is the strategy registry, built by `@lo_registry`
# from the one row per strategy (`_LO_REGISTRY`), which also gives every
# strategy type its `toml_skip_fields` (the width is written and read as its
# two keys, `efficiency_constant` | `loss_width`, never as `width`).

# The width keys a strategy's table may carry: both for a width-carrying one
# (the least-squares arm takes neither), none for another.
_width_keys(::Type{C}) where {C} = lo_takes_width(C) ? ("efficiency_constant", "loss_width") : ()
_width_keys(::Type{<:Union{Irls{GaussianShape}, Triggs{GaussianShape}}}) = ()

# A strategy's TOML values convert through its hook.
_from_toml(::Type{T}, ::Val{F}, v) where {T <: AbstractOptimizationStrategy, F} = lo_field_from_toml(T, Val(F), v)

"""
    lo_resolve_efficiency_constant(T, K, value; class::Type) -> Float64

A TOML `efficiency_constant` of strategy `T`, read for loss shape `K`
([`lo_efficiency_constant_shape`](@extref VisualGeometryToolkitCore.lo_efficiency_constant_shape)) in the pipeline's class `class`, named by its type (a family
problem type such as `HomographyProblem`, whose [`class_tag`](@ref) keys per-class records; or the type a
configuration table belongs to, `CameraPosesProblem`). A number
is the caller's own and claims nothing about provenance, so it is taken as
given. A string is refused here: `"cross_validated"` names the accv2026
operating points, LocalOptimizationDoneRight's tuning constants, which its
strategies resolve with a method of this hook.
"""
lo_resolve_efficiency_constant(::Type, ::Type, v::Real; class::Type) = Float64(v)
lo_resolve_efficiency_constant(::Type, ::Type, v::AbstractString; class::Type) = throw(ArgumentError(
    v == "cross_validated" ?
    "efficiency_constant = \"cross_validated\" is resolved by LocalOptimizationDoneRight's tuning " *
        "constants: load the strategy through its tags (tags = merge(VisualGeometryToolkitEstimation.OPTIMIZATION_STRATEGY_TAGS, " *
        "LocalOptimizationDoneRight.LODR_STRATEGY_TAGS)), or give a number" :
    "efficiency_constant must be a number, got $(repr(v))"))

function _loss_of(d::AbstractDict, section)
    haskey(d, "loss") || throw(ArgumentError("[$section] needs a `loss` (one of $(sort(collect(keys(LOSS_TAGS)))))"))
    haskey(LOSS_TAGS, d["loss"]) || throw(ArgumentError("[$section] unknown loss $(repr(d["loss"])); expected one of $(sort(collect(keys(LOSS_TAGS))))"))
    return LOSS_TAGS[d["loss"]]
end

"""
    optimization_strategy_from_toml(table; class::Type, section = "optimization_strategy", tags = OPTIMIZATION_STRATEGY_TAGS) -> AbstractOptimizationStrategy

Build a local-optimization strategy from its TOML table (see the registry
comment above). `tags` is the strategy registry the `type` is looked up in —
[`OPTIMIZATION_STRATEGY_TAGS`](@ref), or its merge with a downstream package's
(`merge(OPTIMIZATION_STRATEGY_TAGS, LocalOptimizationDoneRight.LODR_STRATEGY_TAGS)`); the entry is then
built by [`lo_from_toml`](@ref). `class` is the pipeline's class, named by its type (`class = HomographyProblem`; a
downstream `efficiency_constant = "cross_validated"` resolves through it). Unknown
`type`, `loss`, or keys are refused.
"""
function optimization_strategy_from_toml(d::AbstractDict; class::Type, section::AbstractString = "optimization_strategy",
                                      tags::TagRegistry = OPTIMIZATION_STRATEGY_TAGS)
    haskey(d, "type") || throw(ArgumentError("[$section] needs a `type` (one of $(sort(collect(keys(tags)))))"))
    T = tags[d["type"]]     # an unknown or retired tag is refused here, a retired one naming its successor
    T === nothing && (_check_keys(d, ("type",), section); return nothing)   # "none": no local optimization
    return lo_from_toml(T, d; class, section, tags)
end

"""
    lo_concrete(T, table, section; tags) -> (C, extra_keys)

The concrete strategy type registry entry `T` names in its TOML `table`, and
the keys the table may carry beyond `C`'s fields and width. Default: a
loss-parametric family is concrete at its `loss` ([`LOSS_TAGS`](@extref VisualGeometryToolkitCore.LOSS_TAGS); a
missing or unknown loss is an `ArgumentError` listing the loss tags),
`(T{K}, ("type", "loss"))`; any other strategy is itself, `(T, ("type",))`.
`tags` is the strategy registry the table was read through, for a strategy
that wraps another named by tag. `section` names the table in messages.
"""
lo_concrete(::Type{T}, d::AbstractDict, sec::AbstractString; tags::TagRegistry = OPTIMIZATION_STRATEGY_TAGS) where {T} =
    lo_parametric(T) ? (T{_loss_of(d, sec)}, ("type", "loss")) : (T, ("type",))

"""
    lo_from_toml(T, table; class::Type, section = "optimization_strategy", tags = OPTIMIZATION_STRATEGY_TAGS) -> AbstractOptimizationStrategy

The strategy of registry entry `T` (a type or a loss-parametric family,
registered by any package with [`@lo_registry`](@extref `VisualGeometryToolkitCore.@lo_registry-Tuple{Any, Vararg{Any}}`)) from its TOML table —
the half of [`optimization_strategy_from_toml`](@ref) after the tag lookup.
The table's keys are the fields (Greek spelled ASCII), the width as
`efficiency_constant` or `loss_width`, and [`lo_concrete`](@ref)'s extra keys; an
unknown key is refused, a field the owner's defaults have no key for is
required, every other absent key inherits the defaults. A `efficiency_constant`
goes through [`lo_resolve_efficiency_constant`](@ref) at
[`lo_efficiency_constant_shape`](@extref VisualGeometryToolkitCore.lo_efficiency_constant_shape).
"""
function lo_from_toml(T::Type, d::AbstractDict; class::Type, section::AbstractString = "optimization_strategy",
                      tags::TagRegistry = OPTIMIZATION_STRATEGY_TAGS)
    tag = d["type"]
    sec = "$section.$tag"
    # The concrete strategy type and the keys the table may carry beyond its fields.
    C, extra = lo_concrete(T, d, sec; tags)
    _check_keys(d, allowed_keys(C, extra..., _width_keys(C)...), sec)
    # The ONE presence check: a key the defaults have no value for is
    # required. (No width: follow the scorer.)
    defaults = lo_defaults(C)
    for f in fieldnames(C)
        f in toml_skip_fields(C) && continue
        haskey(d, toml_key(C, f)) || lo_has_default(C, f, defaults) ||
            throw(ArgumentError("[$sec] needs `$(toml_key(C, f))`"))
    end
    # A plain `efficiency_constant` FIELD (a fixed-loss arm such as LocalOptimizationDoneRight's
    # Welsch-HQ-ECM) is read below, through `lo_resolve_efficiency_constant`, like a width's:
    # converting the key here as a field would turn the string "cross_validated" into a
    # MethodError before the hook sees it.
    kw = _table_kwargs(C, d; skip = (:efficiency_constant,))
    haskey(d, "efficiency_constant") && haskey(d, "loss_width") &&
        throw(ArgumentError("[$sec] give `efficiency_constant` or `loss_width`, not both"))
    haskey(d, "loss_width") && return lo_construct(C; defaults, kw..., loss_width = Float64(d["loss_width"]))
    haskey(d, "efficiency_constant") || return lo_construct(C; defaults, kw...)
    efficiency_constant = lo_resolve_efficiency_constant(C, lo_efficiency_constant_shape(C), d["efficiency_constant"]; class)
    return lo_construct(C; defaults, kw..., efficiency_constant)
end

# The terminal placement's table names its strategy in a nested `inner` table,
# read through the same registry (so a downstream inner strategy loads when
# its tags are merged in); `type` and `inner` are its only keys.
function lo_from_toml(::Type{<:TerminalLO}, d::AbstractDict; class::Type,
                      section::AbstractString = "optimization_strategy", tags::TagRegistry = OPTIMIZATION_STRATEGY_TAGS)
    sec = "$section.$(d["type"])"
    _check_keys(d, ["type", "inner"], sec)
    haskey(d, "inner") || throw(ArgumentError("[$sec] needs an `inner` strategy table ({ type = …, … })"))
    inner = d["inner"]
    inner isa AbstractDict ||
        throw(ArgumentError("[$sec] `inner` must be a strategy table ({ type = …, … }), got $(repr(inner))"))
    return TerminalLO(optimization_strategy_from_toml(inner; class, section = "$sec.inner", tags))
end

# -----------------------------------------------------------------------------
# Scorers — the RANSAC scoring of the same schema
# -----------------------------------------------------------------------------
# A scorer is a TOML table `{ type = <tag>, … }` like a strategy's: `type` selects it from a scoring registry
# (VisualGeometryToolkitCore's `SCORING_TAGS`, or a downstream package's merge of it, RANSACScoringDoneRight's
# `ALL_SCORING_TAGS`), every other key is the scorer's, required (a scorer has no code default: its width is its
# config's), an unknown key refused. The problem type gives what a table cannot state: the codimension and the
# minimal sample size. One reader for every registered scorer (`scoring_from_toml`), a downstream scorer's
# table read by its owner's method of the same generic.

"""
    scoring_from_toml(table; problem, section = "scoring", tags = SCORING_TAGS) -> AbstractScoring
    scoring_from_toml(T, table; problem, section)

The RANSAC scorer of its TOML table: `type` looked up in `tags`
(VisualGeometryToolkitCore's `SCORING_TAGS`, or a downstream merge of it), then
the entry `T` built from the table by its method of the second form, which a
downstream scorer adds. `problem` is the problem type the scorer scores (its
codimension). Every threshold scorer ([`AbstractThresholdScoring`](@extref
VisualGeometryToolkitCore.AbstractThresholdScoring): Core's two, and a downstream
family built by `@threshold_scoring_constructors`) takes one key, `threshold`
(required: a loss width in the residual's units, e.g. `{ type = "msac",
threshold = 3.0 }`), and is built as `T(problem; threshold)`. Its writer is
`config_dict(scoring; tags)`, `tags` the same registry (a downstream merge for a
downstream family).
Unknown `type` or keys, and a missing key, are an `ArgumentError`.
[`config_dict`](@ref) writes the table back.
"""
function scoring_from_toml(d::AbstractDict; problem::Type, section::AbstractString = "scoring",
                           tags::TagRegistry = VgtkCore.SCORING_TAGS)
    haskey(d, "type") || throw(ArgumentError("[$section] needs a `type` (one of $(sort(collect(keys(tags)))))"))
    return scoring_from_toml(tags[d["type"]], d; problem, section = "$section.$(d["type"])")
end
function scoring_from_toml(::Type{T}, d::AbstractDict; problem::Type, section::AbstractString) where {T <: AbstractThresholdScoring}
    _refuse_other_width(d, "outlier_halfwidth", "threshold", "a threshold scorer", "the Student-t + uniform scorer's", section)
    _check_keys(d, ("type", "threshold"), section)
    haskey(d, "threshold") || throw(ArgumentError("[$section] needs `threshold` (a scorer's width is its config's)"))
    return T(problem; threshold = Float64(d["threshold"]))
end
# Each scorer takes its OWN width key and never the other's: a value is never
# read across the two meanings (a threshold scorer's threshold is not an outlier
# half-width, and the Student-t scorer has no threshold).
_refuse_other_width(d::AbstractDict, other, own, who, whose, section) =
    haskey(d, other) && throw(ArgumentError(
        "[$section] `$other` is $whose width, not $(who)'s: $who takes `$own`"))

scoring_from_toml(::Type{T}, ::AbstractDict; problem::Type, section::AbstractString) where {T} =
    throw(ArgumentError("[$section] scorer $T has no TOML reader (its package adds a `scoring_from_toml` method)"))

config_dict(sc::AbstractThresholdScoring{Float64}; tags::TagRegistry = VgtkCore.SCORING_TAGS) =
    Dict{String, Any}("type" => VgtkCore.tag_of(tags, sc), "threshold" => sc.threshold)

# The Student-t + uniform marginal scorer (Core's `StudentTUniformScoring`): `{ type = "student_t_uniform",
# outlier_halfwidth = h, scale_prior = …, label_prior = … }`. The width is the table's, required. The two priors are
# REQUIRED keys of the resolved table, and the stack's default is configs/default.toml's [scoring.student_t_uniform]:
# a key the table leaves out inherits it there, as a strategy's keys inherit [local_optimization_strategy.<type>]. Nothing is
# defaulted in code (Core's constructor takes both priors as required keywords).
#   scale_prior = "jeffreys"                               π(σ²) ∝ 1/σ²
#   scale_prior = "ig", alpha0 = α₀, beta0 = β₀            IGPrior(α₀, β₀), both parameters required
#   label_prior = "flat" | "profiled"
#   label_prior = "beta", alpha = α, beta = β              BetaLabelPrior(α, β), both parameters required
const _STUDENT_T_KEYS = ("type", "outlier_halfwidth", "scale_prior", "alpha0", "beta0", "label_prior", "alpha", "beta")
const _STUDENT_T_DEFAULTS = "scoring.student_t_uniform"

# A prior's parameters: required with the prior that takes them, refused with any other (a stray `alpha0` beside
# `scale_prior = "jeffreys"` would otherwise be silently ignored).
function _prior_parameters(d::AbstractDict, keys::Tuple, takes::Bool, what::AbstractString, section::AbstractString)
    for key in keys
        takes && !haskey(d, key) && throw(ArgumentError("[$section] $what needs `$key`"))
        !takes && haskey(d, key) && throw(ArgumentError("[$section] `$key` is a parameter of another $(what): $what takes none"))
    end
    return takes ? map(key -> Float64(d[key]), keys) : ()
end

function _scale_prior_from_toml(d::AbstractDict, section::AbstractString)
    tag = get(d, "scale_prior", _dflt(_STUDENT_T_DEFAULTS, "scale_prior"))
    tag in ("jeffreys", "ig") || throw(ArgumentError("[$section] scale_prior = $(repr(tag)): one of \"jeffreys\", \"ig\""))
    params = _prior_parameters(d, ("alpha0", "beta0"), tag == "ig", "scale_prior = $(repr(tag))", section)
    return tag == "ig" ? IGPrior(params...) : JeffreysPrior()
end

function _label_prior_from_toml(d::AbstractDict, section::AbstractString)
    tag = get(d, "label_prior", _dflt(_STUDENT_T_DEFAULTS, "label_prior"))
    L = LABEL_PRIOR_TAGS[tag]
    params = _prior_parameters(d, ("alpha", "beta"), L === BetaLabelPrior, "label_prior = $(repr(tag))", section)
    return L(params...)
end

function scoring_from_toml(::Type{<:StudentTUniformScoring}, d::AbstractDict; problem::Type, section::AbstractString)
    _refuse_other_width(d, "threshold", "outlier_halfwidth", "the Student-t + uniform scorer", "a threshold scorer's", section)
    _check_keys(d, _STUDENT_T_KEYS, section)
    haskey(d, "outlier_halfwidth") || throw(ArgumentError("[$section] needs `outlier_halfwidth` (a scorer's width is its config's)"))
    return StudentTUniformScoring(problem, Float64(d["outlier_halfwidth"]);
                                  scale_prior = _scale_prior_from_toml(d, section),
                                  label_prior = _label_prior_from_toml(d, section))
end

"""
    default_student_t_uniform_scoring(P, outlier_halfwidth) -> StudentTUniformScoring

The Student-t + uniform scorer of record for problem type `P` at the uniform
outlier half-width `outlier_halfwidth` (in `P`'s residual units): the table
`{ type = "student_t_uniform", outlier_halfwidth = h }` read by
[`scoring_from_toml`](@ref), so its scale and label priors are the stack's
configuration of record (`configs/default.toml` `[scoring.student_t_uniform]`),
never restated by a caller. Core's `StudentTUniformScoring(P, h; scale_prior,
label_prior)` takes both priors explicitly; this is the one place they default.
"""
default_student_t_uniform_scoring(::Type{P}, outlier_halfwidth::Real) where {P} = scoring_from_toml(
    Dict{String, Any}("type" => "student_t_uniform", "outlier_halfwidth" => Float64(outlier_halfwidth)); problem = P)

# The writer states both priors (a written table reads back the same scorer whatever the defaults file says). The
# model-certain scorer at a supplied width only: a predictive scorer, or an outlier model that estimates the support,
# has no table of this schema.
function config_dict(sc::StudentTUniformScoring{Nothing, DG, L, FixedHalfwidth}) where {DG, L}
    d = Dict{String, Any}("type" => VgtkCore.tag_of(VgtkCore.SCORING_TAGS, sc), "outlier_halfwidth" => VgtkCore.outlier_halfwidth(sc))
    p = VgtkCore.scale_prior(sc)
    if p == JeffreysPrior()
        d["scale_prior"] = "jeffreys"
    else
        d["scale_prior"] = "ig"; d["alpha0"] = p.alpha0; d["beta0"] = p.beta0
    end
    lp = VgtkCore.label_prior(sc)
    d["label_prior"] = VgtkCore.tag_of(LABEL_PRIOR_TAGS, lp)
    lp isa BetaLabelPrior && (d["alpha"] = lp.alpha; d["beta"] = lp.beta)
    return d
end

# The default strategy of a pipeline — read from the shipped file's
# [<problem>.ransac] table. This is what every find's `ClassDefault()` resolves to.
_dflt_lo(class::Type) =
    optimization_strategy_from_toml(_dflt("$(_class_table(class)).ransac", "local_optimization_strategy"); class,
                                    section = "$(_class_table(class)).ransac.local_optimization_strategy")

# -----------------------------------------------------------------------------
# The inverse: config → Dict, derived from fieldnames
# -----------------------------------------------------------------------------

"""
    config_dict(c) -> Dict

The TOML table for a config value (a `RansacConfig`, a `MixtureEmConfig` or a
local-optimization strategy — [`lo_config_dict`](@ref)), as a plain `Dict`.
Derived from the structs by walking `fieldnames`, so it cannot fall out of
sync with them; a strategy's table loads back through
[`optimization_strategy_from_toml`](@ref) to an equal value. A strategy whose
table carries a key beyond the generic writer's adds a method.
"""
config_dict(c::RansacConfig) = toml_table(c)
config_dict(lo::AbstractOptimizationStrategy) = lo_config_dict(lo)
config_dict(::Nothing) = Dict{String, Any}("type" => "none")   # no local optimization

"""
    lo_config_dict(lo) -> Dict{String, Any}

The TOML table of any registered strategy: VisualGeometryToolkitCore's
`toml_table` field walk (the width skipped, Greek spelled ASCII, a field's
own spelling through `toml_field`), its `type` ([`lo_tag`](@extref VisualGeometryToolkitCore.lo_tag)), its `loss`
for a loss-parametric family, and its width as `efficiency_constant` or
`loss_width` (no width writes nothing).
"""
function lo_config_dict(lo::AbstractOptimizationStrategy)
    T = typeof(lo)
    d = toml_table(lo)
    d["type"] = lo_tag(T)
    lo_parametric(T) && (d["loss"] = tag_of(LOSS_TAGS, strategy_loss(lo)))
    lo_takes_width(T) && _width_to_toml!(d, lo.width)
    return d
end

# The terminal placement: its tag and the inner strategy's own table
# (`config_dict`, so a downstream inner strategy writes its own keys).
lo_config_dict(lo::TerminalLO) = Dict{String, Any}("type" => lo_tag(lo), "inner" => config_dict(lo.inner))

# The width mode, written as its key: `efficiency_constant`, or `loss_width` (an
# absolute width, `√s2` of `LossWidth(w) = (1, w²)`); no width writes nothing.
_width_to_toml!(d, ::Nothing) = d
_width_to_toml!(d, w::EfficiencyConstant{Float64}) = (d["efficiency_constant"] = w.value; d)
_width_to_toml!(d, w::LossWidth{NTuple{2, Float64}}) = (d["loss_width"] = VgtkCore.loss_width(w); d)

# -----------------------------------------------------------------------------
# [residual_mixture.config] → MixtureEmConfig — the model-update and nuisance-part tags
# -----------------------------------------------------------------------------
#
# A tagged value is spelled as its tag alone when it carries nothing, or as an
# inline table naming the tag in `type` with its fields as keys:
#
#     model_update = { type = "keep_model", tol = 1.0e-9 }      # or "weighted_refine"
#     nuisance = { scale = "estimated", inlier_prior = { type = "fixed_prior", inlier_prior = 0.5 },
#                  nu = { type = "fixed_nu", nu = 5.0 } }
#
# A field's key is its name (Greek spelled ASCII, `toml_key`), every field is
# required, and an unknown tag or key is refused (a retired one names its
# successor). The scale's held value is VisualGeometryToolkitCore's `FixedS2(s2)`,
# keyed `s2`: a SQUARED scale. ν has a third policy, "consensus_dof": held at
# the consensus seed's posterior-predictive dof (VisualGeometryToolkitCore `ConsensusDof`).

"""
    MODEL_UPDATE_TAGS

The model-update registry of the posterior-weight EM (VisualGeometryToolkitCore's
`TagRegistry`): `"weighted_refine"` ([`WeightedRefine`](@ref)) and
`"keep_model"` ([`KeepModel`](@ref)).
"""
const MODEL_UPDATE_TAGS = TagRegistry(:model_update, "", "weighted_refine" => WeightedRefine, "keep_model" => KeepModel;
                                      retired = ("keep" => "keep_model",), paths = [r"^(.*\.)?model_update(\.type)?$"])
"""
    NUISANCE_TAGS

The nuisance-policy registries of the posterior-weight EM, one
VisualGeometryToolkitCore `TagRegistry` per nuisance part, as a named tuple:
`scale` (`"estimated"`, `"fixed_s2"`), `inlier_prior` (`"estimated"`,
`"fixed_prior"`) and `nu` (`"estimated"`, `"fixed_nu"`, `"consensus_dof"`).
"""
const NUISANCE_TAGS = (
    scale = TagRegistry(:scale_policy, "", "estimated" => Estimated, "fixed_s2" => FixedS2;
                        retired = ("estimate" => "estimated", "fixed" => "fixed_s2"),
                        paths = [r"^(.*\.)?nuisance\.scale(\.type)?$"]),
    inlier_prior = TagRegistry(:inlier_prior_policy, "", "estimated" => Estimated, "fixed_prior" => FixedPrior;
                               retired = ("estimate" => "estimated", "fixed" => "fixed_prior"),
                               paths = [r"^(.*\.)?nuisance\.inlier_prior(\.type)?$"]),
    nu = TagRegistry(:nu_policy, "", "estimated" => Estimated, "fixed_nu" => FixedNu, "consensus_dof" => ConsensusDof;
                     retired = ("estimate" => "estimated", "fixed" => "fixed_nu", "partition_dof" => "consensus_dof"),
                     paths = [r"^(.*\.)?nuisance\.nu(\.type)?$"]),
)

"""
    STOP_TAGS

The stop-rule registry of the posterior-weight EM (VisualGeometryToolkitCore's
`TagRegistry`): `"no_improvement"` ([`NoImprovementStop`](@ref): the incumbent's
cost, returning the incumbent) and `"parameter_change"`
([`ParameterChangeStop`](@ref), `{ type = "parameter_change", rtol = … }`: the
relative change of the parameters, returning the last iterate).
"""
const STOP_TAGS = TagRegistry(:stop, "Stop", "no_improvement" => NoImprovementStop, "parameter_change" => ParameterChangeStop;
                              paths = [r"^(.*\.)?(mixture_em|residual_mixture\.config)\.stop(\.type)?$"])

function _tagged_from_toml(tags, v, section::AbstractString)
    known = sort(collect(keys(tags)))
    tag, d = v isa AbstractString ? (v, nothing) :
        v isa AbstractDict ? (haskey(v, "type") ? (v["type"], v) :
            throw(ArgumentError("[$section] needs a `type` (one of $known)"))) :
        throw(ArgumentError("[$section] must be a tag (one of $known) or a table with a `type`, got $(repr(v))"))
    T = try
        tags[tag]   # an unknown or retired tag is refused, a retired one naming its successor
    catch e
        e isa ArgumentError || rethrow()
        throw(ArgumentError("[$section] $(e.msg)"))
    end
    fkeys = String[toml_key(T, f) for f in fieldnames(T) if f isa Symbol]
    if d === nothing
        isempty(fkeys) || throw(ArgumentError(
            "[$section] $(repr(tag)) needs its $(join(fkeys, ", ")): spell it { type = $(repr(tag)), … }"))
        return T()
    end
    _check_keys(d, ["type"; fkeys], section)
    # by keyword, Core's one construction from a table (a missing key named); the values as written, for `T`'s own checks
    return VgtkCore.construct_from_table(T, d; skip = ("type",), section, from_toml = (_, _, v) -> v)
end

function _tagged_to_toml(tags, x)
    tag = only(k for (k, T) in tags if x isa T)
    fieldcount(typeof(x)) == 0 && return tag
    d = Dict{String, Any}("type" => tag)
    for f in fieldnames(typeof(x))
        d[toml_key(typeof(x), f::Symbol)] = getfield(x, f)
    end
    return d
end

_model_update_from_toml(v, section::AbstractString) = _tagged_from_toml(MODEL_UPDATE_TAGS, v, section)
_stop_from_toml(v, section::AbstractString) = _tagged_from_toml(STOP_TAGS, v, section)

function _nuisance_from_toml(d, section::AbstractString)
    d isa AbstractDict || throw(ArgumentError("[$section] must be a table of $(join(keys(NUISANCE_TAGS), ", "))"))
    _check_keys(d, [String(k) for k in keys(NUISANCE_TAGS)], section)
    for k in keys(NUISANCE_TAGS)
        haskey(d, String(k)) || throw(ArgumentError("[$section] needs `$k`"))
    end
    return NamedTuple{keys(NUISANCE_TAGS)}(
        Tuple(_tagged_from_toml(NUISANCE_TAGS[k], d[String(k)], "$section.$k") for k in keys(NUISANCE_TAGS))
    )
end

toml_field(c::MixtureEmConfig, ::Val{:model_update}) = _tagged_to_toml(MODEL_UPDATE_TAGS, c.model_update)
toml_field(c::MixtureEmConfig, ::Val{:stop}) = _tagged_to_toml(STOP_TAGS, c.stop)
toml_field(c::MixtureEmConfig, ::Val{:nuisance}) =
    Dict{String, Any}(String(k) => _tagged_to_toml(NUISANCE_TAGS[k], c.nuisance[k]) for k in keys(NUISANCE_TAGS))

_from_toml(::Type{<:MixtureEmConfig}, ::Val{:model_update}, v) = _model_update_from_toml(v, "residual_mixture.config.model_update")
_from_toml(::Type{<:MixtureEmConfig}, ::Val{:nuisance}, v) = _nuisance_from_toml(v, "residual_mixture.config.nuisance")
_from_toml(::Type{<:MixtureEmConfig}, ::Val{:stop}, v) = _stop_from_toml(v, "residual_mixture.config.stop")
_from_toml(::Type{<:MixtureEmConfig}, ::Val{:max_iter}, v) = convert(Int, v)

"""
    mixture_em_from_toml(table; section = "residual_mixture.config") -> MixtureEmConfig

Build a [`MixtureEmConfig`](@ref) from its TOML table: present keys override,
absent keys inherit `configs/default.toml`'s `[residual_mixture.config]`, and an unknown
key, tag or tag field is an `ArgumentError`.
"""
function mixture_em_from_toml(d::AbstractDict; section::AbstractString = "residual_mixture.config")
    _check_keys(d, allowed_keys(MixtureEmConfig), section)
    return MixtureEmConfig(; _table_kwargs(MixtureEmConfig, d)...)
end

config_dict(c::MixtureEmConfig) = toml_table(c)
