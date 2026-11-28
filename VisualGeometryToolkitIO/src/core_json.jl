# =============================================================================
# Quantities, sizes and feature frames on the style — one codec, `JSON.lower` / `JSON.lift`
# =============================================================================
#
# Every number a record holds is in a unit the file's `units` object declares
# (the envelope, validate.jl; the style carries it, style.jl), never in one of
# its own: a length in `units.length`, or in a ROLE of `units.length_roles` (a
# board's pattern in pt), decimal-exact through `write_length`/`read_length`; a
# pixel count as its number of pixels; a density in `units.density`; an angle
# in radians. A value is written by `JSON.lower(::VgioStyle, x)` and read by
# `JSON.lift(::VgioStyle, T, x)` — StructUtils' functions, on IO's own style
# (no piracy) — as every VGC value a record embeds.
#
# WHAT A NUMBER IS, on read, is the field's to say: a pixel is dimensionless, so
# `640` cannot say whether it is 640 px, 640 mm or a plain 640. A field says it
# by its FIELD TAGS, StructUtils' fourth argument of `lower`/`lift`:
#
#   (; quantity = :length | :pixel | :density[, role = <a length role>])
#
# A lift without tags reads plain numbers (a frame's pixel coordinates, an image
# size in pixels counted as numbers). A writer lowers a quantity by its
# dimension (a length in the role its tags name, `:world` — `units.length` —
# otherwise); a tagged writer's value is checked against its tag, so nothing is
# written as a number its reader's tag would read as something else.
#
# THE FRAME CODEC is one codec over VisualGeometryToolkitCore's FeatureFrame
# interface (conventions/feature-frames.md, persisted-geometry.md): a frame is
# its `center` and its shape, each type a case of one method pair; an uncertain
# frame adds its `covariance` over the frame's `frame_dof` parameters, centre
# first, in the storage it holds (transform_schema.jl's `_cov_json`, the one
# covariance encoding). PointFrame is the 2-DOF case: `{"center"}` and the
# uncertain point's 2×2. A detection file (`vgio/detection`, detection_schema.jl)
# is built of these.
#
# UnitContract's own layout (`{"world", "density", "lengths"}`) is retired:
# a record's units are the envelope's. `migrate_units` gives the units object of
# a record that declared that layout (an owner's version step).

# -----------------------------------------------------------------------------
# One quantity
# -----------------------------------------------------------------------------

const _QUANTITY_TAGS = (:length, :pixel, :density)

# The quantity tag of a value, from its dimension (`:plain` for a plain number).
_quantity_of(::Real) = :plain
function _quantity_of(q::Quantity)
    d = dimension(q)
    d == dimension(m) && return :length
    d == dimension(px) && return :pixel
    d == dimension(dpi) && return :density
    throw(ArgumentError("a quantity of dimension $(repr(d)) ($q) has no declared unit: a record declares lengths, pixel counts and densities"))
end

# A field's tags: what its numbers are, and the length role.
function _tag_quantity(tags::NamedTuple)
    q = get(tags, :quantity, :plain)
    (q === :plain || q in _QUANTITY_TAGS) ||
        throw(ArgumentError("a field's `quantity` tag is one of :length, :pixel, :density, got $(repr(q))"))
    role = get(tags, :role, :world)
    (role === :world || q === :length) ||
        throw(ArgumentError("a length role ($(repr(role))) is for lengths; a field of $(repr(q)) has none"))
    return q, role
end

"""
    snap_integer(v) -> Real

A file number as a record writes it: an integral value as an `Int` (`640`,
`300`: a pixel count or a density), anything else as it is — a float that is
not integral or lies past Float64's exact integers, an integer past `Int`'s
range, a `Bool` (a flag is not a number: `true` stays `true`), a `Rational`
that is not integral as its `Float64`. A length is the Float64
[`write_length`](@ref) returns and is not snapped.
"""
snap_integer(v::AbstractFloat) = (isinteger(v) && abs(v) < maxintfloat(Float64)) ? Int(v) : v
snap_integer(v::Integer) = typemin(Int) <= v <= typemax(Int) ? Int(v) : v
snap_integer(v::Bool) = v   # a flag, not a number
snap_integer(v::Rational) = isinteger(v) ? Int(v) : Float64(v)
snap_integer(v) = v

# A value as the number the style declares for it, under the field's tags: a
# plain number as it is (its tag `:plain`); a quantity by its dimension, which
# the tag (when it states one) must match.
function _number_json(s::VgioStyle, x, tags::NamedTuple)
    k = _quantity_of(x)
    q, role = _tag_quantity(haskey(tags, :quantity) ? tags : merge(tags, (quantity = k,)))   # untagged: what the value is
    k !== q && throw(
        ArgumentError("a field of $(repr(q)) holds $(x), a $(k) value: it would read back as something else")
    )
    k === :plain && return x isa AbstractFloat ? Float64(x) : x   # a Float32 exactly, as its Float64
    k === :length && return role === :world ? _leaf_length(x, s.length_unit) : write_length(x::Quantity, role_unit(s.contract, role))
    k === :pixel && return snap_integer(Float64(ustrip(px, x)))
    return snap_integer(Float64(ustrip(s.contract.density, x)))
end
# …and back: the number `x` a field of these tags holds.
function _number_from_json(s::VgioStyle, x, tags::NamedTuple)
    q, role = _tag_quantity(tags)
    v = _number(x, q === :plain ? "a plain field" : "a $(q) field")
    q === :plain && return v
    q === :length && return read_length(v, role_unit(s.contract, role))
    q === :pixel && return Float64(v) * px
    return Float64(v) * s.contract.density
end

# A quantity field holds a number; anything else is refused, an object naming
# the retired `{value, unit}` form.
_refuse_quantity(x::Union{AbstractDict, NamedTuple}, what) = throw(
    ArgumentError(
        "$(what) holds an object, $(repr(x)); a quantity is a number in the file's declared unit " *
            "(the {value, unit} form is read only where an earlier schema version held it, by its owner's " *
            "version step on load; vgio_migrate rewrites such a file)"
    )
)
_refuse_quantity(x, what) = throw(ArgumentError("$(what) holds a number, got $(repr(x))"))
_number(x, what) = (x isa Real && !(x isa Bool)) ? x : _refuse_quantity(x, what)


# What a lift of these reads: a value of the parsed tree (a number, or what a quantity field must not hold —
# a string, null, an object, an array, refused by name), and an object of it; never JSON.jl's lazy values,
# whose own `lift` methods these would otherwise overlap.
const _ParsedObject = Union{Record, AbstractDict{String, Any}, AbstractDict{Symbol, Any}}
const _ParsedValue = Union{Real, AbstractString, Nothing, Vector{Any}, _ParsedObject}

# A quantity, by its dimension (a length in the `:world` role, or the role its tags name).
JSON.lower(s::VgioStyle, q::Quantity) = _number_json(s, q, (;))
JSON.lower(s::VgioStyle, q::Quantity, tags::NamedTuple) = _number_json(s, q, tags)
JSON.lift(s::VgioStyle, ::Type{<:Quantity}, x::_ParsedValue, tags::NamedTuple) = (
    haskey(tags, :quantity) || throw(ArgumentError("a quantity's field states what it is: tags (; quantity = :length | :pixel | :density)"));
    _number_from_json(s, x, tags)
)

# -----------------------------------------------------------------------------
# Size2: {"width", "height"}
# -----------------------------------------------------------------------------

JSON.lower(s::VgioStyle, sz::Size2, tags::NamedTuple = (;)) =
    (width = _number_json(s, sz.width, tags), height = _number_json(s, sz.height, tags))
JSON.lift(s::VgioStyle, ::Type{<:Size2}, x::_ParsedObject, tags::NamedTuple = (;)) =
    Size2(width = _number_from_json(s, _getkey(x, :width), tags), height = _number_from_json(s, _getkey(x, :height), tags))

# -----------------------------------------------------------------------------
# The retired UnitContract layout: an owner's version step
# -----------------------------------------------------------------------------

"""
    migrate_units(declaration) -> Dict{String, Any}

The IO 0.10 `units` object (the envelope's: `length`, `time`, `angle`, `pixel`,
`density`, `radiance`, `length_roles`) of a record that declared its units in
the retired UnitContract layout, `{"world": "mm", "density": "dpi", "lengths":
{"pattern": "pt"}}` (a BlobBoards board before IO 0.10): `world` is `length`,
the further roles `length_roles`, a missing `density` dpi (the layout's own
rule), and what the layout never declared is what its records meant — colmap
pixels, seconds, radians, a relative radiance. For an owner's version step
([`migrate_schema`](@ref)); a 0.10 record states no units of its own
([`write_record`](@ref) writes the style's). An `ArgumentError` for a unit
name that is not registered or of the wrong dimension, and for `world` named
again under `lengths`.
"""
function migrate_units(d::Union{AbstractDict, NamedTuple})
    world = parse_unit(String(_getkey(d, :world)))
    density = _haskey(d, :density) ? parse_unit(String(_getkey(d, :density))) : dpi
    roles = _haskey(d, :lengths) ? _getkey(d, :lengths) : Dict{String, Any}()
    roles isa Union{AbstractDict, NamedTuple} ||
        throw(ArgumentError("a units declaration's `lengths` is an object of role => unit name, got $(repr(roles))"))
    ls = NamedTuple(Symbol(k) => parse_unit(String(v)) for (k, v) in pairs(roles))
    haskey(ls, :world) && throw(ArgumentError("a units declaration names `world` twice: at its top level and under `lengths`"))
    return _lower(_units_json(VgioStyle(UnitContract(density, merge((world = world,), ls)))))
end

# -----------------------------------------------------------------------------
# THE frame codec: every FeatureFrame a case
# -----------------------------------------------------------------------------

# The tag of each frame type in a file (the tag rule: snake_case of its name).
const _FRAME_TAGS = VgtkCore.TagRegistry(:feature_frame, "",
    "point_frame" => PointFrame, "disc" => Disc, "oriented_disc" => OrientedDisc,
    "elliptic_frame" => EllipticFrame, "affine_frame" => AffineFrame)

# A frame's shape after its centre, per type: its keys and values (a matrix in rows), and back.
_shape_json(::PointFrame, n) = (;)
_shape_json(f::Disc, n) = (sigma = n(f.σ),)
_shape_json(f::OrientedDisc, n) = (sigma = n(f.σ), angle = _angle_json(f.θ))
_shape_json(f::EllipticFrame, n) = (shape_matrix = _rows_json(f.S, n),)
_shape_json(f::AffineFrame, n) = (affine_matrix = _rows_json(f.A, n),)
_rows_json(M, n) = [[n(M[1, 1]), n(M[1, 2])], [n(M[2, 1]), n(M[2, 2])]]
_angle_json(θ::Real) = Float64(θ)   # radians (`units.angle`)

_frame_from(::Type{<:PointFrame}, ::Type{T}, c, x, n) where {T} = PointFrame{T}(c)
_frame_from(::Type{<:Disc}, ::Type{T}, c, x, n) where {T} = Disc{T}(c, n(_getkey(x, :sigma)))
_frame_from(::Type{<:OrientedDisc}, ::Type{T}, c, x, n) where {T} =
    OrientedDisc{T}(c, n(_getkey(x, :sigma)), T(_number(_getkey(x, :angle), "an angle")))
_frame_from(::Type{<:EllipticFrame}, ::Type{T}, c, x, n) where {T} = EllipticFrame{T}(c, _rows_from(_getkey(x, :shape_matrix), T, n))
_frame_from(::Type{<:AffineFrame}, ::Type{T}, c, x, n) where {T} = AffineFrame{T}(c, _rows_from(_getkey(x, :affine_matrix), T, n))
_rows_from(r, ::Type{T}, n) where {T} = SMatrix{2, 2, T, 4}(n(r[1][1]), n(r[2][1]), n(r[1][2]), n(r[2][2]))

# The element type a lift builds: the type's own parameter, Float64 for a plain
# frame named without one, a quantity's for a tagged one.
_frame_eltype(::Type{<:FeatureFrame{T}}, tags) where {T} = T
_frame_eltype(::Type{<:FeatureFrame}, tags) = first(_tag_quantity(tags)) === :plain ? Float64 : BaseQuantity

"""
    JSON.lower(s::VgioStyle, f::FeatureFrame[, tags])
    JSON.lower(s::VgioStyle, u::Uncertain{<:FeatureFrame})
    JSON.lift(s::VgioStyle, F::Type{<:FeatureFrame}, x[, tags])
    JSON.lift(s::VgioStyle, Uncertain{F}, x)

THE frame codec, one over VisualGeometryToolkitCore's FeatureFrame interface:
a frame is `{"center": [x, y]}` and its shape — a `PointFrame` nothing, a
`Disc` `"sigma"`, an `OrientedDisc` `"sigma"` and `"angle"` (radians), an
`EllipticFrame` `"shape_matrix"` and an `AffineFrame` `"affine_matrix"`, each
in rows. Its numbers are plain (pixel coordinates in the file's pixel frame) or
quantities under the field's tags (`(; quantity = :length[, role])`). The lift
builds `F`'s element type (`PointFrame{Float32}` reads Float32; a type without
one plain Float64).

An uncertain frame adds its `"covariance"`: the frame's `frame_dof` ×
`frame_dof` covariance over its parameters, the centre `(x, y)` first, in the
storage it holds (rows, `{"diagonal": […]}`, `{"isotropic": λ}`); a
`PointFrame`'s is the uncertain point's 2×2. Its entries are the frame's own
numbers' (px², never converted): an uncertain frame holds plain numbers. A
covariance of another size, a non-finite one (a detection states why it has
none: `vgio/detection`'s `covariance_status`) and a labeled one are an
`ArgumentError`. A precision form is written as its covariance and reads back
as one.

```jldoctest
julia> import JSON

julia> s = VgtkIO.VgioStyle();

julia> JSON.json(OrientedDisc(1.0, 2.0, 3.0, 0.5); style = s)
"{\\"center\\":[1.0,2.0],\\"sigma\\":3.0,\\"angle\\":0.5}"

julia> u = Uncertain(PointFrame(10.5, 20.25), CovMat{2, Float64}(0.5, 0.0, 0.0, 0.25));

julia> JSON.json(u; style = s)
"{\\"center\\":[10.5,20.25],\\"covariance\\":[[0.5,0.0],[0.0,0.25]]}"

julia> JSON.lift(s, Uncertain{PointFrame{Float64}}, JSON.parse(JSON.json(u; style = s))) == u
true
```
"""
function JSON.lower(s::VgioStyle, f::FeatureFrame, tags::NamedTuple = (;))
    n = x -> _number_json(s, x, tags)
    return merge((center = [n(f.center[1]), n(f.center[2])],), _shape_json(f, n))
end
function JSON.lift(s::VgioStyle, ::Type{F}, x::_ParsedObject, tags::NamedTuple = (;)) where {F <: FeatureFrame}
    T = _frame_eltype(F, tags)
    n = v -> T(_number_from_json(s, v, tags))
    c = _getkey(x, :center)
    return _frame_from(F, T, Point2{T}(n(c[1]), n(c[2])), x, n)
end

function JSON.lower(s::VgioStyle, u::Uncertain{<:FeatureFrame})
    f = geom(u)
    Σ = cov(u)
    f isa FeatureFrame{<:Real} ||
        throw(ArgumentError("an uncertain frame's covariance is in its own numbers' units (px²): its frame holds plain numbers, got $(typeof(f))"))
    _frame_cov_size(f, Σ)
    _covariance_label(Σ) <: UnlabeledFrame ||
        throw(ArgumentError("a frame's covariance is unlabeled in a file (its frame is the detection's); got one labeled $(_covariance_label(Σ))"))
    all(isfinite, Σ) || throw(ArgumentError(
        "a frame's covariance is finite; a detection without one omits it and states its `covariance_status` (vgio/detection)"))
    return merge(JSON.lower(s, f), (covariance = _cov_json(Σ),))
end
JSON.lift(s::VgioStyle, ::Type{<:Uncertain{F}}, x::_ParsedObject) where {F <: FeatureFrame} = _uncertain_frame(JSON.lift(s, F, x), _getkey(x, :covariance))
# The frame with the covariance `c` (a wire form) over its parameters.
function _uncertain_frame(f::FeatureFrame, c)
    Σ = _cov_matrix(c isa NamedTuple ? _lower(c) : c, frame_dof(f))
    return Uncertain(f, CovMat(Σ))
end
_covariance_label(::CovMat{N, T, M, C}) where {N, T, M, C} = C
_frame_cov_size(f, Σ) = size(Σ, 1) == frame_dof(f) || throw(ArgumentError(
    "a $(nameof(typeof(f)))'s covariance is over its $(frame_dof(f)) parameters (frame_dof: the centre (x, y) first, then its shape), got $(size(Σ, 1))×$(size(Σ, 2))"))

# -----------------------------------------------------------------------------
# THE REGION BODY: a 2-D region of Core's, tagged
# -----------------------------------------------------------------------------
#
#   {"rect": [x, y, w, h]} | {"ellipse": [cx, cy, a, b, θ]} | {"circle": [cx, cy, r]}
#     | {"polygon": {"center": [cx, cy], "vertices": [[x, y], …]}}
#     | {"intersection": [<region>, <region>]} | {"whole_plane": {}}
#
# Its leaves are the positional records style.jl writes and reads (and validate.jl's `_AREA`, `_ELLIPSE` and `_CIRCLE`
# check), each under its tag; an intersection is Core's binary `RegionIntersection`, its two parts in order (nest one for
# more); the whole plane is Core's `WholePlane`. Its numbers are PIXELS in the file's `units.pixel` frame, moved from and
# to Core's canonical frame by Core's one action of a pixel-frame map on every region (`SimilarityMap`). A camera's lens
# coverage is this body restricted to its leaves (camera_schema.jl).

# The leaves: each tag's Core type, its positional spec, and the entries of it that are extents (positive).
const _REGION_LEAVES = (
    rect = (type = Rect2, spec = _AREA, extents = (3, 4)),
    ellipse = (type = Ellipse, spec = _ELLIPSE, extents = (3, 4)),
    circle = (type = Circle, spec = _CIRCLE, extents = (3,)),
)
const _RegionLeaf = Union{Rect2, Ellipse, Circle}
const _RegionValue = Union{_RegionLeaf, PolygonRegion, RegionIntersection, WholePlane}
# A star polygon (Core's `PolygonRegion`: the valid domain of a lens that is not radially symmetric): its centre and its
# vertex ring, counter-clockwise about it. Not a leaf: a lens coverage is never one. Core's constructor checks the rest
# (star-shaped about the centre) on read, an `ArgumentError`.
const _POLYGON = _Obj(:center => _XY, :vertices => _CheckedSpec(_Vec(_XY), v -> length(v) >= 3 ? nothing :
    "a polygon has at least 3 vertices, got $(length(v))"; rule = "at least 3 vertices", schema = ["minItems" => 3]))
_region_tag(::Rect2) = :rect
_region_tag(::Ellipse) = :ellipse
_region_tag(::Circle) = :circle

# THE region spec: any region (`_REGION`), or a leaf only (`_REGION_LEAF`: a camera's lens coverage). Recursive, so a
# combinator of its own (an intersection holds regions); json_schema.jl publishes it as `$defs` it refers to.
struct _RegionSpec <: _Spec
    composite::Bool        # intersections and the whole plane allowed
end
const _REGION = _RegionSpec(true)
const _REGION_LEAF = _RegionSpec(false)
_region_tags(s::_RegionSpec) =
    s.composite ? Symbol[collect(keys(_REGION_LEAVES)); :polygon; :intersection; :whole_plane] : collect(Symbol, keys(_REGION_LEAVES))
function _validate(s::_RegionSpec, x, file, at)
    tags = _region_tags(s)
    shape = join(("`$(t)`" for t in tags), ", ", " or ")
    (x isa AbstractDict && length(x) == 1) || _refuse(file, at, "a region is an object of ONE key, $(shape)")
    k = Symbol(only(keys(x)))::Symbol
    k in tags || _refuse(file, _at(at, k), "not a region$(s.composite ? "" : " here") (one of $(shape))")
    v = _getkey(x, k)
    if haskey(_REGION_LEAVES, k)
        _validate(_REGION_LEAVES[k].spec, v, file, _at(at, k))
        msg = _region_leaf_problem(k, v)
        msg === nothing || _refuse(file, _at(at, k), msg)
    elseif k === :polygon
        _validate(_POLYGON, v, file, _at(at, k))
    elseif k === :intersection
        (v isa AbstractVector && length(v) == 2) || _refuse(
            file, _at(at, k), "an intersection is two regions, [a, b] (nest one for more); got $(v isa AbstractVector ? length(v) : repr(v))")
        foreach(i -> _validate(s, v[i], file, "$(_at(at, k))[$(i)]"), 1:2)
    else
        _validate(_Obj(), v, file, _at(at, k))          # the whole plane: {}
    end
    return nothing
end
# A leaf record's own invariants (its numbers already finite reals): its extents positive, an ellipse major semi-axis
# first; the message, or `nothing`.
function _region_leaf_problem(k::Symbol, v)
    leaf = _REGION_LEAVES[k]
    bad = [first(leaf.spec.fields[i]) for i in leaf.extents if !(v[i] > 0)]
    isempty(bad) || return "the $(k)'s $(join(bad, " and ")) $(length(bad) == 1 ? "is" : "are") positive; got [$(join(v, ", "))]"
    return k === :ellipse ? _ellipse_record_problem(v, "the ellipse") : nothing
end

# Core's action of the map from one pixel frame to another, on any region.
_pixel_region_map(from, to) = SimilarityMap(EuclideanMap(from, to))
# The record of a region (in Core's canonical frame) in the style's pixel frame, and its tagged form in place.
_region_json(s::VgioStyle, r) = _region_record(s, _pixel_region_map(PixelFrame{:colmap}, _pixel_frame(s))(r))
_region_record(s::VgioStyle, r::_RegionLeaf) = NamedTuple{(_region_tag(r),)}((JSON.lower(s, r),))
_region_record(s::VgioStyle, r::RegionIntersection) = (intersection = Any[_region_record(s, r.a), _region_record(s, r.b)],)
_region_record(::VgioStyle, P::PolygonRegion) =
    (polygon = (center = Float64[P.center[1], P.center[2]], vertices = [Float64[v[1], v[2]] for v in P.vertices]),)
_region_record(::VgioStyle, ::WholePlane) = (whole_plane = (;),)
# …and back, in the record's frame: an intersection by Core's constructor, its parts as stored (never `∩`, which
# would fold two rectangles into one and a circle into its ellipse).
function _region_from(s::VgioStyle, x)
    k = Symbol(only(keys(x)))::Symbol
    v = _getkey(x, k)
    k === :intersection && return RegionIntersection(_region_from(s, v[1]), _region_from(s, v[2]))
    k === :whole_plane && return WholePlane()
    k === :polygon && return PolygonRegion([Point2{Float64}(Float64(p[1]), Float64(p[2])) for p in _getkey(v, :vertices)],
                                           (Float64(_getkey(v, :center)[1]), Float64(_getkey(v, :center)[2])))
    return JSON.lift(s, _REGION_LEAVES[k].type, convert(Vector{Any}, v))
end

"""
    JSON.lower(s::VgioStyle, r::Union{PolygonRegion, RegionIntersection, WholePlane})
    JSON.lower(s::VgioStyle, r, (; region = true))
    JSON.lift(s::VgioStyle, T, x)

THE region body: a 2-D region of VisualGeometryToolkitCore's — a `Rect2`, an
`Ellipse`, a `Circle`, a `PolygonRegion` (the valid domain of a lens that is not
radially symmetric), their `RegionIntersection` (nested to any depth) or the
`WholePlane` — as one tagged object,

    {"rect": [x, y, w, h]} | {"ellipse": [cx, cy, a, b, θ]} | {"circle": [cx, cy, r]}
      | {"polygon": {"center": [cx, cy], "vertices": [[x, y], …]}}
      | {"intersection": [<region>, <region>]} | {"whole_plane": {}}

its leaves the positional records a `Rect2`, `Ellipse` and `Circle` are
written as everywhere (extents positive, an ellipse's major semi-axis first,
θ in radians), an intersection Core's binary one with its two parts in order
(nest one for more), a polygon its star centre and its vertex ring (at least
3 vertices, star-shaped about the centre: Core's constructor checks it on read).
The numbers are PIXELS in the file's `units.pixel`
frame: the writer moves the region from Core's canonical frame into the
style's pixel frame and the reader back, by Core's action of the pixel-frame
map on every region. A camera's `lens_coverage` is this body restricted to
its leaves.

A polygon, an intersection or the whole plane is lowered by the two-argument form; a
leaf lowers to its positional record there, so a field that holds any region
asks for the region body by the tag `(; region = true)` (which an
intersection and the whole plane take too). The lift reads the body from an
object (a leaf's positional record is an array) into `T`, a region type or a
`Union` of them (`Union{Rect2, RegionIntersection}`, …); a region of another
type is an `ArgumentError`. A parsed record is checked first (an unknown
tag, an intersection of other than two regions, a degenerate leaf: an
`ArgumentError` naming its place), and an intersection is read as stored,
through `RegionIntersection`'s constructor (never `∩`, which folds two
rectangles into one), so the value reads back with its type.

```julia
s = VgtkIO.VgioStyle()
r = RegionIntersection(Rect2(0.0, 0.0, 1920.0, 1200.0), Ellipse(Point2(960.0, 600.0), 700.0, 650.0, 0.0))
JSON.json((initial_region = r,); style = s)
# {"initial_region":{"intersection":[{"rect":[0.0,0.0,1920.0,1200.0]},{"ellipse":[960.0,600.0,700.0,650.0,0.0]}]}}
JSON.lift(s, typeof(r), JSON.parse(JSON.json(r; style = s))) == r     # true
```
"""
JSON.lower(s::VgioStyle, r::Union{PolygonRegion, RegionIntersection, WholePlane}) = _region_json(s, r)
JSON.lower(s::VgioStyle, r::_RegionValue, tags::NamedTuple) = get(tags, :region, false) === true ? _region_json(s, r) : JSON.lower(s, r)
function JSON.lift(s::VgioStyle, ::Type{T}, x::_ParsedObject, tags::NamedTuple = (;)) where {T <: _RegionValue}
    x isa AbstractDict && _validate(_REGION, x, "a region", "")
    r = _pixel_region_map(_pixel_frame(s), PixelFrame{:colmap})(_region_from(s, x))
    r isa T || throw(ArgumentError("a region read as $(T): the record holds $(typeof(r))"))
    return r
end

"""
    migrate_region(body) -> Dict{String, Any}

The region body `body` (a parsed object) as written before VisualGeometryToolkitIO 0.12, as
the current one: a polygon's star centre is stored under `"center"` (it was `"centre"`;
the American spelling of identifiers, decision 11), through every intersection's parts
to any depth; any other part is returned as it is. For the version step
([`migrate_schema`](@ref)) of a kind that embeds a region body (a record of an earlier
version holds the old key); a body already current is returned unchanged. An
`ArgumentError` for a polygon that holds both keys.
"""
function migrate_region(x::AbstractDict)
    length(x) == 1 || return Dict{String, Any}(String(k) => v for (k, v) in pairs(x))
    k, v = String(only(keys(x))), only(values(x))
    k == "intersection" && v isa AbstractVector &&
        return Dict{String, Any}(k => Any[p isa AbstractDict ? migrate_region(p) : p for p in v])
    (k == "polygon" && v isa AbstractDict) || return Dict{String, Any}(k => v)
    p = Dict{String, Any}(String(a) => b for (a, b) in pairs(v))
    if haskey(p, "centre")
        haskey(p, "center") && throw(ArgumentError("a region body's polygon holds both \"centre\" and \"center\""))
        p["center"] = pop!(p, "centre")
    end
    return Dict{String, Any}(k => p)
end

# THE TERMINATION RECORD of a FitResult, `{"retcode", "stop_rule", "iterations", "rms", "n"}`: its return code and stop
# rule by name, its loop count `r.stats.nsteps` (persisted as `iterations`), its RMS and residual count. The one record
# a kind that stores a fit's outcome embeds, by `body_spec(FitResult)` (kind_spec.jl); the estimate, the metadata and
# the other work counters are not part of it. A change of its keys is a version step. A result that reports no
# residual (a closed form's, `rms` NaN: core-0.14-spec §2) stores `"rms": null` — JSON has no NaN — and reads back NaN;
# a number is ≥ 0, as every record written before null was allowed holds (they read as before).
const _RETCODES = instances(VgtkCore.ReturnCode.T)
const _STOP_RULES = instances(VgtkCore.StopRule)
const _RETCODE_NAMES = map(c -> String(Symbol(c)), _RETCODES)
const _STOP_RULE_NAMES = map(r -> String(Symbol(r)), _STOP_RULES)
const _FIT_RECORD = _CheckedSpec(
    _Obj(:retcode => _Named(in(_RETCODE_NAMES), "a ReturnCode name"), :stop_rule => _Named(in(_STOP_RULE_NAMES), "a StopRule name"),
         :iterations => _Int(), :rms => _OrNull(_Real()), :n => _Int()),
    x -> (x[:iterations] >= 0 && x[:n] >= 0 && (x[:rms] === nothing || x[:rms] >= 0)) ? nothing :
        "a fit's iterations, rms and n are ≥ 0 (rms null: none reported)";
    rule = "iterations, rms and n are ≥ 0; rms is null when the fit reports none (NaN)",
    schema = [Dict("properties" => Dict("iterations" => Dict("minimum" => 0), "n" => Dict("minimum" => 0), "rms" => Dict("minimum" => 0)))],
)
JSON.lower(::VgioStyle, r::FitResult) = (retcode = String(Symbol(r.retcode)), stop_rule = String(Symbol(r.stop_rule)),
                                         iterations = r.stats.nsteps, rms = isnan(r.rms) ? nothing : r.rms, n = r.n)
# …and back, a `FitResult{Nothing, Nothing}`: `stats` is `SolveStats(; nsteps = iterations)` (the other counters `0`),
# a null `rms` NaN.
JSON.lift(::VgioStyle, ::Type{<:FitResult}, x::Record) =
    FitResult(nothing, _named_instance(_RETCODES, _RETCODE_NAMES, x.retcode::String, "ReturnCode"),
              _named_instance(_STOP_RULES, _STOP_RULE_NAMES, x.stop_rule::String, "StopRule"),
              SolveStats(; nsteps = x.iterations::Integer), x.rms === nothing ? NaN : x.rms::Real, x.n::Integer, nothing)

# THE stored-format reader of a termination written before FitResult carried a record: the legacy spelling a record of
# Core ≤ 0.13 stores (a session's `"retcode": "converged"`), its row of Core 0.13's one table, verbatim. `nothing` in
# the rule's place is the caller's `rule` (the tolerance a successful or stalled stop of that loop fired).
const _LEGACY_TERMINATIONS = (
    "converged" => (VgtkCore.ReturnCode.Success, nothing),
    "solved" => (VgtkCore.ReturnCode.Success, VgtkCore.ClosedForm),
    "stalled" => (VgtkCore.ReturnCode.Stalled, nothing),
    "max_iterations" => (VgtkCore.ReturnCode.MaxIters, VgtkCore.IterationCap),
    "max_time" => (VgtkCore.ReturnCode.MaxTime, VgtkCore.TimeCap),
    "solve_failed" => (VgtkCore.ReturnCode.Failure, VgtkCore.NonFinite),
    "degenerate" => (VgtkCore.ReturnCode.InitialFailure, VgtkCore.NoRule),
    # a RANSAC's former local-optimization statuses
    "not_run" => (VgtkCore.ReturnCode.Default, VgtkCore.NoRule),
    "guard_kept_seed" => (VgtkCore.ReturnCode.Success, VgtkCore.SeedKept),
    "no_lo" => (VgtkCore.ReturnCode.Success, VgtkCore.ClosedForm),
    "thin_partition" => (VgtkCore.ReturnCode.InitialFailure, VgtkCore.NoRule),
)

"""
    termination_from_legacy(retcode::AbstractString, rule::StopRule = NoRule) -> (ReturnCode.T, StopRule)

The termination record of a fit stored before VisualGeometryToolkitCore 0.14 as one legacy spelling (`"converged"`, a
session's stored `retcode`): the stored-format reader of records written before `FitResult` carried
`(r.retcode, r.stop_rule)`, for a kind's version step. `rule` is the rule a SUCCESSFUL stop of the loop that wrote it
fired (its tolerance: `CostDecrease`, `IncrementSize`, …), also the one whose postcondition a `"stalled"` stop failed;
the stored spelling does not say it, so the caller states it (`NoRule` when the step does not know it).

| stored | `ReturnCode` | `StopRule` |
|:--|:--|:--|
| `"converged"` | `Success` | `rule` |
| `"solved"` | `Success` | `ClosedForm` |
| `"stalled"` | `Stalled` | `rule` |
| `"max_iterations"` | `MaxIters` | `IterationCap` |
| `"max_time"` | `MaxTime` | `TimeCap` |
| `"solve_failed"` | `Failure` | `NonFinite` |
| `"degenerate"` | `InitialFailure` | `NoRule` |
| `"not_run"` | `Default` | `NoRule` |
| `"guard_kept_seed"` | `Success` | `SeedKept` |
| `"no_lo"` | `Success` | `ClosedForm` |
| `"thin_partition"` | `InitialFailure` | `NoRule` |

The last four are a RANSAC's former local-optimization statuses. Any other spelling (a RANSAC's `"no_model"`, whose
record its producer stated) is an `ArgumentError` listing these. A record written since stores the pair by name and
reads through `JSON.lift(style, FitResult, record)`.
"""
function termination_from_legacy(retcode::AbstractString, rule::VgtkCore.StopRule = VgtkCore.NoRule)
    k = findfirst(e -> first(e) == retcode, _LEGACY_TERMINATIONS)
    k === nothing && throw(ArgumentError(string(repr(retcode), " is no stored legacy termination (one of ",
        join(map(e -> repr(first(e)), _LEGACY_TERMINATIONS), ", "), ")")))
    code, stored = last(_LEGACY_TERMINATIONS[k])
    return (code, stored === nothing ? rule : stored)
end

# The instance of an enum whose name is `name` (`names` the instances' names, in their order).
function _named_instance(instances, names, name::String, what::String)
    i = findfirst(==(name), names)
    i === nothing && throw(ArgumentError("$(repr(name)) is no $(what) name (one of $(join(names, ", ")))"))
    return instances[i]
end
