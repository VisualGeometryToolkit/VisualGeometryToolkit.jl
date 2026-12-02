# =============================================================================
# Size2 — a width/height container (plain numbers or quantities), and
# ParametricFieldVector, the supertype that keeps a FieldVector's type under an
# eltype change (Size2's, and a downstream package's own: BlobBoards' RulerTick)
# =============================================================================

"""
    ParametricFieldVector{N, T} <: StaticArrays.FieldVector{N, T}

A `FieldVector` whose ONE type parameter is its element type: `struct
Name{T} <: ParametricFieldVector{N, T}`. What StaticArrays builds when an
operation changes the element type (`ustrip.(s)`, `2.5 .* s`, `Float32.(s)`)
is then a `Name{T2}`, not an `SVector{N, T2}`: the stack's one
`StaticArrays.similar_type` method for such a type, which no subtype
repeats. A type with another parameter (or none) is not one: it keeps
StaticArrays' default (an `SVector`), or defines its own `similar_type`.

```jldoctest
julia> using VisualGeometryToolkitCore: Size2, ParametricFieldVector, px

julia> Size2(800px, 600px) isa ParametricFieldVector{2}
true

julia> Float32.(Size2(800, 600))
2-element Size2{Float32} with indices SOneTo(2):
 800.0
 600.0
```
"""
abstract type ParametricFieldVector{N, T} <: FieldVector{N, T} end

# The one method: StaticArrays' two-argument `similar_type(F, T2)` reaches it with `Size(F)`; another size (a
# reshape, `vcat`) is what an SVector of that eltype builds, StaticArrays' default for a FieldVector.
StaticArrays.similar_type(::Type{F}, ::Type{T2}, s::StaticArrays.Size) where {N, T, T2, F <: ParametricFieldVector{N, T}} =
    s === StaticArrays.Size(F) ? Base.typename(F).wrapper{T2} : StaticArrays.similar_type(SVector{N, T}, T2, s)

"""
    Size2{T}

Width/height container with (optionally unit-carrying) elements for image
and canvas sizes.

- `width`: columns (x-axis)
- `height`: rows (y-axis)

Constructors:
- `Size2(; width, height)` keyword constructor
- `Size2(matrix)` from a matrix's `(width, height)`

Examples:
```julia
Size2(width=800, height=600)
Size2(width=210mm, height=297mm)
Size2(width=800px, height=600px)
```
"""
struct Size2{T} <: ParametricFieldVector{2, T}
    width::T   # columns, x-axis
    height::T  # rows, y-axis
end

Size2(; width, height) = Size2(width, height)
Size2(matrix::AbstractMatrix) = Size2(reverse(size(matrix))...)
Size2(matrix::StaticArrays.StaticArray{<:Tuple, <:Any, 2}) = Size2(reverse(size(matrix))...)   # vs StaticArrays' converters

# NOTE: aspect_ratio(::Size2) and area(::Size2) accessor methods live in
# base/geometry_utils.jl (the interface stubs load after this file). Size2
# deliberately has NO getproperty override — computed properties made every
# field access dynamically dispatched.

# A Size2 is a ParametricFieldVector: FlexUnits broadcasts over it and keeps the type,
# `ustrip.(px, s)` and `ubase.(s)` are Size2s. No unit method of its own.
