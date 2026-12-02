# =============================================================================
# kind_test_helpers.jl — the helpers of the tests of a kind, this package's and its owners' (a kind of another package,
# kind_spec.jl): a body read back as another record that embeds it reads it, a valid record (a file, or one parsed)
# edited into one a reader is to refuse, and two parsed records compared as records (the migrations' check too).
# Public so a kind's owner tests its kinds with the same helpers.
# =============================================================================

"""
    nested_roundtrip(T, x; style = VgioStyle(), kw...) -> T

`x` as the body of another record (`{"body": x}`), lowered on `style`, written,
parsed and lifted back as a `T` (`kw` to `JSON.lift`): the value a record of
another kind that embeds `x` reads. A kind's test checks that its body nests:
`nested_roundtrip(AbstractVignetting, v; style) == v`.
"""
nested_roundtrip(::Type{T}, x; style::VgioStyle = VgioStyle(), kw...) where {T} =
    JSON.lift(style, T, JSON.parse(JSON.json((body = x,); style)).body; kw...)

"""
    edited_copy(f, src, dst = joinpath(dirname(src), "edited.json")) -> String
    edited_copy(f, record::AbstractDict, dst) -> String

A copy of a record, edited by `f(t)` (a key removed, a value changed) and
written as JSON to `dst`, which is returned: a record a reader is to refuse,
made from a valid one. The record is the file `src`, parsed into mutable
dictionaries, or a record already parsed (`record` itself is left as it is:
`f` edits a deep copy) —
`@test_throws ArgumentError load(T, edited_copy(t -> delete!(t, "units"), path))`.
Nothing is checked or added: the copy is written as `f` left it, the envelope
(`schema`, `generator`, `units`, `conventions`) included, so it may be any
malformed record ([`write_record`](@ref) is the checked writer of a valid one).
"""
function edited_copy(f, record::AbstractDict, dst::AbstractString)
    t = deepcopy(record)
    f(t)
    write(dst, JSON.json(t))
    return String(dst)
end
edited_copy(f, src::AbstractString, dst::AbstractString = joinpath(dirname(src), "edited.json")) =
    edited_copy(f, JSON.parse(read(src, String); dicttype = Dict{String, Any}), dst)

"""
    same_record(a, b; envelope = false, exact = false) -> Bool

Whether two PARSED records (the dictionaries and arrays `JSON.parse` or
`TOML.parse` returns, with `String` or `Symbol` keys) are the same record: the
same keys, every array element by element, every leaf equal. The envelope's
top-level keys (`schema`, `generator`, `units`, `conventions`) are left aside
unless `envelope = true`: two writes of one record under two schema versions
or two writers compare equal, the caller comparing what of the envelope it
needs. A number equals a number of the same value (`3 == 3.0`: a file printed an
integral float as an integer), a `Bool` only the same `Bool` (`true` is not
`1`), every other leaf by `isequal`. `exact = true` asks more of every leaf: the
same type too (`3` is not `3.0`), as a round trip through a format that must
reproduce the text it read (a TOML rewrite) is checked; an array's own type is
never compared (a TOML round trip turns a `Vector{Any}` into a `Vector{String}`).

Not [`same_value`](@ref), which compares TYPED records (a length within the
codec's ulps); this compares the trees a file parses to.
"""
same_record(a, b; envelope::Bool = false, exact::Bool = false) = _same_record(a, b, exact, envelope ? () : _ENVELOPE_KEYS)

function _same_record(a::AbstractDict, b::AbstractDict, exact::Bool, aside)
    ka = Dict(String(k) => k for k in keys(a) if !(String(k) in aside))
    kb = Dict(String(k) => k for k in keys(b) if !(String(k) in aside))
    return keys(ka) == keys(kb) && all(s -> _same_record(a[ka[s]], b[kb[s]], exact, ()), keys(ka))
end
_same_record(a::AbstractVector, b::AbstractVector, exact::Bool, aside) =
    length(a) == length(b) && all(_same_record(x, y, exact, ()) for (x, y) in zip(a, b))
_same_record(a, b, exact::Bool, aside) = exact ? typeof(a) === typeof(b) && isequal(a, b) : _same_leaf(a, b)
_same_leaf(a::Real, b::Real) = (a isa Bool || b isa Bool) ? a === b : a == b
_same_leaf(a, b) = isequal(a, b)
