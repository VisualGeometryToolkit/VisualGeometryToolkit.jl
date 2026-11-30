# The golden bit records of the Core 0.14 migration: the walker, the record format and the comparator.
#
# A record is the bit pattern of every leaf of a result, by PATH:
#   - a primitive scalar (a float, an integer, a Bool, a Char, an enum) is its bits, hex, with its type;
#   - an array is its type, its size and the SHA-256 of the bits of its leaves, in index order;
#   - a struct, tuple or named tuple is its fields (`a.b.c`; a tuple's fields `a.1`); a Dict its entries,
#     sorted by key (`a[key]`); `nothing`, `missing`, a String, a Symbol, a type and a function are recorded as text.
# Two results are bit-identical, `===` leaf by leaf, exactly when their records agree on every path: a
# float's bits distinguish -0.0 from 0.0 and every NaN payload, as `===` does.
#
# The format is TSV, one line per leaf: `id \t path \t type \t value`. A run fixes the process, not the
# algorithms: one Julia thread and one BLAS thread (record.jl and replay.jl both set them).

using SHA: SHA256_CTX, update!, digest!
using TOML: TOML

const GOLDEN_DIR = @__DIR__
const RECORDS_DIR = joinpath(GOLDEN_DIR, "records")

# ---------------------------------------------------------------------------------------------------------------
# Record sets, one per CPU model: a record is exact for the CPU it was made on
# ---------------------------------------------------------------------------------------------------------------
# The bits of a float kernel depend on the CPU: the same code fuses and vectorizes differently on another
# instruction set, so a record made on one CPU model is `===` only on that model. The comparison stays exact; the
# records are keyed by the CPU instead. `records/` is the REFERENCE set: recorded by record.jl at the pre-migration
# commit, on the owner's desktop. `platforms/<slug>/` holds a REPLAYED set: the outputs of replay.jl's cases at a commit
# whose replay on the reference CPU was `===` (record_platform.jl), on one pinned node. Each set's `PLATFORM.toml` states
# its `kind` ("reference" or "replayed") and `cpu` (the model string `Sys.cpu_info()`'s first entry names); a
# replayed set also its `commit` and `node`.
const PLATFORMS_DIR = joinpath(GOLDEN_DIR, "platforms")
const PLATFORM_FILE = "PLATFORM.toml"

"""
    golden_cpu() -> String

The CPU model of this process, as `Sys.cpu_info()` names it: the key of a record set.
"""
golden_cpu() = String(strip(first(Sys.cpu_info()).model))

# A record set: its directory, its kind (`:reference` or `:replayed`), its CPU, and for a replayed set the commit it
# replayed and the node it ran on.
function _record_set(dir::AbstractString)
    f = joinpath(dir, PLATFORM_FILE)
    isfile(f) || error("golden record set `$dir` has no $PLATFORM_FILE (its kind and CPU)")
    t = TOML.parsefile(f)
    kind = get(t, "kind", "")
    kind in ("reference", "replayed") || error("$f: `kind` is \"reference\" or \"replayed\", got $(repr(kind))")
    cpu = get(t, "cpu", "")
    isempty(cpu) && error("$f: `cpu` is missing")
    if kind == "replayed"
        (haskey(t, "commit") && haskey(t, "node")) || error("$f: a replayed set states the `commit` it replayed and its `node`")
    end
    return (; dir = String(dir), kind = Symbol(kind), cpu = String(cpu), commit = get(t, "commit", nothing), node = get(t, "node", nothing))
end

"""
    record_sets(golden = GOLDEN_DIR) -> Vector

Every record set: the reference `records/` and each `platforms/<slug>/`, as `(; dir, kind, cpu, commit, node)`.
"""
function record_sets(golden::AbstractString = GOLDEN_DIR)
    p = joinpath(golden, "platforms")
    dirs = vcat([joinpath(golden, "records")], isdir(p) ? [joinpath(p, d) for d in sort!(readdir(p)) if isdir(joinpath(p, d))] : String[])
    sets = map(_record_set, dirs)
    count(s -> s.kind === :reference, sets) == 1 || error("golden: exactly one reference record set (records/), got $(count(s -> s.kind === :reference, sets))")
    return sets
end

"""
    golden_platform(cpu = golden_cpu(); golden = GOLDEN_DIR) -> record set

The record set of the CPU `cpu`. A CPU with no set is refused: the comparison is exact, and a record of another CPU
model is not `===` on this one. Two sets of one CPU are refused too.
"""
function golden_platform(cpu::AbstractString = golden_cpu(); golden::AbstractString = GOLDEN_DIR)
    sets = record_sets(golden)
    hits = filter(s -> s.cpu == cpu, sets)
    length(hits) == 1 && return only(hits)
    isempty(hits) && error("no golden record set for this CPU, \"$cpu\". The records are exact for the CPU they were made " *
        "on, and the replay compares `===` only. The sets: " *
        join(("\"$(s.cpu)\" ($(relpath(s.dir, golden)), $(s.kind)$(s.node === nothing ? "" : ", node $(s.node)"))" for s in sets), "; ") *
        ". Run on a node of a listed CPU (ci/slurm/submit_golden.sh pins one), or record a set for this CPU from a commit " *
        "whose reference replay is `===` (ci/golden/README.md).")
    error("two golden record sets for the CPU \"$cpu\": " * join((relpath(s.dir, golden) for s in hits), ", "))
end

# ---------------------------------------------------------------------------------------------------------------
# Leaves: a primitive scalar's bytes
# ---------------------------------------------------------------------------------------------------------------

_is_primitive(::Type{T}) where {T} = isprimitivetype(T)

# A type's name, fully qualified, whatever the running script has loaded: shown from a module that imports
# nothing (an exported name and a `public` one print the same, so a changed export does not move a record).
baremodule _GoldenNoImports end
# A function or type a golden group defines (in Main, or in its own module `Main.golden_<group>`, cases.jl) is
# named without that module path, so a record does not depend on where the group was evaluated.
_tstr(T) = replace(sprint(io -> show(IOContext(io, :module => _GoldenNoImports), T)), r"\bMain\.(?:golden_\w+\.)?" => "")
_hex(x) = bytes2hex(reinterpret(UInt8, [x]))

# Every leaf's bytes of `x`, in field and index order, into the hash context: the array digest. A leaf
# that is no plain bits (a String, a Symbol, nothing) enters as its text, prefixed by its kind.
function _feed!(ctx, x)
    T = typeof(x)
    if _is_primitive(T)
        update!(ctx, reinterpret(UInt8, [x]))
    elseif x isa Union{AbstractString, Symbol}
        update!(ctx, codeunits(string("s:", x, "\0")))
    elseif x === nothing || x === missing
        update!(ctx, codeunits(string("n:", x, "\0")))
    elseif x isa Union{Type, Function, Module}   # named as the walker names them (`_walk!`)
        update!(ctx, codeunits(string("t:", x isa Type ? _tstr(x) : x isa Function ? nameof(x) : x, "\0")))
    elseif x isa AbstractArray
        update!(ctx, codeunits(string("a:", join(size(x), "x"), "\0")))
        for v in x
            _feed!(ctx, v)
        end
    elseif x isa AbstractDict
        update!(ctx, codeunits(string("d:", length(x), "\0")))
        for k in sort!(collect(keys(x)); by = repr)
            _feed!(ctx, k); _feed!(ctx, x[k])
        end
    else
        for i in 1:nfields(x)
            isdefined(x, i) ? _feed!(ctx, getfield(x, i)) : update!(ctx, codeunits("u:\0"))
        end
    end
    return ctx
end

function _digest(x)
    ctx = SHA256_CTX()
    _feed!(ctx, x)
    return bytes2hex(digest!(ctx))
end

# ---------------------------------------------------------------------------------------------------------------
# The walker: a result → path => (type, value)
# ---------------------------------------------------------------------------------------------------------------

"""
    bit_record(x) -> Vector{Tuple{String, String, String}}

Every leaf of `x` as `(path, type, value)`, in walk order. The root's path is `""`; a field's `parent.name`. THE one
serialisation of a value, the record side's, the replay side's and a replayed set's alike: it runs in the latest world
(`invokelatest`), so a type or a function a group's files defined after the caller started prints by its name
(`typeof(f)`, not the `var"#f"` an older world shows) and a `showerror` method loaded since is the one used
(`exception_record`). A lock is opaque (its type only): its words are a mutex's state and owner, no result's bits.
"""
bit_record(x) = Base.invokelatest(_bit_record, x)
function _bit_record(x)
    out = Tuple{String, String, String}[]
    _walk!(out, "", x, IdDict{Any, Nothing}(), 0)
    return out
end

_join(p, s) = isempty(p) ? s : string(p, ".", s)

function _walk!(out, path, x, seen, depth)
    depth > 40 && error("bit_record: nesting deeper than 40 at `$path`")
    T = typeof(x)
    if _is_primitive(T)
        push!(out, (path, _tstr(T), _hex(x)))
    elseif x === nothing || x === missing
        push!(out, (path, _tstr(T), string(x)))
    elseif x isa Union{AbstractString, Symbol}
        push!(out, (path, _tstr(T), escape_string(string(x))))
    elseif x isa Type
        push!(out, (path, "type", _tstr(x)))              # fully qualified, whatever the process has loaded
    elseif x isa Function
        push!(out, (path, "type", string(nameof(x))))     # its name, not its module path
    elseif x isa Module
        push!(out, (path, "type", string(x)))
    elseif x isa Union{Base.AbstractLock, Base.GenericCondition, Task}
        push!(out, (path, "lock", _tstr(T)))             # a mutex's (a condition's, a task's) state and owner: no result's bits
    elseif x isa AbstractArray
        push!(out, (path, string("array ", _tstr(typeof(x)), " [", join(size(x), "x"), "]"), _digest(x)))
    elseif x isa AbstractDict
        push!(out, (path, string("dict[", length(x), "]"), ""))
        for k in sort!(collect(keys(x)); by = repr)
            _walk!(out, string(path, "[", repr(k), "]"), x[k], seen, depth + 1)
        end
    else
        if ismutable(x)
            haskey(seen, x) && (push!(out, (path, "cycle", _tstr(T))); return out)
            seen[x] = nothing
        end
        nfields(x) == 0 && (push!(out, (path, "singleton", _tstr(T))); return out)
        push!(out, (path, "struct", _tstr(T)))
        for (i, name) in enumerate(fieldnames(T))
            sub = _join(path, x isa Tuple ? string(i) : string(name))
            isdefined(x, i) ? _walk!(out, sub, getfield(x, i), seen, depth + 1) : push!(out, (sub, "undef", ""))
        end
    end
    return out
end

# ---------------------------------------------------------------------------------------------------------------
# Record files
# ---------------------------------------------------------------------------------------------------------------

_tsv_field(s) = replace(s, '\t' => "\\t", '\n' => "\\n")

"""
    write_records(group, entries; dir = RECORDS_DIR)

Write `entries` (`id => record`, in order) to `<dir>/<group>.tsv` (the reference set's `records/` by default), one line
per leaf.
"""
function write_records(group::AbstractString, entries; dir::AbstractString = RECORDS_DIR)
    mkpath(dir)
    open(joinpath(dir, group * ".tsv"), "w") do io
        println(io, "# golden bit records, group ", group, ": id\tpath\ttype\tvalue")
        for (id, rec) in entries, (p, t, v) in rec
            println(io, _tsv_field(id), '\t', _tsv_field(p), '\t', _tsv_field(t), '\t', _tsv_field(v))
        end
    end
    return joinpath(dir, group * ".tsv")
end

"""
    read_records(group; dir = RECORDS_DIR) -> Dict{String, Vector{Tuple{String, String, String}}}

The records of `group` in the set `dir`, by id, each in its recorded order.
"""
function read_records(group::AbstractString; dir::AbstractString = RECORDS_DIR)
    d = Dict{String, Vector{Tuple{String, String, String}}}()
    for line in eachline(joinpath(dir, group * ".tsv"))
        startswith(line, "#") && continue
        id, p, t, v = split(line, '\t'; limit = 4)
        push!(get!(d, String(id), Tuple{String, String, String}[]), (String(p), String(t), String(v)))
    end
    return d
end

# ---------------------------------------------------------------------------------------------------------------
# Comparison under an explicit field mapping
# ---------------------------------------------------------------------------------------------------------------

"""
    FieldMap(renames, new_only, retyped, ignored)

How a replacement's record maps onto the recorded one. `renames` is a vector of `new_prefix => old_prefix`
pairs, applied to each NEW path, the longest matching prefix first (a prefix matches a whole path segment).
`new_only` lists the new paths (or prefixes) that have no recorded counterpart (`prob`, `alg`, `original`, a
counter the old result did not keep): they must be listed, never silently dropped. A rename takes precedence over a
`new_only` prefix (`stats` new, its `stats.nsteps` renamed onto `iterations`). `retyped` lists the (old)
paths whose TYPE the migration changes (a result's own type, a renamed metadata type, an array of one): a
struct's fields are still compared one by one, an array's leaf bits as a whole. Every recorded path must be matched by exactly one new path, with the
same leaf type and the same bits. `ignored` lists recorded paths that are not compared at all — only an
exception's message (`exception.msg`), whose wording names the old keywords; its type is always compared.
`retagged` lists recorded paths (`path => suffix`) whose `Symbol` the migration replaced by a singleton of the same
tag (a choice by type, not by Symbol): the recorded Symbol must equal the new singleton's tag — the stack's tag rule,
`snake_case` of its type name with `suffix` stripped (VisualGeometryToolkitCore's), exactly; anything else differs.
`intended` holds a case's deliberate behaviour changes (`intended_changes.toml`, by recorded path): such a
leaf must equal the listed old bits in the record AND the listed new bits in the replacement, exactly; each one
matched is pushed to `used`, so the replay can refuse an entry that matched nothing.
"""
struct FieldMap
    renames::Vector{Pair{String, String}}
    new_only::Vector{String}
    retyped::Vector{String}
    ignored::Vector{String}
    aliases::Vector{Pair{String, String}}
    retagged::Vector{Pair{String, String}}
end
FieldMap(renames, new_only, retyped, ignored) = FieldMap(renames, new_only, retyped, ignored, RETIRED_ALIAS_PRINTS)
FieldMap(renames, new_only, retyped, ignored, aliases) = FieldMap(renames, new_only, retyped, ignored, aliases, Pair{String, String}[])
FieldMap(; renames = Pair{String, String}[], new_only = String[], retyped = String[], ignored = String[],
         aliases = RETIRED_ALIAS_PRINTS, retagged = Pair{String, String}[]) =
    FieldMap(collect(renames), collect(new_only), collect(retyped), collect(ignored), collect(aliases), collect(retagged))

# The tag of a recorded singleton (its type's print), by the stack's tag rule: its type name, `suffix` stripped from
# the end when present, in VisualGeometryToolkitCore's `snake_case`.
function _singleton_tag(typeprint::AbstractString, suffix::AbstractString)
    name = String(last(split(typeprint, '.')))
    !isempty(suffix) && endswith(name, suffix) && length(name) > length(suffix) && (name = name[1:(end - length(suffix))])
    return Main.VisualGeometryToolkitCore.snake_case(name)
end

# The type aliases the Core 0.14 migration retired (check_naming R20, owner 2026-11-24): a `const` that named one concrete
# type. A recorded type printed through one names the IDENTICAL type that now prints without it, so a FieldMap's
# `aliases` (this table by default) rewrite each recorded print `old => new`, exactly, in a leaf's TYPE text (a
# struct's, a singleton's, a type value's, an array's element type) before it is compared; values (bits, digests,
# strings) are never rewritten. Each entry is the alias's exact recorded print and the exact print of its type now.
const RETIRED_ALIAS_PRINTS = Pair{String, String}[
    "VisualGeometryToolkitCore.Cameras.Pinhole" =>
        "VisualGeometryToolkitCore.Cameras.Lens{VisualGeometryToolkitCore.Cameras.Perspective, Nothing}",
    # `UncertainPixel`/`UncertainPoint3` retired: Julia printed their `Attributed{…}` type through no alias while two applied,
    # and prints it through `Uncertain` now that one does (`Uncertain{V, M} = Attributed{V, M}`, the same type)
    "VisualGeometryToolkitCore.Attributed{StaticArraysCore.SVector{2, Float64}, VisualGeometryToolkitCore.FullCovMat{2, Float64, VisualGeometryToolkitCore.UnlabeledFrame{2}, StaticArraysCore.SMatrix{2, 2, Float64, 4}}}" =>
        "VisualGeometryToolkitCore.Uncertain{StaticArraysCore.SVector{2, Float64}, VisualGeometryToolkitCore.FullCovMat{2, Float64, VisualGeometryToolkitCore.UnlabeledFrame{2}, StaticArraysCore.SMatrix{2, 2, Float64, 4}}}",
    "VisualGeometryToolkitCore.Attributed{StaticArraysCore.SVector{3, Float64}, VisualGeometryToolkitCore.FullCovMat{3, Float64, VisualGeometryToolkitCore.UnlabeledFrame{3}, StaticArraysCore.SMatrix{3, 3, Float64, 9}}}" =>
        "VisualGeometryToolkitCore.Uncertain{StaticArraysCore.SVector{3, Float64}, VisualGeometryToolkitCore.FullCovMat{3, Float64, VisualGeometryToolkitCore.UnlabeledFrame{3}, StaticArraysCore.SMatrix{3, 3, Float64, 9}}}",
]
_unalias(m::FieldMap, s::AbstractString) = foldl((x, (o, n)) -> replace(x, o => n), m.aliases; init = String(s))
function _unalias(m::FieldMap, t::AbstractString, v::AbstractString)
    isempty(m.aliases) && return (t, v)
    typed = t in ("struct", "singleton", "cycle", "type")
    return (_unalias(m, t), typed ? _unalias(m, v) : String(v))
end
const IDENTITY_MAP = FieldMap()

_has_prefix(path, pre) = path == pre || startswith(path, pre * ".") || startswith(path, pre * "[")

function _map_path(m::FieldMap, path)
    best = nothing
    for (new, old) in m.renames
        _has_prefix(path, new) || continue
        (best === nothing || length(new) > length(first(best))) && (best = new => old)
    end
    best === nothing && return path
    new, old = best
    rest = path[(lastindex(new) + 1):end]
    return isempty(old) ? lstrip(rest, '.') : string(old, rest)
end

_is_new_only(m::FieldMap, path) = any(pre -> _has_prefix(path, pre), m.new_only)

"""
    compare_record(old, new_record; map = IDENTITY_MAP) -> Vector{String}

The differences between the recorded leaves `old` and the replacement's `new_record` (a `bit_record`) under
`map`: every recorded path missing from the new result, every new path neither mapped onto a recorded one
nor declared `new_only`, and every leaf whose type or bits differ. Empty means bit-identical.
"""
function compare_record(old, new_record; map::FieldMap = IDENTITY_MAP, intended = Dict{String, Any}(), used = Set{String}())
    diffs = String[]
    want = Dict(p => _unalias(map, t, v) for (p, t, v) in old)
    got = Dict{String, Tuple{String, String}}()
    for (p, t, v) in new_record
        q = _map_path(map, p)
        q == p && _is_new_only(map, p) && continue   # a rename takes precedence: `stats` new, `stats.nsteps` renamed
        haskey(got, q) && push!(diffs, "two new paths map onto `$q`")
        got[q] = (t, v)
    end
    for p in map.ignored
        p == "exception.msg" || error("FieldMap: only `exception.msg` may be ignored, got `$p`")
        delete!(want, p); delete!(got, p)
    end
    retagged = Dict(map.retagged)
    for (p, (t, v)) in want
        if haskey(retagged, p) && haskey(got, p)
            # a declared Symbol → singleton change: the recorded Symbol is the singleton's tag, exactly
            (t == "Symbol" && got[p][1] == "singleton" && _singleton_tag(got[p][2], retagged[p]) == v) ||
                push!(diffs, "`$p`: retagged — recorded $t $v, new $(got[p][1]) $(got[p][2]) (its tag is not the recorded Symbol)")
        elseif haskey(intended, p) && haskey(got, p)
            c = intended[p]   # a deliberate behaviour change (intended_changes.toml): exact old and new bits, or a failure
            if (t, v) == (c["old"]["type"], c["old"]["value"]) && got[p] == (c["new"]["type"], c["new"]["value"])
                push!(used, p)
            else
                push!(diffs, "`$p`: intended change does not match — recorded $t $v, new $(got[p][1]) $(got[p][2]); listed old $(c["old"]["type"]) $(c["old"]["value"]), new $(c["new"]["type"]) $(c["new"]["value"])")
            end
        elseif !haskey(got, p)
            push!(diffs, "recorded `$p` ($t) has no counterpart")
        elseif p in map.retyped && (t == "struct" ? got[p][1] == "struct" :
                                    (got[p][1] != "struct" && startswith(got[p][1], "array") == startswith(t, "array") && v == got[p][2]))
            continue   # a declared type change: a struct's fields compared one by one, an array's leaf bits as a whole
        elseif got[p] != (t, v)
            push!(diffs, "`$p`: recorded $t $v, new $(got[p][1]) $(got[p][2])")
        end
    end
    for p in keys(got)
        haskey(want, p) || push!(diffs, "new `$p` maps onto no recorded path and is not declared new_only")
    end
    return sort!(diffs)
end
