# A golden case: an id, the fixture it solves and the solve. Shared by record.jl (the old estimator) and
# replay.jl (its replacement), which agree on ids and fixtures.

"""
    Case(id, fixture, run)

`run(fixture)` is the solve whose outcome is recorded (or replayed). `fixture` is everything the solve reads
that is DATA (correspondences, a guess, a camera); run settings (seeds, strategies, keywords) live in `run`.
The id names the family, the fixture, the setting and the seed, and never an estimator's function name (the
old and the new side share it).
"""
struct Case
    id::String
    fixture::Any
    run::Any
end

"""
    case!(cases, id, fixture, run)

Add a case; a repeated id is an error.
"""
function case!(cases, id::AbstractString, fixture, run)
    any(c -> c.id == id, cases) && error("golden case id `$id` is defined twice")
    push!(cases, Case(String(id), fixture, run))
    return cases
end

"""
    outcome_record(f) -> record

The bit record of `f()`'s result, or — when it throws — of the exception: its type and message under the
path `exception`, so a replacement must throw the same type (its message is compared too, unless the replay
maps it).
"""
function outcome_record(f)
    return try
        bit_record(f())
    catch err
        err isa InterruptException && rethrow()
        exception_record(err)
    end
end

"""
    exception_record(err) -> record

A thrown exception's record: its type and its portable message (the first line of its `showerror`, paths blanked), in
the latest world like [`bit_record`](@ref): the exception type's own `showerror`, whenever its package was loaded.
"""
exception_record(err) = Base.invokelatest(_exception_record, err)
_exception_record(err) = [("exception", "type", _tstr(typeof(err))), ("exception.msg", "String", escape_string(_portable_message(err)))]
function _portable_message(err)
    line = first(split(sprint(showerror, err; context = :module => _GoldenNoImports), '\n'))   # types fully qualified, whatever the process has loaded
    return replace(line, r"(@ \S+ )?(?<![\w.])/(?:[^\s/:]+/)+[^\s/:]+(:\d+)?" => "<path>")
end

const SEEDS = (1, 2, 3)

"""
    ReplayCase(id, fixture, run, map, fixture_map, fixture_view)

The replacement's side of a recorded case: `run(fixture)` calls the NEW entry, and `map` (a `FieldMap`) states
how its result's fields map onto the recorded ones. `fixture_map` does the same for the fixture, which differs
from the recorded one only where a fixture holds an upstream result (a find's result seeding a refine).
`fixture_view` is what the fixture is COMPARED as (`run` still gets the fixture itself): `identity`, or — for a
fixture holding an ARRAY of upstream results, which a record stores as one digest of its leaves in the old field
order, so no field mapping can reach it — a function that rebuilds the OLD leaf sequence from the new values (each
result as a tuple of its old fields, in their old order), so the array's digest is compared bit for bit. A view
never drops or loosens a leaf: every old leaf must be rebuilt, from the value that replaces it.
"""
struct ReplayCase
    id::String
    fixture::Any
    run::Any
    map::FieldMap
    fixture_map::FieldMap
    fixture_view::Any
end

"""
    replay!(cases, id, fixture, run; map = IDENTITY_MAP, fixture_map = IDENTITY_MAP, fixture_view = identity)

Add the replacement of the recorded case `id`; a repeated id is an error (`fixture_view`: [`ReplayCase`](@ref)).
"""
function replay!(cases, id::AbstractString, fixture, run; map::FieldMap = IDENTITY_MAP, fixture_map::FieldMap = IDENTITY_MAP,
                 fixture_view = identity)
    any(c -> c.id == id, cases) && error("replay case id `$id` is defined twice")
    push!(cases, ReplayCase(String(id), fixture, run, map, fixture_map, fixture_view))
    return cases
end

"""
    golden_module(g) -> Module

A fresh module for the group `g`, into which record.jl and replay.jl include its fixture file and its record or
replay file: the group sees the framework names imported here and its own bindings, never another group's, whatever
groups the process ran before it (record.jl states the defect this prevents).
"""
function golden_module(g)
    mod = Module(Symbol("golden_", g))
    Core.eval(mod, :(include(path) = Base.include($mod, path)))   # a bare Module has no `include` of its own
    Core.eval(mod, :(using Main: case!, replay!, SEEDS, FieldMap, IDENTITY_MAP, bit_record, Case, ReplayCase))
    return mod
end

# The SHA-256 of a whole record (`path\ttype\tvalue` lines in walk order): a whole-case intended change's value
# (replay.jl `whole_case_change`, digest.jl).
_record_digest(rec) = bytes2hex(SHA.sha256(join(("$p\t$t\t$v" for (p, t, v) in rec), "\n")))

"""
    replay_cases(g) -> Vector{ReplayCase}

The replay cases of the group `g`: its fixture file and its replay file, included into the group's own module
([`golden_module`](@ref)), and its `replay_<g>` run. What replay.jl compares, digest.jl hashes and record_platform.jl
records.
"""
function replay_cases(g::AbstractString)
    cases = ReplayCase[]
    mod = golden_module(g)
    Base.include(mod, joinpath(@__DIR__, "fixtures", g * ".jl"))
    Base.include(mod, joinpath(@__DIR__, "replay", g * ".jl"))
    Base.invokelatest(Base.invokelatest(getglobal, mod, Symbol("replay_", g)), cases)
    return cases
end

"""
    case_entries(cases) -> Vector{Pair{String, record}}

The record entries of one group's cases: per case its fixture (`<id>#fixture`, the fixture itself) and its outcome, in
the case order — what record.jl writes for the reference set and record_platform.jl for a replayed set, and what a
replay on a replayed set compares (`compare_replayed`), through the one serialisation (`bit_record`, `outcome_record`).
"""
function case_entries(cases)
    entries = Pair{String, Vector{Tuple{String, String, String}}}[]
    for c in cases
        push!(entries, c.id * "#fixture" => bit_record(c.fixture))
        push!(entries, c.id => outcome_record(() -> Base.invokelatest(c.run, c.fixture)))
    end
    return entries
end

"""
    compare_replayed(recorded, c) -> Vector{String}

A case against a REPLAYED record set (the outputs of the same replay at a confirmed commit, on this CPU): its fixture and
its outcome, leaf for leaf, `===` under no mapping — the field mappings and the intended changes of the reference set
(`intended_changes.toml`) were already applied when the set was recorded, so none applies here. Empty when it agrees.
"""
function compare_replayed(recorded, c::ReplayCase)
    fixture, outcome = last.(case_entries((c,)))   # the entries the set was written from, made the same way
    d = String["FIXTURE: " * x for x in compare_record(recorded[c.id * "#fixture"], fixture)]
    isempty(d) || return d
    return compare_record(recorded[c.id], outcome)
end
