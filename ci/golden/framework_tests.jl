# The golden framework's own tests (bits.jl's comparison under a FieldMap): run from the worktree root with
#   JULIA_LOAD_PATH="@:$PWD:@stdlib" julia --project=VisualGeometryToolkitEstimation/test ci/golden/framework_tests.jl
using Test
using SHA: SHA
using VisualGeometryToolkitCore
include(joinpath(@__DIR__, "bits.jl"))
include(joinpath(@__DIR__, "cases.jl"))

module RetagFixture
struct ImageMeasure end
struct SolidAngleMeasure end
end

@testset "FieldMap retagged: a recorded Symbol against the new singleton's tag" begin
    old = bit_record((; weight = :image))
    new = bit_record((; weight = RetagFixture.ImageMeasure()))
    @test only(t for (p, t, _) in old if p == "weight") == "Symbol"
    @test only(t for (p, t, _) in new if p == "weight") == "singleton"
    m = FieldMap(; retyped = [""], retagged = ["weight" => "Measure"])
    @test isempty(compare_record(old, new; map = m))                                   # the tag rule: ImageMeasure → "image"
    # a singleton of another tag is a difference, never matched
    other = bit_record((; weight = RetagFixture.SolidAngleMeasure()))
    @test !isempty(compare_record(old, other; map = m))
    @test any(d -> occursin("retagged", d), compare_record(old, other; map = m))
    # the suffix is the declared one: without it the tag is "image_measure", which is not the recorded Symbol
    @test !isempty(compare_record(old, new; map = FieldMap(; retyped = [""], retagged = ["weight" => ""])))
    # an undeclared Symbol → singleton change is a difference
    @test !isempty(compare_record(old, new; map = FieldMap(; retyped = [""])))
    # a retagged path still requires a Symbol on the recorded side
    @test !isempty(compare_record(bit_record((; weight = "image")), new; map = m))
end

@testset "record sets: the running CPU's set, an unknown CPU refused" begin
    golden = mktempdir()
    set!(dir, toml) = (mkpath(dir); write(joinpath(dir, PLATFORM_FILE), toml))
    set!(joinpath(golden, "records"), "kind = \"reference\"\ncpu = \"Desk CPU\"\n")
    set!(joinpath(golden, "platforms", "node-cpu"), "kind = \"replayed\"\ncpu = \"Node CPU\"\ncommit = \"abc1234\"\nnode = \"thetis\"\n")
    ref = golden_platform("Desk CPU"; golden)
    @test ref.kind === :reference && ref.dir == joinpath(golden, "records") && ref.commit === nothing
    rep = golden_platform("Node CPU"; golden)
    @test rep.kind === :replayed && rep.commit == "abc1234" && rep.node == "thetis" && rep.dir == joinpath(golden, "platforms", "node-cpu")
    # an unknown CPU is refused, the message naming the CPU and every set
    err = try golden_platform("Other CPU"; golden); "" catch e; sprint(showerror, e) end
    @test occursin("no golden record set for this CPU, \"Other CPU\"", err) && occursin("Desk CPU", err) && occursin("Node CPU", err)
    # two sets of one CPU are refused
    set!(joinpath(golden, "platforms", "again"), "kind = \"replayed\"\ncpu = \"Node CPU\"\ncommit = \"def5678\"\nnode = \"thetis\"\n")
    @test_throws ErrorException golden_platform("Node CPU"; golden)
    rm(joinpath(golden, "platforms", "again"); recursive = true)
    # a replayed set states its commit and node; a set states its kind and CPU; one reference set
    set!(joinpath(golden, "platforms", "bad"), "kind = \"replayed\"\ncpu = \"Bad CPU\"\n")
    @test_throws ErrorException record_sets(golden)
    set!(joinpath(golden, "platforms", "bad"), "kind = \"tolerant\"\ncpu = \"Bad CPU\"\n")
    @test_throws ErrorException record_sets(golden)
    set!(joinpath(golden, "platforms", "bad"), "kind = \"reference\"\ncpu = \"Bad CPU\"\n")
    @test_throws ErrorException record_sets(golden)
    rm(joinpath(golden, "platforms", "bad"); recursive = true)
    mkpath(joinpath(golden, "platforms", "empty"))
    @test_throws ErrorException record_sets(golden)
    # the repository's own reference set: the desktop's
    @test only(filter(s -> s.kind === :reference, record_sets())).dir == RECORDS_DIR
end

@testset "a replayed set: the replay's own outputs, `===` under no mapping" begin
    cases = ReplayCase[]
    replay!(cases, "toy/seed1", [1.0, 2.0], x -> (; s = sum(x), n = length(x)))
    recorded = Dict(case_entries(cases))
    @test isempty(compare_replayed(recorded, only(cases)))
    # one bit of the outcome, or of the fixture, is a difference
    moved = ReplayCase("toy/seed1", [1.0, 2.0], x -> (; s = nextfloat(sum(x)), n = length(x)), IDENTITY_MAP, IDENTITY_MAP, identity)
    @test !isempty(compare_replayed(recorded, moved))
    fx = ReplayCase("toy/seed1", [1.0, prevfloat(2.0)], x -> (; s = 3.0, n = 2), IDENTITY_MAP, IDENTITY_MAP, identity)
    @test any(d -> startswith(d, "FIXTURE"), compare_replayed(recorded, fx))
end

# One serialisation (bit_record, outcome_record, case_entries): a replayed set written and read back compares `===` to
# itself. The cases a cluster recording showed apart (job 13885): a lock in a result (its words are a mutex's state), an
# exception whose `showerror` method was defined after the caller started, and a function defined then (its type's name).
# The whole round trip in ONE world, as a recording runs: the group's types and methods are defined while it runs, after
# the caller's world began (a function's body keeps its caller's world; only `invokelatest` sees the new methods).
function _roundtrip_records(dir)
    mod = Module(:golden_roundtrip)
    Core.eval(mod, quote
        struct RoundTripError <: Exception end
        Base.showerror(io::IO, ::RoundTripError) = print(io, "RoundTripError: the custom message")
        fisheye_ray(x) = 2x
    end)
    err_type = getglobal(mod, :RoundTripError)
    ray = getglobal(mod, :fisheye_ray)
    cases = ReplayCase[]
    replay!(cases, "rt/lock", [1.0], x -> (lk = ReentrantLock(); lock(lk); unlock(lk); (; v = x[1], lk)))
    replay!(cases, "rt/exception", [2.0], x -> throw(Base.invokelatest(err_type)))
    replay!(cases, "rt/closure", (ray, [3.0]), fx -> Base.invokelatest(fx[1], fx[2][1]))
    write_records("rt", case_entries(cases); dir)
    recorded = read_records("rt"; dir)
    return cases, recorded, [compare_replayed(recorded, c) for c in cases]
end

@testset "a replayed set read back compares `===` to itself: a lock, an exception, a closure" begin
    cases, recorded, diffs = _roundtrip_records(mktempdir())
    @test all(isempty, diffs)
    # the exception type's own showerror and the function's name, never an older world's fallbacks; a lock is opaque
    @test ("exception.msg", "String", "RoundTripError: the custom message") in recorded["rt/exception"]
    @test occursin("typeof(fisheye_ray)", recorded["rt/closure#fixture"][1][3])
    @test any(((p, t, v),) -> p == "lk" && t == "lock", recorded["rt/lock"])
end
