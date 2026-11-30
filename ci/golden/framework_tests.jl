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
    recorded = Dict(replayed_entries(cases))
    @test isempty(compare_replayed(recorded, only(cases)))
    # one bit of the outcome, or of the fixture, is a difference
    moved = ReplayCase("toy/seed1", [1.0, 2.0], x -> (; s = nextfloat(sum(x)), n = length(x)), IDENTITY_MAP, IDENTITY_MAP, identity)
    @test !isempty(compare_replayed(recorded, moved))
    fx = ReplayCase("toy/seed1", [1.0, prevfloat(2.0)], x -> (; s = 3.0, n = 2), IDENTITY_MAP, IDENTITY_MAP, identity)
    @test any(d -> startswith(d, "FIXTURE"), compare_replayed(recorded, fx))
end
