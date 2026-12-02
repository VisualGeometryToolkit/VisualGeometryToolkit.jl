@testitem "Record, snap_integer, MATRIX_LAYOUT: the record helpers other packages' lifts and writers use" begin
    # BlobBoards' lifts restated `Record` and `snap_integer` (its Integer and
    # Rational methods beside the float one), CaliBlobs' session record the matrix
    # layout: one public copy each, here.
    using Test
    import JSON
    using VisualGeometryToolkitIO: VisualGeometryToolkitIO, Record, snap_integer, MATRIX_LAYOUT
    @test Base.ispublic(VisualGeometryToolkitIO, :Record) && Base.ispublic(VisualGeometryToolkitIO, :snap_integer)
    @test JSON.parse("{\"a\": 1}") isa Record
    @test (; a = 1) isa Record
    @test !(Dict("a" => 1) isa Record)                    # no property access
    @test snap_integer(640.0) === 640 && snap_integer(0.5) === 0.5
    @test snap_integer(2.0^60) === 2.0^60                 # past the exact integers of a Float64: kept
    @test snap_integer(Int32(3)) === 3 && snap_integer(UInt8(7)) === 7 && snap_integer(big(5)) === 5
    @test snap_integer(true) === true && snap_integer(false) === false   # a flag is not a number: as it is
    @test snap_integer(typemax(UInt64)) === typemax(UInt64)              # past Int: kept, written exactly
    @test snap_integer(big(2)^70) == big(2)^70
    @test snap_integer(6 // 2) === 3 && snap_integer(1 // 2) === 0.5
    @test snap_integer("rows") == "rows"                  # anything else as it is
    @test MATRIX_LAYOUT == "rows" && Base.ispublic(VisualGeometryToolkitIO, :MATRIX_LAYOUT)
end

@testitem "load and save are contract generics: another package's kinds extend the two verbs" begin
    # BlobBoards' boards and patterns are read and written through IO's two verbs
    # (`load(::Type{T}, path)`, `save(path, x)`): IO declares them extension points.
    using Test
    import VisualGeometryToolkitIO as VgtkIO
    @test VgtkIO.load in VgtkIO.CONTRACT_GENERICS
    @test VgtkIO.save in VgtkIO.CONTRACT_GENERICS
    @test VgtkIO.migrate_schema in VgtkIO.CONTRACT_GENERICS
end

@testitem "with_provenance and metres: a writer's provenance and a file length as plain metres, for another package's kind" begin
    # RadiometricCamera's session records called both by their former private names.
    using Test
    import VisualGeometryToolkitIO as VgtkIO
    using VisualGeometryToolkitCore: mm, m, μm, inch, ustrip
    @test Base.ispublic(VgtkIO, :with_provenance) && Base.ispublic(VgtkIO, :meters)

    body = (schema = "vgio/x/v1", length_unit = "mm", value = 1)
    @test VgtkIO.with_provenance(body, (;)) === body                    # empty: the body as it is
    p = (tool = "rc", commit = "abc")
    b = VgtkIO.with_provenance(body, p)
    @test b == merge(body, (provenance = p,)) && last(keys(b)) === :provenance

    # read_length stripped: decimal-exact for a power-of-ten unit, a Float64
    @test VgtkIO.meters(13.9, mm) === 0.0139 && VgtkIO.meters(62.8, mm) === 0.0628
    @test VgtkIO.meters(5, μm) === 5.0e-6 && VgtkIO.meters(2, m) === 2.0
    for (x, u) in ((13.9, mm), (1.3, mm), (0.25, inch), (7, m))
        @test VgtkIO.meters(x, u) === Float64(ustrip(m, VgtkIO.read_length(x, u)))
    end
end

@testitem "same_record and edited_copy: two parsed records the same, the envelope aside; a parsed record edited and written" begin
    # BlobBoards' identity pins and PanoramaStitching's refusal tests restated them; IO's own migration checks are
    # same_record(…; envelope = true, exact = true): one recursion, here.
    using Test
    import JSON, TOML
    using VisualGeometryToolkitIO: VisualGeometryToolkitIO, same_record, edited_copy
    @test Base.ispublic(VisualGeometryToolkitIO, :same_record) && Base.ispublic(VisualGeometryToolkitIO, :edited_copy)
    a = JSON.parse("""{"schema": "x/k/v2.0", "generator": {"version": "1"}, "n": 3, "flag": true, "xs": [1, 2.5, "s"], "o": {"units": 1}}""")
    b = JSON.parse("""{"schema": "x/k/v1", "n": 3.0, "flag": true, "xs": [1.0, 2.5, "s"], "o": {"units": 1.0}}""")
    @test same_record(a, b)                                   # the envelope aside, a number by value
    @test !same_record(a, b; envelope = true)                 # ... unless the envelope is asked for
    @test !same_record(a, b; exact = true)                    # ... or the leaves' types (3 is not 3.0)
    @test same_record(a, JSON.parse(JSON.json(a)); envelope = true, exact = true)
    @test !same_record(JSON.parse("""{"a": true}"""), JSON.parse("""{"a": 1}"""))     # a Bool is a Bool
    @test !same_record(JSON.parse("""{"a": 1}"""), JSON.parse("""{"a": 1, "b": 2}"""))
    @test !same_record(JSON.parse("""{"o": {"units": 1}}"""), JSON.parse("""{"o": {}}"""))   # the envelope is top-level only
    @test same_record(Dict(:n => 1), Dict("n" => 1.0)) && !same_record([1, 2], [1])
    @test same_record(TOML.parse("xs = [\"a\"]"), Dict("xs" => Any["a"]); exact = true)   # an array's own type is not compared
    mktempdir() do dir
        # a parsed record, edited into a malformed one (the envelope too) and written; the record itself untouched
        p = edited_copy(t -> (delete!(t, "generator"); t["o"]["units"] = "bad"), a, joinpath(dir, "bad.json"))
        @test p == joinpath(dir, "bad.json") && haskey(a, "generator") && a["o"]["units"] == 1
        back = JSON.parse(read(p, String))
        @test !haskey(back, "generator") && back["o"]["units"] == "bad" && !same_record(back, a)
        # the file method is the parsed one on the file's record
        q = edited_copy(t -> (t["n"] = 4), p)
        @test q == joinpath(dir, "edited.json") && JSON.parse(read(q, String))["n"] == 4
    end
end
