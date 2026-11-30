# Record a REPLAYED golden record set for this CPU: the outputs of replay.jl's cases at a commit whose replay on the
# reference CPU (the desktop, `records/`) was `===`, on one node of this CPU model. Then replay.jl on that model
# compares `===` against this set (bits.jl `golden_platform`). Never from a commit the reference replay has not
# confirmed, and never on the reference CPU:
#
#   JULIA_LOAD_PATH="@:$PWD:@stdlib" julia -t 1 --startup-file=no --project=VisualGeometryToolkitEstimation/test \
#       ci/golden/record_platform.jl <confirmed commit>
#
# The checkout must be that commit, unmodified (its tracked files). The set goes to `platforms/<cpu slug>/`: one
# `<group>.tsv` per group of the reference set and a `PLATFORM.toml` stating the CPU, the commit, the node and the
# Julia version. A CPU that already has a set is refused: a new set replaces the old one, from a newly confirmed
# commit, after the old one is removed. ci/slurm/submit_golden.sh --record runs it pinned to one node.

using LinearAlgebra
LinearAlgebra.BLAS.set_num_threads(1)
Threads.nthreads() == 1 || error("record_platform.jl runs with one thread: julia -t 1")

include(joinpath(@__DIR__, "bits.jl"))
include(joinpath(@__DIR__, "cases.jl"))
using Dates: Dates
using SHA: SHA
# Main as replay.jl has it (its comment says why)
using VisualGeometryToolkitCore: VisualGeometryToolkitCore
using VisualGeometryToolkitCore

length(ARGS) == 1 || error("usage: record_platform.jl <confirmed commit> (the commit whose reference replay was `===`)")
const CONFIRMED = ARGS[1]
const HEAD = readchomp(`git -C $GOLDEN_DIR rev-parse HEAD`)
(length(CONFIRMED) >= 7 && startswith(HEAD, CONFIRMED)) ||
    error("the checkout is $HEAD, not the confirmed commit $CONFIRMED: record a set only from the commit the reference replay confirmed")
isempty(readchomp(`git -C $GOLDEN_DIR status --porcelain --untracked-files=no`)) ||
    error("the checkout has modified tracked files: a set records the confirmed commit as it is")
const CPU = golden_cpu()
const SETS = record_sets()
any(s -> s.cpu == CPU, SETS) && error("the CPU \"$CPU\" has a record set already ($(relpath(only(filter(s -> s.cpu == CPU, SETS)).dir, GOLDEN_DIR))): " *
    "remove it to record a new one from a newly confirmed commit")
const SLUG = strip(lowercase(replace(CPU, r"[^A-Za-z0-9]+" => "-")), '-')
const DIR = joinpath(PLATFORMS_DIR, SLUG)
const NODE = get(ENV, "SLURMD_NODENAME", gethostname())
const REFERENCE_DIR = only(filter(s -> s.kind === :reference, SETS)).dir
const GROUPS = sort!([splitext(f)[1] for f in readdir(REFERENCE_DIR) if endswith(f, ".tsv")])

mkpath(DIR)
n_cases = 0
for g in GROUPS
    global n_cases
    t = time()
    entries = replayed_entries(replay_cases(g))
    path = write_records(g, entries; dir = DIR)
    n_cases += length(entries) ÷ 2
    println(rpad(g, 28), lpad(length(entries) ÷ 2, 6), " cases  ", round(time() - t; digits = 1), " s  → ", path)
end
open(joinpath(DIR, PLATFORM_FILE), "w") do io
    println(io, "# A replayed golden record set (ci/golden/README.md): replay.jl's outputs at `commit`, whose replay on the")
    println(io, "# reference CPU was `===`, on `node`. Compared `===` by replay.jl on this CPU model only.")
    println(io, "kind = \"replayed\"")
    println(io, "cpu = ", repr(CPU))
    println(io, "commit = ", repr(HEAD))
    println(io, "node = ", repr(NODE))
    println(io, "julia = ", repr(string(VERSION)))
    println(io, "recorded = ", repr(string(Dates.now(Dates.UTC))), "   # UTC")
    println(io, "cases = ", n_cases)
end
println("replayed record set ", relpath(DIR, GOLDEN_DIR), ": ", n_cases, " cases, CPU ", CPU, ", commit ", HEAD, ", node ", NODE)
