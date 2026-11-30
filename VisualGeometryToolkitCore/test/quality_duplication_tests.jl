# quality_duplication_tests.jl — VisualGeometryToolkitCore's `check_duplication`:
# each of its checks finds a planted duplicate, and leaves a tree without one
# alone. (Every package's own tree is checked in its quality item.)
#
# The retired patterns the scan must find are assembled from fragments, so this
# file spells none of them.

@testitem "quality: check_duplication finds planted duplicates" begin
    using Test
    using VisualGeometryToolkitCore
    using VisualGeometryToolkitCore: check_duplication, DuplicationViolation
    ext = Base.get_extension(VisualGeometryToolkitCore, :VisualGeometryToolkitCoreTestExt)

    # A throwaway repository: a `.git` marker at its root, a package in it.
    function repo(files::Pair...; name = "Consumer")
        dir = mktempdir()
        mkdir(joinpath(dir, ".git"))
        write(joinpath(dir, "Project.toml"), "name = \"$name\"\n")
        for (rel, src) in files
            mkpath(dirname(joinpath(dir, rel)))
            write(joinpath(dir, rel), src)
        end
        return dir
    end
    checks(found) = sort!(unique(getfield.(found, :check)))

    # one algorithm, two names: the same body under other identifiers
    body(f, a, b) = """
        function $f($a, $b; tol = 1.0e-9)
            acc = zero(eltype($a))
            for i in eachindex($a, $b)
                d = $a[i] - $b[i]
                abs(d) > tol || continue
                acc += d^2 / (1 + abs($b[i]))
            end
            return sqrt(acc / max(length($a), 1))
        end
        """
    other = """
        function spread(xs)
            m = sum(xs) / length(xs)
            return [x - m for x in xs if isfinite(x)], maximum(abs, xs; init = 0.0)
        end
        """
    copied = repo("src/a.jl" => body("misfit", "x", "y"), "src/b.jl" => "# a comment of its own\n" * body("residual_norm", "u", "v"))
    v = only(check_duplication(copied; stack = String[]))
    @test (v.check, v.file, v.line) == (:similar, "src/a.jl", 1)
    @test occursin("misfit", v.text) && occursin("src/b.jl:2 residual_norm", v.other)
    @test occursin("keep one", sprint(show, v))
    # distinct bodies, and one body defined once, are left alone
    @test isempty(check_duplication(repo("src/a.jl" => body("misfit", "x", "y"), "src/b.jl" => other); stack = String[]))
    # the thresholds are keywords: a lower floor of tokens or Jaccard finds more, a higher one less
    @test isempty(check_duplication(copied; stack = String[], similarity = ((0.6, 500),)))

    # a whole file copied (its comments differ): a file finding as well as the body's
    filecopy = repo("test/a.jl" => "# one\n" * body("misfit", "x", "y"), "test/b.jl" => "# two\n" * body("misfit", "x", "y"))
    @test checks(check_duplication(filecopy; stack = String[])) == [:file, :similar]

    # a SUBDIRECTORY of a repository (a paper project inside a package's repository) lies inside
    # the repository's own tree: each file is scanned once, by its real path, and never pairs
    # with itself (BB's bmvc2026 reported every file as `X ⇔ X`)
    nested = repo("src/p.jl" => other, "paper/Project.toml" => "name = \"Paper\"\n",
                  "paper/src/a.jl" => body("misfit", "x", "y"), "paper/scripts/b.jl" => "run_all(dir) = foreach(f -> include(joinpath(dir, f)), filter(endswith(\".jl\"), readdir(dir)))\nconst N_RUNS = 3\n")
    found = check_duplication(joinpath(nested, "paper"); stack = String[])
    @test !any(v -> v.file == first(split(v.other, ':')), found)
    @test isempty(found)
    # a real copy across the subdirectory and the rest of the repository is still found
    nested_copy = repo("src/p.jl" => "# here\n" * body("misfit", "x", "y"), "paper/Project.toml" => "name = \"Paper\"\n",
                       "paper/src/a.jl" => "# there\n" * body("misfit", "x", "y"))
    @test :similar in checks(check_duplication(joinpath(nested_copy, "paper"); stack = String[]))

    # against another stack repository: named by its project, absent ones skipped
    upstream = repo("src/m.jl" => body("misfit", "x", "y"); name = "Upstream")
    mine = repo("src/n.jl" => body("my_misfit", "p", "q"))
    v = only(check_duplication(mine; stack = [upstream]))
    @test v.check == :similar && startswith(v.other, "Upstream:src/m.jl:1")
    @test isempty(@test_logs (:info, r"absent") check_duplication(mine; stack = [joinpath(upstream, "gone")]))
    # an idiom of the stack is one across repositories: a body the upstream repeats past the cap does not pair a
    # downstream single use with it (the cap counted in ANY repository), while an own pair still reads the own count
    many = repo(("src/w$(k).jl" => body("misfit_$(k)", "x", "y") for k in 1:(ext._MAX_POSTINGS + 1))...; name = "Idiomatic")
    @test isempty(check_duplication(mine; stack = [many]))
    @test :similar in checks(check_duplication(repo("src/n.jl" => body("my_misfit", "p", "q"), "src/o.jl" => body("their_misfit", "r", "s")); stack = [many]))

    # THE INFORMATIVE-SHINGLE RULE (Core 0.14's audit): the similarity is over the shingles that are no idiom, the
    # intersection AND both totals. A copy wrapped in boilerplate the repository repeats past the cap is still a copy;
    # a definition made of that boilerplate alone is not; and growing the corpus with more of the boilerplate does
    # not lower a copy's score (counting idioms in the totals only made the gate blinder as the stack grew).
    boiler(k) = """
        rng = Random.Xoshiro(17)
        xs = [SVector(randn(rng), randn(rng)) for _ in 1:200]
        ys = [SVector(randn(rng), randn(rng)) for _ in 1:200]
        ws = fill(1.0, length(xs))
        """
    wrapped(f, a, b) = "function $f()\n" * boiler(0) * "    " * replace(body("inner", a, b), "\n" => "\n    ") * "    return inner(xs, ys)\nend\n"
    plain(k) = "function setup_$(k)()\n" * boiler(k) * "    return (xs, ys, ws)\nend\n"
    corpus(n) = ("test/s$(k).jl" => plain(k) for k in 1:n)
    score(found) = [parse(Float64, match(r"Jaccard ([0-9.]+)", v.text).captures[1]) for v in found if v.check == :similar]
    # A copy, boilerplate and all: below the cap every shingle is evidence, past it the boilerplate is no evidence
    # either way, so the copy scores 1.0 in both corpora. (Idioms counted in the totals only scored it about
    # core/(core + 2·boilerplate) once the boilerplate crossed the cap, under 0.6: not found.)
    small = repo("src/a.jl" => wrapped("scene_a", "x", "y"), "src/b.jl" => wrapped("scene_b", "x", "y"), corpus(3)...)
    large = repo("src/a.jl" => wrapped("scene_a", "x", "y"), "src/b.jl" => wrapped("scene_b", "x", "y"), corpus(4 * ext._MAX_POSTINGS)...)
    found_small = filter(v -> occursin("scene_", v.text), check_duplication(small; stack = String[]))
    found_large = filter(v -> occursin("scene_", v.text), check_duplication(large; stack = String[]))
    @test !isempty(found_small) && !isempty(found_large)          # the copy in heavy idiom context is found
    @test score(found_small) == score(found_large) == [1.0]       # and more boilerplate does not lower its score
    @test !any(v -> occursin("setup_", v.text), check_duplication(large; stack = String[]))   # pure boilerplate is no copy

    # the retired patterns, each outside its owner, and not in a comment or docstring
    nl = "NLLS" * "Options("; ac = "a" * "cos(clamp((tr("; sr = "0.00" * "31308"; nc = "\\\\" * "new" * "command"
    uses(src; name = "Consumer", file = "src/a.jl") =
        [v.text[2:(findfirst(']', v.text) - 1)] for v in check_duplication(repo(file => src; name); stack = String[])]
    @test uses("o = NLLSsolver.$(nl)maxiters = 3)\n") == ["lm_primitive"]
    # THE LM GATE: every LM primitive, anywhere in a package (src/, test/, benchmark/), outside the one adapter's home
    op = "NLLSsolver.optimize" * "!("; np = "NLLSsolver.NLLS" * "Problem("; oc = "NLLSsolver.Optimize" * "Cache("
    nt = "nlls_" * "termination("; sc = "nlls_" * "stop_code("; no = "nlls_" * "options("; si = "_static_lm_" * "increment("
    for call in ("r = $(op)p, o)\n", "p = $(np)T, R)\n", "c = $(oc)p)\n", "rec = VgtkCore.$(nt)r, true)\n", "k = $(sc)b)\n",
                 "o = $(no)max_iter = 3)\n", "o = VgtkCore._$(no)s)\n", "p, i = $(si)A, λ, D, g)\n")
        @test uses(call) == ["lm_primitive"]
        @test uses(call; file = "test/fit_tests.jl") == ["lm_primitive"]
        @test uses(call; file = "benchmark/bench.jl") == ["lm_primitive"]
        @test uses(call; name = "VisualGeometryToolkitCore", file = "src/robust/other.jl") == ["lm_primitive"]
        @test uses(call; name = "VisualGeometryToolkitEstimation", file = "test/lm_driver_tests.jl") == ["lm_primitive"]
        @test isempty(uses(call; name = "VisualGeometryToolkitCore", file = "src/robust/lm_core.jl"))   # the home
        @test isempty(uses(call; name = "VisualGeometryToolkitCore", file = "test/other_tests.jl"))     # Core's own tests
    end
    # NLLSsolver's API however the PACKAGE binds it (audit3 A1): an alias, or a bare imported name, bound in one file and
    # called in another, is caught as the literal module name is; NLLSsolver's residual protocol is not its solver API
    lm(files...) = [v.text[2:(findfirst(']', v.text) - 1)] for v in check_duplication(repo(files...); stack = String[])]
    nlm = "NLLS" * "solver"; opt = "optimize" * "!"
    @test lm("src/M.jl" => "import $nlm as NL\ninclude(\"a.jl\")\n", "src/a.jl" => "r = NL.$(opt)(p, o)\n") == ["lm_primitive"]
    @test lm("src/M.jl" => "const NL = $nlm\n", "test/a.jl" => "c = NL.Optimize" * "Cache(p)\n") == ["lm_primitive"]
    @test lm("src/M.jl" => "using $nlm: $opt, getvars\n", "src/a.jl" => "r = $(opt)(p, o)\n") == ["lm_primitive"]
    @test lm("src/M.jl" => "using $nlm: $opt as go\n", "src/a.jl" => "r = go(p, o)\n") == ["lm_primitive"]
    @test lm("src/M.jl" => "using $nlm\n", "src/a.jl" => "p = NLLS" * "Problem(T, R)\n") == ["lm_primitive"]
    @test isempty(lm("src/M.jl" => "import $nlm as NL\n", "test/a.jl" => "J = NL.computeresjac(s, r, v...)\nx = NL.getvars(r, v)\n"))
    @test isempty(lm("src/a.jl" => "r = $(opt)(p, o)\n"))     # a package's own optimize!, not NLLSsolver's
    # Core's internal kernels are primitives too (R22: the C1 allowance is gone), outside their home
    lk = "_lmsolve" * "_chart!("; lp = "_Lm" * "Problem("; cr = "_chart" * "_refit("; tr = "_triggs" * "_refit("
    for call in ("sol = VgtkCore.$(lk)p, LmStops())\n", "p = VgtkCore.$(lp)vars, blocks)\n", "r = $(cr)ws, f, ch, rows, w)\n",
                 "r = $(tr)ws, shape, f, m, loss)\n")
        @test uses(call) == ["lm_primitive"]
        @test uses(call; file = "experiments/run.jl") == ["lm_primitive"]
        @test isempty(uses(call; name = "VisualGeometryToolkitCore", file = "src/robust/refine.jl"))   # the home
    end
    # the front end is no primitive, nor is a name that ends in one
    for call in ("r = solve(RefineProblem(fj, x0; lb, ub), StaticLevenbergMarquardt(); stops = StaticLmStops(s; acceptance = 1.0))\n",
                 "r = solve(RefineProblem(f, u0), LevenbergMarquardt(); stops)\n", "r = locally_optimize!(L, lo, p, m)\n",
                 "k = my_nlls_termination(b)\n", "k = my_lmsolve_chart!(b)\n")
        @test isempty(uses(call))
    end
    @test uses("θ = $(ac)R) - 1) / 2, -1, 1))\n") == ["rotation_angle"]
    @test uses("srgb(x) = x <= $sr ? 12.92x : 1.055x^(1 / 2.4) - 0.055\n") == ["srgb_transfer"]
    @test uses("println(io, \"$nc{\\\\\", k, \"}{\", v, \"}\")\n") == ["tex_macro_writer"]
    @test uses("print(\"$nc{x}{1}\")\n"; file = "scripts/n.py") == ["tex_macro_writer"]
    @test isempty(uses("# $(nl)) was retired\n\"\"\"\n    f()\n\nNot $ac here.\n\"\"\"\nf() = 1\n"))
    @test isempty(uses("o = NLLSsolver.$(nl)maxiters = 3)\n"; name = "VisualGeometryToolkitCore", file = "src/robust/lm_core.jl"))

    # exceptions: an entry, with its reason, keeps a finding out; one that matches nothing is a finding
    toml(entries) = "DUPLICATION.toml" => entries
    sim = """
        [[similar]]
        functions = ["src/a.jl::misfit", "src/b.jl::residual_norm"]
        reason = "a planted pair"
        """
    pat = """
        [[pattern]]
        use = "rotation_angle"
        file = "src/c.jl"
        reason = "a planted pattern"
        """
    excused = repo("src/a.jl" => body("misfit", "x", "y"), "src/b.jl" => body("residual_norm", "u", "v"),
        "src/c.jl" => "θ = $(ac)R) - 1) / 2, -1, 1))\n", toml(sim * pat))
    @test isempty(check_duplication(excused; stack = String[]))
    stale = repo("src/a.jl" => body("misfit", "x", "y"), toml(sim))
    v = only(check_duplication(stale; stack = String[]))
    @test v.check == :stale_exception && v.file == "DUPLICATION.toml"
    # an entry naming another repository that was not compared is not stale (CI has no stack)
    elsewhere = replace(sim, "src/b.jl" => "Upstream:src/m.jl")
    @test isempty(check_duplication(repo("src/a.jl" => body("misfit", "x", "y"), toml(elsewhere)); stack = String[]))
    @test_throws ArgumentError check_duplication(repo(toml("[[similar]]\nfunctions = [\"src/a.jl::f\", \"src/b.jl::g\"]\n")); stack = String[])
    @test_throws ArgumentError check_duplication(repo(toml("[[copies]]\nreason = \"x\"\n")); stack = String[])

    # inside a monorepo: the package's own files are checked against its siblings', labelled from the root
    mono = repo("Project.toml" => "[workspace]\nprojects = [\"PkgA\", \"PkgB\"]\n",
        "PkgA/Project.toml" => "name = \"PkgA\"\n", "PkgA/src/a.jl" => body("misfit", "x", "y"),
        "PkgB/Project.toml" => "name = \"PkgB\"\n", "PkgB/test/b.jl" => body("residual_norm", "u", "v"))
    v = only(check_duplication(joinpath(mono, "PkgA"); stack = String[]))
    @test (v.file, startswith(v.other, "PkgB/test/b.jl:1")) == ("PkgA/src/a.jl", true)
    # a monorepo in the stack: each member labelled by its package name, wherever it is checked out
    found = check_duplication(repo("src/c.jl" => body("my_misfit", "p", "q")); stack = [mono])
    @test sort!([first(split(v.other, ':'; limit = 3), 2) for v in found]) == [["PkgA", "src/a.jl"], ["PkgB", "test/b.jl"]]

    # name ownership: a binding the module owns whose name an upstream package owns (private names too);
    # a method added to the upstream function, and an imported name, are not the module's
    planted = Module(:Planted)
    Core.eval(planted, quote
        _NAMING_RULE_TEXT = 1                                         # Core owns this private name
        using VisualGeometryToolkitCore: VisualGeometryToolkitCore, naming_scope
        VisualGeometryToolkitCore.check_naming(::Val{:planted}) = 1  # a method extension
        own_helper(x) = x
    end)
    found = ext._name_violations(planted, [VisualGeometryToolkitCore], "", Dict{String, Any}[])
    @test [v.text for v in found] == ["_NAMING_RULE_TEXT"]
    @test only(found).other == "owned by VisualGeometryToolkitCore"
    excuse = Dict{String, Any}("module" => "Planted", "name" => "_NAMING_RULE_TEXT", "reason" => "planted")
    @test isempty(ext._name_violations(planted, [VisualGeometryToolkitCore], "", [excuse]))
    stale_name = Dict{String, Any}("module" => "Planted", "name" => "own_helper2", "reason" => "planted")
    @test checks(ext._name_violations(planted, [VisualGeometryToolkitCore], "", [excuse, stale_name])) == [:stale_exception]
    # Core is the bottom of the stack: nothing is upstream of it
    @test isempty(ext._stack_upstream(VisualGeometryToolkitCore))

    # a second public spelling of a solver hook: a public function the hook forwards to with all its arguments, and
    # one that forwards to the hook; a hook calling a public helper with part of its arguments, a private one, and a
    # public function calling a hook with other arguments, are none
    src = """
    import VisualGeometryToolkitCore as VgtkCore
    struct SpellSc <: VgtkCore.AbstractScoring end
    public twin_ws, fwd_score, helper, other_use
    twin_ws(n, d, s) = (n, d, s)
    helper(n) = n
    _private_ws(n, d, s) = (n, d, s)
    VgtkCore.scoring_workspace(s::SpellSc, n::Int, d::Int) = twin_ws(n, d, s)
    VgtkCore.score!(ws, s::SpellSc, q, r, n::Int; kw...) = (helper(n); _private_ws(n, n, s); 0.0)
    fwd_score(ws, sc, q, r, n) = VgtkCore.score!(ws, sc, q, r, n)
    other_use(ws, sc, extra) = VgtkCore.score!(ws, sc, Float64[], Float64[], 0)
    """
    spelled = Module(:Spelled)
    Core.eval(spelled, Meta.parseall(src))
    sdir = mktempdir(); mkpath(joinpath(sdir, "src")); write(joinpath(sdir, "src", "a.jl"), src)
    found = ext._hook_spelling_violations(spelled, sdir, sdir)
    @test sort!([(v.check, v.text) for v in found]) == [(:hook_spelling, "fwd_score"), (:hook_spelling, "twin_ws")]
    @test all(v -> v.file == "src/a.jl", found)
    # Core itself has no second spelling of its hooks
    @test isempty(ext._hook_spelling_violations(VisualGeometryToolkitCore, pkgdir(VisualGeometryToolkitCore), pkgdir(VisualGeometryToolkitCore)))

    # one-expression bodies: their shingles normalize identifiers, so every one-line forward of one shape is
    # token-identical; a pair that calls no function in common restates nothing. Two unrelated forwards (VRTK's
    # vignetting coefficients and a target's albedo: Jaccard 1.0 at 29 tokens) are no duplicate ...
    fwd1 = "active_coefficients(v::RadialVignetting{T}, u::AbstractVector) where {T} = _profile_active(v, coefficient_jacobian(v, u))\n"
    fwd2 = "physical_albedo(bd::TexturedTarget{T}, b::AbstractVector) where {T} = printed_albedo(bd, design_chart(bd, b))\n"
    @test isempty(check_duplication(repo("src/a.jl" => fwd1, "src/b.jl" => fwd2); stack = String[]))
    # ... while the same forward under other argument names still is
    same = "vignetting_coefficients(w::RadialVignetting{T}, x::AbstractVector) where {T} = _profile_active(w, coefficient_jacobian(w, x))\n"
    v = only(check_duplication(repo("src/a.jl" => fwd1, "src/b.jl" => same); stack = String[]))
    @test v.check == :similar && occursin("active_coefficients", v.text) && occursin("vignetting_coefficients", v.other)
end

# The owner's policy (2026-11-11): a GPU branch's CPU branch is the SAME
# KernelAbstractions kernel on the CPU backend. A function that branches on the
# backend to run different code, and a pair of bindings whose names differ only
# by a CPU/GPU marker, are duplicates. Planted cases are found; the same kernel
# launched on either backend and the transfer/allocation helpers are left alone.
@testitem "quality: check_duplication finds backend branches and CPU/GPU twins" begin
    using Test
    using VisualGeometryToolkitCore: check_duplication
    function repo(files::Pair...; name = "Consumer")
        dir = mktempdir()
        mkdir(joinpath(dir, ".git"))
        write(joinpath(dir, "Project.toml"), "name = \"$name\"\n")
        for (rel, src) in files
            mkpath(dirname(joinpath(dir, rel)))
            write(joinpath(dir, rel), src)
        end
        return dir
    end
    found(src; extra = ()) = check_duplication(repo("src/a.jl" => src, extra...); stack = String[])
    kinds(src) = sort!([v.check for v in found(src)])

    # backend branching: an `isa` on the backend, on `get_backend`, on a GPU array type
    @test kinds("""
        function smooth!(y, x, backend)
            if backend isa KA.CPU
                for i in eachindex(x); y[i] = x[i] / 2; end
            else
                kernel!(backend)(y, x; ndrange = length(x))
            end
            return y
        end
        """) == [:backend_branch]
    @test kinds("scale!(y, x) = KA.get_backend(x) isa KA.GPU ? gpu_scale!(y, x) : (y .= 2 .* x)\n") == [:backend_branch]
    @test kinds("""
        function total(x)
            x isa CuArray && return sum_kernel(x)
            return sum(x)
        end
        """) == [:backend_branch]
    # a dispatch pair on the backend whose bodies differ
    v = only(found("""
        accumulate!(::KA.CPU, y, x) = (for i in eachindex(x); y[i] += x[i]; end; y)
        accumulate!(backend::KA.GPU, y, x) = (acc_kernel!(backend)(y, x; ndrange = length(x)); y)
        """))
    @test v.check === :backend_branch && occursin("accumulate!", v.text)
    # twin names: a CPU/GPU marker pair, a host/device pair, a prefix pair, a _cuda beside a plain one
    for (a, b) in (("_warp_cpu", "_warp_gpu"), ("sweep_host", "sweep_device"), ("cpu_render", "gpu_render"),
                   ("sort_blobs", "sort_blobs_cuda"))
        v = only(found("$a(x) = x\n$b(x) = 2x\n"))
        @test v.check === :twin_name && Set([v.text, v.other]) == Set([a, b])
    end

    # left alone: the same kernel launched on either backend, a transfer or allocation helper, one marker alone
    @test isempty(found("""
        function smooth!(y, x)
            backend = KA.get_backend(x)
            kernel!(backend)(y, x; ndrange = length(x))
            KA.synchronize(backend)
            return y
        end
        upload(T, dev::KA.CPU, A) = Array{T}(A)
        upload(T, dev, A) = copyto!(KA.allocate(dev, T, size(A)), A)
        to_host(x) = x isa CuArray ? Array(x) : x
        zeros_on(dev::KA.CPU, T, n) = zeros(T, n)
        zeros_on(dev::KA.GPU, T, n) = fill!(KA.allocate(dev, T, n), zero(T))
        workspace_gpu(n) = zeros(n)
        """))
    # a helper is exempt by its WHOLE name (every `_`-token a transfer or allocation word), not by a fragment of it:
    # computational code that starts with `fill`, `transfer` or `copy`, or holds `adapt` or `zones`, is checked
    @test kinds("_fill_sqrt_weights!(sw, w, backend) = backend isa KA.CPU ? (sw .= sqrt.(w)) : sqrt_kernel!(backend)(sw, w)\n") ==
          [:backend_branch]
    @test kinds("transfer_ellipse(H, e) = H isa CuArray ? gpu_conic(H, e) : conic(H, e)\n") == [:backend_branch]
    @test kinds("_adaptive_trials(n, backend) = backend isa KA.GPU ? 2n : n\n") == [:backend_branch]
    @test kinds("_copy_sq_distances_cpu!(q, r) = (q .= r .^ 2)\n_copy_sq_distances_gpu!(q, r) = (q .= r .^ 2)\n") == [:twin_name]
    @test kinds("cones(backend::KA.CPU, x) = x\ncones(backend::KA.GPU, x) = 2x\n") == [:backend_branch]
    # a twin of non-ASCII names is compared by characters (a byte slice of `θ_cpu` threw)
    @test kinds("θ_cpu(x) = x\nθ_gpu(x) = 2x\n") == [:twin_name]
    # a device query's method per backend (the resident threads of a kernel, Core's `_resident_threads`) is left
    # alone; a compute function's methods per backend, beside it in the same file, still are not
    v = only(found("""
        _resident_threads(::KA.CPU, kernel, args, ndrange) = Threads.nthreads()
        _resident_threads(backend::KA.Backend, kernel, args, ndrange) = throw(ArgumentError("no query"))
        accumulate!(::KA.CPU, y, x) = (for i in eachindex(x); y[i] += x[i]; end; y)
        accumulate!(backend::KA.GPU, y, x) = (acc_kernel!(backend)(y, x; ndrange = length(x)); y)
        """))
    @test v.check === :backend_branch && occursin("accumulate!", v.text) && !occursin("resident", v.text)
    # in a comment or a docstring: not code
    @test isempty(found("# if backend isa KA.CPU, the loop runs\n\"\"\"\n    f(x)\n\nNo `x isa CuArray` here.\n\"\"\"\nf(x) = x\n"))

    # exceptions, each with its reason; one that matches nothing is a finding
    toml = "DUPLICATION.toml" => """
        [[backend]]
        file = "src/a.jl"
        function = "total"
        reason = "a planted case"

        [[twin]]
        names = ["sweep_host", "sweep_device"]
        reason = "a planted case"
        """
    @test isempty(found("function total(x)\n    x isa CuArray && return sum_kernel(x)\n    return sum(x)\nend\nsweep_host(x) = x\nsweep_device(x) = 2x\n"; extra = (toml,)))
    stale = found("f(x) = x\n"; extra = (toml,))
    @test length(stale) == 2 && all(v -> v.check === :stale_exception, stale)
    # a backend entry about a file this run did not scan (another package's, in the monorepo's file) is not stale
    other = "DUPLICATION.toml" => """
        [[backend]]
        file = "OtherPackage/ext/OtherCUDAExt.jl"
        function = "__init__"
        reason = "another package's file"
        """
    @test isempty(found("f(x) = x\n"; extra = (other,)))
end
