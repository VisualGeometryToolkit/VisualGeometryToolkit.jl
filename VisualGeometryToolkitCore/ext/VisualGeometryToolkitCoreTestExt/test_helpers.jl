# =============================================================================
# The stack's shared test helpers (stubs and docstrings: src/quality/test_helpers.jl)
# =============================================================================

# The `m` residual rows of `lm` at chart point `θ`, into a fresh buffer of θ's
# element type (so a Dual flows through).
_rows(lm, θ, m::Integer) = residual_rows!(Vector{eltype(θ)}(undef, m), lm, θ)

rows_cost(lm, θ, m::Integer) = sum(abs2, _rows(lm, θ, m))

function check_rows_jacobian(
        lm, θ, m::Integer; atol = 0.0, rtol = 0.0, reference = ForwardDiff.jacobian,
        jacobian::AbstractMatrix = Matrix{Float64}(undef, m, length(θ))
    )
    J = residual_jacobian_rows!(jacobian, lm, θ)
    J_ref = reference(z -> _rows(lm, z, m), θ)
    err = maximum(abs, J - J_ref)
    bound = atol + rtol * max(1.0, maximum(abs, J_ref))
    ok = err <= bound
    ok || @warn "check_rows_jacobian: the analytic rows Jacobian misses its reference" reference err bound
    return ok
end

# A gate as a test: every finding printed, and `@test` that there is none.
function _test_none(found)
    isempty(found) || foreach(v -> println(stderr, v), found)
    Test.@test isempty(found)
    return found
end

test_naming(M::Module) = _test_none(check_naming(M))   # the parsed rules and R20's run-time check
test_duplication(M::Module; kwargs...) = _test_none(check_duplication(M; kwargs...))
test_splat(M::Module; mode::Symbol = :enforce, kwargs...) =
    _test_gate(mode, "splat of a data-length collection", () -> check_splat(M; kwargs...))

# A gate in a mode (stub in src/quality/test_helpers.jl; test_quality_gates' gates and test_splat):
# `:enforce` — `@test` the findings are empty, each logged on failure; `:report` — each finding logged
# and the gate recorded broken (empty: an ordinary test that holds); `:off` — nothing. `findings()` is
# called only when the gate runs.
const _GATE_MODES = (:report, :enforce, :off)
function _test_gate(mode::Symbol, what::AbstractString, findings)
    mode in _GATE_MODES || throw(ArgumentError("gate mode for $what must be one of $_GATE_MODES, got :$mode"))
    mode === :off && return nothing
    found = findings()
    isempty(found) || @warn "$what: $(length(found)) finding(s) ($mode)" findings = join(string.(found), "\n")
    if mode === :enforce || isempty(found)
        Test.@test isempty(found)
    else
        Test.@test_broken isempty(found)
    end
    return found
end

warm_allocated(f, args...) = (f(args...); @allocated f(args...))

sum_first_components(f, xs) = (s = 0.0; for x in xs; s += f(x)[1]; end; s)

function thrown_message(f; shown::Bool = false)
    try
        f()
    catch e
        shown && return sprint(showerror, e)
        e isa ArgumentError ? (return e.msg) : rethrow()
    end
    return ""
end

# A recorded run is the bare run (block_coordinate_descent's `Recorded`).
# Everything a state holds that a run moves (numbers, arrays, best iterates,
# the nested states named in `nested`), not the shared workspaces it points into.
_snap(x::Union{Number, Symbol, Nothing}, nested) = x
_snap(x::AbstractArray{<:Number}, nested) = collect(x)
_snap(x::StaticArray, nested) = Tuple(x)
_snap(x::Attributed{<:Any, @NamedTuple{cost::Float64}}, nested) = (_snap(x.value, nested), x.cost)   # a best iterate
_snap(x, nested) = isbits(x) ? x : nameof(typeof(x)) in nested ?
    Tuple(_snap(getfield(x, i), nested) for i in 1:fieldcount(typeof(x))) : :skipped
_snap_state(st, nested) = Tuple(_snap(getfield(st, i), nested) for i in 1:fieldcount(typeof(st)))
_fingerprint(res, nested) = (_snap(res.u, nested), res.retcode, res.stats.nsteps)

function test_recorded(make; nested = RECORDED_NESTED_STATES)
    # one run of `make()`'s problem and algorithm on its cache, its state read with `solver_state`; `k` caps the budget
    function cached(k)
        prob, alg, _ = make()
        c = VisualGeometryToolkitCore.init(prob, alg; stops = StopAfterIteration(k))
        return VisualGeometryToolkitCore.solve!(c), solver_state(c)
    end
    # the full run, bare and recorded
    _, _, max_iter = make()
    bare, st = cached(max_iter)
    bare_state = _snap_state(st, nested)
    prob2, alg2, _ = make()
    st2 = init_state!(alg2.method, prob2.f, prob2.u0, StopAfterIteration(max_iter))
    rec = Recorded(st2)
    Test.@test isequal(_fingerprint(_block_coordinate_descent!(rec, alg2.likelihood, alg2.method, prob2.f, prob2.u0,
                                                              StopAfterIteration(max_iter)), nested), _fingerprint(bare, nested))
    Test.@test isequal(_snap_state(st2, nested), bare_state)
    t = trace(rec)
    Test.@test t.reason !== VisualGeometryToolkitCore.CONTINUE   # the record the run ended with (the result's, compared above)
    k_run = bare.stats.nsteps
    k_rec = length(t.iterates)
    Test.@test k_rec == (first(t.reason) === VisualGeometryToolkitCore.ReturnCode.Failure ? k_run - 1 : k_run)
    Test.@test length(t.cost) == length(t.s2) == k_rec
    # iterate for iterate: the bare run truncated after k is the recorded run's k-th entry
    for k in 1:k_rec
        resk, stk = cached(k)
        Test.@test isequal(current_cost(stk), t.cost[k])
        Test.@test resk.stats.nsteps == k
        k == k_rec && Test.@test isequal(_snap_state(stk, nested), bare_state)
    end
    return k_rec
end
