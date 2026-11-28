# =============================================================================
# VisualGeometryToolkitCoreTestExt — the stack's naming checker and shared test helpers
# =============================================================================
#
# `check_naming` and `naming_scope` (stubs in src/quality/naming.jl), `check_raw_decoding`
# (src/quality/raw_decoding.jl), `check_duplication` (src/quality/duplication.jl), `check_splat`
# (src/quality/splat.jl), and the
# helpers every stack package's tests share — `rows_cost`, `check_rows_jacobian`,
# `test_naming`, `test_docs`, `sensor_fixture` (stubs in src/quality/test_helpers.jl).
# Every caller is a test, so they load with the Test standard library rather
# than with the package.
# =============================================================================
module VisualGeometryToolkitCoreTestExt

using Test: Test
using TOML: TOML
using ForwardDiff: ForwardDiff
using StaticArrays: StaticArray
using VisualGeometryToolkitCore: VisualGeometryToolkitCore, NamingViolation, RawDecodingViolation, DuplicationViolation, SplatViolation, residual_rows!, residual_jacobian_rows!,
    Attributed, Recorded, _block_coordinate_descent!, StopAfterIteration, current_cost, solver_state, trace, init_state!, RECORDED_NESTED_STATES, snake_case
import VisualGeometryToolkitCore: check_naming, naming_scope, check_raw_decoding, check_duplication, check_splat, test_splat, _test_gate, rows_cost, check_rows_jacobian, test_naming, test_docs, thrown_message, warm_allocated, sum_first_components, test_duplication,
    test_recorded, readme_examples, page_examples, install_lines, install_table, install_packages, loaded_packages, readme_environment, run_readme_child,
    test_readme_row, test_readme_example, julia_blocks, sensor_fixture
using VisualGeometryToolkitCore: ReadmeExample
import VisualGeometryToolkitCore: test_scoring_contract, test_local_optimization_contract, test_constraint_problem, check_algorithm_traits,
    test_manifold_contract

include("VisualGeometryToolkitCoreTestExt/lexers.jl")        # the one Julia token walk and the one `#`-language lexer the checks share
include("VisualGeometryToolkitCoreTestExt/check_naming.jl")
include("VisualGeometryToolkitCoreTestExt/check_raw_decoding.jl")   # the one RAW path (reads naming_scope)
include("VisualGeometryToolkitCoreTestExt/check_duplication.jl")    # one implementation per concept (reads both)
include("VisualGeometryToolkitCoreTestExt/check_splat.jl")          # no splat of a data-length collection (DUPLICATION.toml's [[splat]])
include("VisualGeometryToolkitCoreTestExt/test_helpers.jl")
include("VisualGeometryToolkitCoreTestExt/test_docs.jl")         # the docstring gates every package runs
include("VisualGeometryToolkitCoreTestExt/contracts.jl")
include("VisualGeometryToolkitCoreTestExt/readme.jl")       # the README's examples, run as a reader runs them
include("VisualGeometryToolkitCoreTestExt/sensor_fixture.jl")   # the ONE builder of sensor-model fixtures (D13)

end # module VisualGeometryToolkitCoreTestExt
