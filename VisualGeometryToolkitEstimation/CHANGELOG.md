# VisualGeometryToolkitEstimation changelog

## 0.13.1

- **Julia 1.13.4 or newer** (`julia = "1.13.4"`, was `"1.13"`), the stack's one Julia floor. On Julia 1.13.0 (macOS,
  Apple silicon) NLLSsolver 5.3.4's `updatesymA!` raises an `ArgumentError` from `Base.unaliascopy` of a
  `StaticArrays.SizedArray` under VisualGeometryToolkitCore's Levenberg–Marquardt route; on the same runners Julia
  1.13.4 runs it without error (RadiometricCamera 0.6.2, General #178313's review). The test and docs environments carry
  the same floor. No API change, no record change.

## 0.13.0

A breaking release on VisualGeometryToolkitCore 0.14 (`[compat]` VisualGeometryToolkitCore `"0.14"`): every estimator is
`solve(problem, algorithm)` (CommonSolve's verb, Core's front end; docs/design/sciml-mapping.md and
docs/design/core-0.14-spec.md in the monorepo). Numerics are unchanged: the golden records of 0.12.2 replay bit for bit
(`ci/golden/`), the deliberate exceptions listed in `ci/golden/intended_changes.toml`.

### A class is named by its problem type (the owner's ruling, 2026-11-30)

`optimization_strategy_from_toml(class, table)`, `lo_from_toml(T, class, table)` and the
`lo_resolve_efficiency_constant(T, K, class, v)` hook take the class as a positional TYPE argument (signatures.md's slot
(4); `HomographyProblem`; a table that configures another type names it, `CameraPosesProblem`, `AbsoluteRotations`,
`LinearModel`), never a Symbol and never a keyword (was `…(table; class = :homography)`). On the same rule
`scoring_from_toml(problem, table)` takes its problem type positionally (was `scoring_from_toml(table; problem)`; a
downstream scorer's reader is `scoring_from_toml(T, problem, table; section)`). Core's `argorder_check.jl` now runs in
this package's quality gate. The class table has one owner here, and its public reading is `class_tag(P)` (new, public): the
tag rule's name of a family problem type with `Problem` stripped (`class_tag(FundMatProblem) == "fund_mat"`), the key a
downstream package's per-class record stores (LocalOptimizationDoneRight's tuning constants). Bits `===`.

### `consensus_posterior!` (audit3 M1)

`consensus_posterior(pws, problem, cs, buf, scoring, a)` re-seeds `pws` in place, so it is `consensus_posterior!` (the
signatures rule: a function that modifies an argument ends in `!`). The old name is in Core's RETIRED_NAMES. Bits `===`.

### The posterior-weight iteration's state is its cache's (VisualGeometryToolkitCore 0.14, ruling R9)
- **Breaking:** `PosteriorLikelihood(; scale_update, prior_update = FixedPrior(1/2), nu_update)` and
  `LossPlainWeights(loss[, restricted = false])` are configuration: the posterior they move is the run's
  `PosteriorIrlsState`'s, their hooks `update_nuisance!(state, policy)`, `update_weights!(state, policy)` and their
  readings `robust_weight(policy, state)`, `inlier_weight(policy, state)`, `is_inlier(policy, state, i)` (were
  `PosteriorLikelihood(rws, n; …)`, `LossPlainWeights(rws, n, loss[, consensus])` and the one-argument forms).
  `LossPlainWeights`' consensus restriction is its `restricted` flag; its seed rebuilds the scorer's mask.
- **Breaking:** `PosteriorIrlsMethod(model_update, stop, seed)` is configuration (was `PosteriorIrlsMethod(lo_ws, …)`,
  the method holding the workspace): `seed` its seeding policy (the consensus set of a `ScoredProblem`, a fit's own).
  Its `PosteriorIrlsState` owns the posterior and the residual buffers, built and re-seeded by `init_state!`; a weight
  policy of another package reads it through `posterior(state)` and `shape_parameter(state)` (new).
- **Breaking:** `posterior_irls!(likelihood::AbstractWeightPolicy, L, problem, model, cs, buf, scoring, a; max_iter)`
  takes the policy (was a `(rws, n) -> policy` closure). `consensus_posterior(pws, problem, cs, buf, scoring, a)`
  re-seeds a posterior in place (was `consensus_posterior(L::LoBuffers, …)`).
- New: `ScoredProblem(problem, cs, buf, scoring, refine)` — a block-coordinate local optimization's run data as its
  problem; `lo_cache!(L, prob, alg; stops)` — the local optimizer's kept cache per type (`init`, then `reinit!`).
  `LoBuffers` holds the refit workspace, the one-LM strategies' `weights` buffer and the kept caches (its posterior and
  residual buffers moved into the caches' states). `ResidualMixture`'s fitted mixture is its cache's state's posterior;
  `DivisionCameraFit`'s legs re-seed one cache (the first at the median residual, an audited leg refreshed at the
  audited guess, a continued leg on the posterior the last run left), its verbose trace the cache's `trace`.
  The hooks take the mutated state first (`update_nuisance!(state, policy)`), and `PosteriorIrlsMethod`'s
  `init_state!` the run's stops (Core 0.14's forms). Bit-identical (the golden records in both modes).
### Reuse: a cached camera-regression refine allocates nothing (lead's ruling R6, 2026-11-28)
- The camera-regression refine's per-sample errors and their norms (`metadata.residuals`) are its workspace's buffers
  (the chart problem's `chart_workspace`), so `solve!(reinit!(c, guess))` allocates nothing (bench014 `camreg_kb4`
  28 → 0 allocations); the result's `residuals` alias them until the cache's next solve. The edge-band maximum is reduced
  without an intermediate array, and a physical K's symmetry residual (NaN) maps no offsets (the same values). It reads Core's `stationary` as the
  value it now is.

### Conformance hygiene
- The relative-pose bundle reads Core's LM record as `metadata.objective` (was `metadata.cost`, Core 0.14's rename).
- **`configs/default.toml` is version 3**: every table is named after the algorithm or problem it configures.
  `[pipelines.<class>]` is `[<problem>.ransac]` and `[refine.<class>]` `[<problem>.levenberg_marquardt]`
  (`[homography_problem.ransac]`, `[fund_mat_problem.levenberg_marquardt]`, …); `[hand_eye_problem]` holds
  `motion_pairs` and `min_rel_angle_deg` (the robot-world fit's init reads the same default), the robot-world fit's
  `tol` is `[reweighted_least_squares.robot_world_hand_eye_calibration]`, the lift seed
  `[radial_homography_problem.lift_seed]`, `[relpose_bundle]` `[relative_pose_problem]`, `[simfitpp]` `[sim_fit_pp]`
  and `[mixture_em]` `[residual_mixture.config]` (`ResidualMixture`'s `config`). `ESTIMATION_CONFIG_VERSIONS` gains the
  version-2 → 3 step: a stored 0.12 or 0.13 file reads at version 3 (tested on both shipped files).
- **`RadialHomographyProblem(pairs; center, sampler, minimal_solver = Homography5ptRadial(; extra_check = true))`**: the
  hypothesis path is the minimal solver itself (`Homography4pt()` for the four-point path); `extra_check` is the 5-point
  solver's field and the backend the solver's. The keywords `minimal`, `extra_check` and `backend` are refused, naming
  `minimal_solver`. Bit-identical.
- **`HandEyeProblem(cs; motion_pairs = ConsecutiveMotionPairs())`**: the frame pairs are types, `ConsecutiveMotionPairs()` and
  `AllMotionPairs()` (exported; supertype `MotionPairs`), a TOML value their tag in `MOTION_PAIRS_TAGS` (`"consecutive"`,
  `"all"`); a `Symbol` is refused. Bit-identical.
- **`DivisionCameraMetadata`'s Student-t `ν` field is `dof`**, read by `dof(result)` (Core's contract reading), as the
  bundles' metadata spell it.
- The camera-and-poses, rotation-centre and robot-world bundles assemble their results from Core's `FitResult` and
  residual summary, read by field (`r.u`, `r.retcode`, `r.stop_rule`, `r.stats.nsteps`, the summary's rows): the
  internal repacking into the retired block-LM tuple is gone. Bit-identical.
- The camera regression and the SplineLens bundle reach no Core internal: they read Core's public `lens_terms`,
  `bounding_radial`, `radial_distance`, `default_spline_grid(…; spacing)`, `calibration_stage`, `has_present_window`
  and the batched lens `project(lens, rays, seeds; fold)`. Bit-identical.
- `KeepModel` and `ParameterChangeStop` take their field as a keyword too; a tagged TOML table builds its type by keyword
  (Core's `construct_from_table`, the values as written), so no positional field splat remains (no DUPLICATION.toml entry).
- The tests bind the stack's canonical aliases (`VgtkEstimation`, `VgtkCore`).
- **The front-end gaps (2026-11-27).**
  - **An external refit runs through `LocalOptimization`** (G6, G-p): a strategy of the `ExternalRefit` family
    (`BackendRefit`, an adaptive-width arm) is `init(RefineProblem(f, θ₀, (; frame)), LocalOptimization(strategy;
    scoring); width)`, `reinit!(c, θ₁; width)` (its `prepare_external!`, outside the timing bracket) and `solve!(c)` (its
    `external_refit!`, the bracket of one refit); a declined preparation is the no-refit record `(InitialFailure,
    NoRule)`, `u = nothing`. `width` is a `LossWidth` or a `FixedS2`; `scoring` may be `nothing` for an external refit
    only. The refit's and the declined record are one type (the refiner's record type widened by `Nothing`),
    so the cache's `solve!` is inferred and the reuse bracket allocates nothing of its own.
  - **`LocalOptimization` and `Ransac` take the local optimization's `stops`** (G1, G-g): the strategy at them, Core's
    `with_stops` (`StopAfterIteration(n)` for an IRLS, `LmStops` for a `BackendRefit`); `reinit!(…; stops)` of the type
    `init` saw. `CountedLO` and `TerminalLO` forward them.
  - **`SelectionGrid(problem_type, grid, staged; rng_of)`** (exported): `solve(EnsembleProblem(SelectionGrid(…), n),
    ScoreSelection(scoring), EnsembleKernel(backend))` is a staged batch's every (pool, width) selection, an
    `EnsembleResult` (Eval V3). `ScoreSelection`'s type parameter is no longer bound to `AbstractScoring` (a grid family
    of another package selects through it); its per-pool form still requires a scorer.
  - **Breaking:** `ConsensusScale` moved to VisualGeometryToolkitCore (import it from there); this package's
    `export ConsensusScale` is removed. The RANSAC result's σ̂ reads it. Bit-identical.
  - `PosteriorIrlsMethod(lo_ws, model_update, stop)`: its workspace `lo_ws` is the local optimizer's `LoBuffers` (whose
    refit workspace the model update hands `refine!`, and whose state `posterior_irls!` seeds), a fit's posterior and
    residual buffers, or a bare refit workspace; Core's `init_state!` of the method returns the state on those buffers.
    The run is a `BlockCoordinateDescent` CACHE: `posterior_irls!` keeps one in the `LoBuffers` (one per cache type,
    `init` once, `solve!(reinit!(c, θ; f, alg, stops))` per call; a workspace built for one solve uses the task's),
    `ResidualMixture` and `DivisionCameraFit` (its legs, a verbose trace on its buffers) one per fit. Bit-identical.
  - Performance (one-shot `Ransac` and `LocalOptimization` solves): the scorer–workspace composition is checked once,
    at `init` and at a `reinit!` that changes it, never per `solve!` (its `which` cost ~45 allocations); a one-shot solve
    builds its workspace with the task's refit caches (`RefitSlot` of the task, no LM built per solve); the workspace's
    minimal sample size is a `Val` (`RansacWorkspace(n, Val(k), …)`), so the caches built on it are inferred. Measured
    allocations / bytes per call, OLD → NEW (`scratchpad/bench014` data, Julia 1.13.4): one-shot `lo_ransac` 225 / 42904
    → 120 / 19568, `lo_irls_msac` 166 / 39752 → 121 / 19728; batches `lo_ransac` 1807 / 345088 → 966 / 164104,
    `lo_irls_msac` 1333 / 319760 → 974 / 165784, `lo_irls_stu` 1153 / 439632 → 790 / 286744; a `LocalOptimization`
    cache's reuse 0 / 0.
  - An extent-bounded run (`p = (; extent)`, a `BoundedProblem`) refits on its workspace's kept refit cache: its
    `refit_workspace` is its inner problem's, the problem `refine!` refits (a slot built for the wrapper never matched,
    so every refit was a one-shot LM). The context `p` of a find, an external refit and a `ScoreSelection` is read by
    Core's one `read_context` (its `ArgumentError`). Bit-identical.

- **`Rigid3` is retired** (check_naming R20, a `const` naming one concrete type; owner 2026-11-24). The hand-eye problem
  carries its motion type as a parameter, `HandEyeProblem{S, U, E}` (`model_type` `E`, an unlabeled
  `PlainEuclideanMap{3, Float64}` with a `RotMatrix{3}` rotation and a `Vec3` translation), and the robot-world
  calibration its pose type (`RobotWorldHandEyeCalibration{K, P}`); build a pose as `EuclideanMap(RotMatrix{3}(R),
  Vec3(t))`. Bit-identical.

### On Core 0.14's breaking set (R22: one front end; the bundles on the block contract)
- **Hot paths allocate less and infer (2026-11-27, bits `===`).** `HomographyProblem(cs)` (and `FundMatProblem`,
  `EssentialProblem`) without observation maps is ONE concrete type: no map given is the identity decided by the types,
  not a run-time test of default identity matrices (a refine built in place now infers; its boxed problem is gone).
  The relative-pose bundle's block contract allocates nothing per point: `block_variables` states the N + 1 variables
  into the task's one vector, `residual_blocks` is a lazy view of the call's data (Core copies both into its kept
  problem), so a one-shot `RelativePoseProblem` refine allocates 1.4 KB at N = 1000 (was 178 KB; 10 allocations,
  was 15); its test bounds the bytes per point. The camera-regression refine implements Core's `chart_workspace`:
  its source's samples over the region, their device copies and the reduction's buffer, and the chart at the guess,
  built once per cache (a one-shot refine builds its chart once: `chart_size` no longer builds it a second time) and
  kept across `solve!(reinit!(c, u0))`; the chart is typed by the workspace, so a reused cache's `solve!` infers; the
  per-sample errors are scaled to pixels in place. One-shot 130 → 95 allocations, 70 128 → 64 352 bytes; reused
  104 / 67 856 → 27 / 6 544.
- **The local optimization's refits run through Core's front end.** A chart problem's refit workspace is a
  `RefitSlot` (`refit_workspace(problem)`): Core's summary-free refine cache, `init(RefineProblem(p, zero(M)),
  LevenbergMarquardt(; optimization_strategy = nothing); weights, summary = nothing)`, re-pointed per refit by
  `solve!(reinit!(c, θ; f = p, weights)).u` (0 allocations warm, against 38 for the retired chart kernel), and for a
  `Triggs{K}` local optimization a second cache at its deployed loss (`width = loss`; `reinit!` 0, `solve!` 8 against
  53). The problems' refit chart and rows are Core's contract generics `refit_chart`/`refit_rows` (the radial seed
  chart, the RadialCamera decline, PnP's calibrated rows). `refit_workspace(P, n[, local_optimization_strategy])` (a type, no data)
  is an empty slot of the same concrete cache types (inferred from `P`), which the first refit fills, so a
  pre-allocated `RansacWorkspace(P, n, …)` refits allocation-free too. Bit-identical.
- **The posterior-weight iterations solve `BlockCoordinateDescent`** with their seeded state as the problem's context
  (`solve(RefineProblem(problem, θ₀, state), BlockCoordinateDescent(method; likelihood); stops =
  StopAfterIteration(max_iter))`): the RANSAC local optimization, `ResidualMixture` and `DivisionCameraFit`. The stop
  criteria record the enums: `StopWhenParameterChangeLess` is `(Success, ParameterChange)`, `StopWhenNoImprovement`
  `(Success, NoImprovement)` (`(Success, CostDecrease)` under a held model), `CONTINUE` while running; the
  `stop_rule(criterion, method)` methods are folded into them.
- **The bundles implement Core's block contract** (`block_variables`, `residual_blocks`, `residual_summary`,
  `block_result`; the `block_refit` methods are gone): `RelativePoseProblem` (too few correspondences is Core's
  `minimal_sample_size` guard, 5), `CameraPosesProblem` (every parametrization: each states its bundle at the guess
  and assembles its result through its one pipeline), `RobotWorldHandEyeProblem` (`RowsWithJacobian`: the covariance's
  Jacobian is Core's summary). Bit-identical. `CameraPosesProblem` and `RobotWorldHandEyeProblem` implement Core's
  `block_structure`: each solve runs the bundle's pipeline once (its blocks, variables and the assembly of its
  result), and `block_result` assembles from that statement; the robot-world refine is inferred concrete. Measured
  warm against the non-breaking line: CameraPoses' pinhole refine 73237 → 73673 allocations (it was 99243, the pipeline
  run three times at ~1.5× the time), robot-world M = 3 1263 → 1164, M = 20 6079 → 5848, its Triggs refine 5045 → 1205. A physical seed of a `RelativePoseProblem` refine (its translation in
  metres) is an `ArgumentError` naming `ustrip(m, pose)` (the pose is up to scale; it was a `MethodError`).
- `retcode_symbol` is read nowhere: the docstrings state the `(retcode, stop_rule)` records; `DivisionCameraFit`'s leg
  audit reads its record (a failed leg: a failure code other than a seed-kept guard or a no-model verdict, or a
  non-finite start: the records the retired map named `:solve_failed`, unchanged). The division
  fit's posterior seed is Core's `MedianNormScale` on the finite residuals; `GeneralizedCrossValidation` minimizes by
  `GridBrent`; the P3P sample gate calls Core's public `are_points_distinct`.
- **`ReprojectionResidual()` is the pixel refine alone** (breaking): a `CameraPosesProblem` on `RotationCenterViews`
  with `residual = ReprojectionResidual()` refines on the exact pixel reprojection error FROM ITS GUESS; it no longer
  runs the bearing refine first. One refine per solve: the bearing-then-pixel flow is two solves, the pixel refine's
  guess the bearing refine's estimate (`rb = solve(RefineProblem(CameraPosesProblem(cs; fixed), u0), alg)`, then
  `solve(RefineProblem(CameraPosesProblem(cs; fixed, residual = ReprojectionResidual()), rb.u), alg)`), the same
  arithmetic in the same order as the fused form, bit for bit. The dots of the pixel refine are those that
  back-project and project at its guess (`metadata.without_bearing`, `without_projection`, as before).

### Conformance (no public estimator outside `solve`)
- **`draw_hypotheses` and `Hypotheses` are internal** (`_draw_hypotheses`, `_Hypotheses`): the generator solves
  minimal problems (`sample_models`), so it is an estimator, and only Estimation uses it. A pool record is
  `PoolPair(rng, problem, raw; target, max_trials, variance)`, unchanged; its from-hypotheses form is internal.
- **`CameraRegression(; refine)`**: the fit then its refine is one solve,
  `solve(EstimationProblem(CameraRegressionProblem(L, source, region)), CameraRegression(; refine = LevenbergMarquardt()); stops)`.
  It runs the linear fit (the family's anchor for a family with no linear form, or a failed fit), then the refine
  over the part of the region a bounded source images; the refine's result is returned (bit-identical to the two
  solves). The suite's `fit_then_refine` helper, which reached four internals, is deleted. `CameraRegression` reads
  its own fields without reflection.
- **`irls_termination` → `irls_retcode(converged, closed_form)` and `irls_stop_rule(converged, closed_form)`**: the
  reweighted loops' one termination record as its two fields (no tuple result); the loop's failed weighted solve is
  `(InternalLinearSolveFailed, NoRule)`, recorded directly. BlobBoards' per-blob IRLS calls both.
- **`ScoreSelection(scoring)`** (new, `ClosedFormKind`): the best-scoring stored model of a hypothesis pool,
  `solve(EstimationProblem(PoolSelection, pair => R | R), ScoreSelection(scoring))`, with a streaming cache
  (`reinit!(c; p = (; budget))` continues a running best over a sampling budget; `reinit!(c; alg)` takes a new scorer
  of the cache's type, checked against the kept workspace, `check_workspace`): the sample-budget engine's
  selection, formerly hand-rolled in VisualGeometryToolkitEval.
- **`LikelihoodRatioSelection(refine)`** (new, `RefineKind`): model selection between refines,
  `solve(RefineProblem(f, (θ₁, θ₂, …)), LikelihoodRatioSelection(LocalOptimization(…)))` keeps the candidate whose
  seeded local optimization scores highest (the first on a tie); every candidate's result is in its metadata. Two
  options, off by default: `stop_on_failed_first` (a first start whose refine finds no model ends the selection, its
  record alone, `selected = 0`, the later starts not refined) and `undecided_keeps_later` (a later candidate replaces
  unless the kept score minus its own is `≥ 0`: a NaN difference — a NaN score, equal infinite scores — keeps the
  later). BlobBoards' planar pose disambiguation selects with both on (its own copy of the rule is deleted).
- `posterior_irls!` is documented as what it is, a local-optimization contract step for strategy authors.
- **A camera regression's sample density is a type, not a `Symbol`**: `CameraRegressionProblem(…; weight =
  ImageMeasure() | SolidAngleMeasure() | UniformMeasure())` (was `:image`, `:solid_angle`, `:uniform`), recorded in
  `CameraFitMetadata.weight`. Any other value is the same `ArgumentError`, naming the three. Bit-identical.
- `CountedLO.call_records` holds one `FitResult` per call (its termination record: `retcode`, `stop_rule`, `stats`,
  `rms`, `n`; no model), not a NamedTuple: read `r.stats.nsteps` for the call's iterations.
- No algorithm calls another `__solve`: the view-graph and filtered rotation averaging, the physical robot-world and
  rigid-alignment forms and SimFitPP's pool-record form share one private kernel each. Bit-identical.

### Changed (breaking)
- `reinit!(cache[, θ₀]; f, p, alg, rng)` on a `Ransac` or `LocalOptimization` cache (owner ruling 2026-11-26): a new
  algorithm of the same concrete type re-resolves its scorer, strategy and config against the kept workspace (rebuilt
  only when the data outgrow it), and an rng of the same type replaces a find's. Another type is an `ArgumentError`
  before anything changes; a local optimization takes no rng. A result's `resid` and weights ARE the cache's buffers
  until the next `solve!`.

- **Finds are `Ransac`.** `find_homography`, `find_fundmat`, `find_essential`, `find_absolute_pose`, `find_hand_eye`,
  `find_radial_homography`, `find_radial_camera`, `find_rotation`, `find_circle` and `find_ellipse` are deleted:
  `solve(EstimationProblem(XProblem(data…), p), Ransac(; scoring, local_optimization_strategy, config); rng)`, the
  family problem (`HomographyProblem(cs)`, `EssentialProblem(camera1, camera2, cs)`, …) the public `f`, `p = (; extent)`
  the validity region. `ransac`/`ransac!` are deleted (the same `Ransac`; workspace reuse is `init` → `solve!` →
  `reinit!(cache; f)`). A workspace's storage precision is `Ransac(Float64; …)`; `max_trials`/`min_trials` are
  `config`'s.
- **Refines are Core's `LevenbergMarquardt`.** The ten `refine_*` of the families are deleted:
  `solve(RefineProblem(XProblem(data…), θ₀), LevenbergMarquardt(; optimization_strategy); scale | width)`; the refine
  body (`RefineMetadata`, the scale input, the chart refit, the zero-weight rows, `bundle_loss`) moved to
  VisualGeometryToolkitCore. The `workspace` keyword is gone (the chart LM's task-local buffers serve). A refusal of a
  keyword the solve does not take is a `MethodError` (was an `ArgumentError` naming the refine).
- **`locally_optimize` is `LocalOptimization(strategy; scoring, score_guard)`** on `RefineProblem(f, θ₀[, (; extent)])`
  (a model or a `FixedModels`).
- **Renamed hooks.** `solve(problem, idx)` → `sample_models(problem, idx)`; `fit_hypothesis` → `sample_hypothesis`;
  `locally_optimize_rescored!` → `rescore_and_optimize!`; Core's `refine_external!`, `refine_workspace`,
  `refine_width` → `external_refit!`, `refit_workspace`, `refit_width`.
- **`pooled_noise_scale` is `PooledScale()`** on `EstimationProblem(NoiseScale, results)` or
  `EstimationProblem(NoiseScale, scales => dofs)`.
- **Results are read by field** (`r.u`, `r.retcode`, `r.stats.nsteps`, `r.resid`, `r.metadata.quality`); the per-datum
  residuals of a RANSAC result and a refine are `r.resid` (no longer `metadata.residuals`). Every metadata with weights
  subtypes Core's `AbstractFitMetadata{L}` (one `weight_kind`).
- **Local-optimization and refine results moved** (VisualGeometryToolkitCore 0.14's deterministic Sampson Jacobian):
  the chart LM's rows used to depend in their last bits on how the code was compiled (a package-image copy and a JIT
  copy fused StaticArrays' `muladd`s differently); they are explicit `fma` chains now, the same in every compiled copy.
  The finds' local optimizations and the refines of the Sampson-constraint problems (homography, fundamental and
  essential matrix, circle, radial camera, rotation) move against 0.12:
  | max relative move per result | records |
  |---|---|
  | ≤ 1e-12 | 425 |
  | (1e-12, 1e-10] | 98 |
  | (1e-10, 1e-6] | 95 |
  | (1e-6, 1e-3] | 39 |
  | > 1e-3 | 25 |
  | a trace changed length | 1 |

  683 golden records move (1554 leaves); `ci/golden/intended_changes.toml` lists each with its exact old and new bits
  and its size. The large moves are ill-conditioned refines (an essential matrix whose sign representative flips around
  a ~5e-10 move, or a refine that stops at another iterate) and rotation averagings on a five-edge graph that carry the
  last-bit change to another solution; 28 results change an iteration count or a stop rule.
  VisualGeometryToolkitCore's complete pin (owner, 2026-11-26) also states every product of the constraint and of the
  whitening, so the residual the scorers read and the one the LM's rows carry are bit-identical. The finds' and
  refines' results move again: 923 golden cases, of which 711 move by at most 1e-10, 112 in (1e-10, 1e-6], 34 in
  (1e-6, 1e-3] and 66 above 1e-3 (the classes are listed in Core's entry). The essential IRLS local optimization is
  back at 0.12's runtime (0.995×), where the first pin had left it 2× slower.

- **Configuration version 2.** `configs/default.toml` states `config_version = 2`; its estimator tables are named after
  the algorithm or problem that reads them. A stored version-1 file (0.12 and earlier) is read with
  `VisualGeometryToolkitCore.migrate_config(TOML.parsefile(path), ESTIMATION_CONFIG_VERSIONS)`.
- A PrecompileTools workload: the homography refine (`LevenbergMarquardt`), so a fresh process's first refine does not
  compile it (new dependency PrecompileTools). The find is left to the JIT by the owner's decision (2026-11-24): with
  it in the workload, the package-image copy of its scoring loop ran 5 % slower and a find without local optimization
  3.7 % slower than 0.12, over the runtime gate; refine-only, every gate holds. `DivisionCameraMetadata` is `public`.
- **Fits are algorithm types.** `fit_rotation`, `fit_linear`, `fit_rigid_alignment` and `fit_robot_world_hand_eye` →
  `ReweightedLeastSquares(; optimization_strategy, tol)` on `EstimationProblem(RotMatrix{3} | EuclideanMap{3} |
  LinearModel | RobotWorldHandEyeCalibration, data[, p])`; `fit_rotation_averaging` → `RotationAveraging`,
  `fit_filtered_rotation_averaging` → `FilteredRotationAveraging` (on `EstimationProblem(AbsoluteRotations, graph)`);
  `fit_residual_mixture` → `ResidualMixture` (on `EstimationProblem(PosteriorWeightState, distances, (; model_dof))`);
  `simfitpp_loss_width`/`simfitpp_select` → `SimFitPP` (an `rng` solve keyword); `fit_camera` → `CameraRegression` on
  `CameraRegressionProblem(T, source, region; …)`, `pspline_grid` → `PSpline`, `fit_forward_spline` → `ForwardSpline`,
  `optical_axis` → `OpticalAxis`; `fit_radial_camera` → `RadialCameraFit`; `fit_division_camera` → `DivisionCameraFit`.
- **Bundles are block problems refined by `LevenbergMarquardt`.** `refine_camera` → `RefineProblem(CameraRegressionProblem(…),
  guess)`; `refine_camera_and_poses` (every form) → `RefineProblem(CameraPosesProblem(…), (; camera, poses[, board_poses |
  views]))`; `refine_robot_world_hand_eye` → `RefineProblem(RobotWorldHandEyeProblem(camera, markers), guess)`;
  `refine_relative_pose` → `RefineProblem(RelativePoseProblem(K1, K2, cs), pose)`, now a `FitResult`. Their LM settings
  (`max_iter`, `ftol`, `xtol`, `max_time`) are the solve's `stops`.
- **Deleted:** `approximate_camera` (the regression's fit, then its refine); internal now: `division_camera_step`,
  `unbiased_median_variance`, `fit_line`; `n_without_bearing`, `without_bearing`, `without_projection` (read the metadata's
  fields). `irls_termination`'s keyword `solve_failed` is `linear_solve_failed`. Configuration tables renamed after
  their algorithm or problem (`[division_camera_fit]`, `[camera_poses_problem]`, `[camera_regression_problem]`,
  `[reweighted_least_squares.*]`, `[rotation_averaging]`, …).
- **The family problems hold any number of data** (a solve on too few is the `:no_model` find or the unrefined refine) and
  take physical data where the old pipelines did (`AbsolutePoseProblem`, `BearingPoseProblem`, `HandEyeProblem`: metres
  stripped at construction, reattached at the solve's exit); the plane problems refuse physical plane points.
- New dependency: CommonSolve (the cache's `solve!`).
- **A `BoundedProblem` over an `EssentialProblem` refines** (was a `MethodError` in the extent check of
  `solve(RefineProblem(BoundedProblem(EssentialProblem(…), rect), θ), LocalOptimization(…))`): an essential matrix maps
  no image region, so its extent gate is the inner problem's consensus (the radial camera's rule), and the local
  optimization is the unbounded one's, bit for bit. A solve's context `p = (; extent)` on an essential problem stays an
  `ArgumentError` (the class takes no extent).
- The relative-pose bundle reads VisualGeometryToolkitCore's `has_nlls_schur()` for the Schur system (its private
  `_BUNDLE_SCHUR` copy of the detection is deleted). Bit-identical.
- The unit-bearing gate of `EssentialProblem` and `RotationProblem` is VisualGeometryToolkitCore's `assert_unit_bearings`
  (this package's copy is deleted). The messages are the same, except that the finite-bearing one no longer ends
  "before building the problem".

## 0.12.2

A patch on VisualGeometryToolkitCore 0.13.0 (`[compat]` VisualGeometryToolkitCore `"0.13"`), which removed the
spherical spline and the dilogarithm and added the artifact store. No code of this package changes.

## 0.12.1

### Fixed
- **`optical_axis` and the exact resample of `fit_camera(SplineLens, …)` run on a CUDA device.** The regression kernel
  of a gauge-K source retracts the axis chart in every row, and the chart's rotation (Rotations' `rotation_between`)
  built its perpendicular vector with a comprehension no GPU compiler takes: the kernel did not compile for CUDA
  (`InvalidIRError`), so a central-generic start could not be computed on the GPU. The rotation is written out
  operation for operation (bit for bit Rotations' on the host, both branches, under duals); a GPU test now runs the
  public calls on the device and compares them with the host's.

### Changed
- On VisualGeometryToolkitCore 0.12.0 (`primal_value` by its public name).

## 0.12.0

A minor (breaking) release on VisualGeometryToolkitCore 0.11.0, whose host LM marks a tolerance stop converged
(`[compat]` VisualGeometryToolkitCore `"0.11"`). Estimation's code paths are unchanged (its docstrings now state Core's rule); what its fits report and return
moves with Core's success rule, so the version moves with it.

### Changed (breaking)

- **A fit on Core's host LM that stops on a tolerance reports `ReturnCode.Success`.** `refine_camera_and_poses`,
  `refine_robot_world_hand_eye`, `refine_camera`, `optical_axis`, the relative-pose bundle and every other fit whose
  record is `lmsolve_chart!`'s now return `(Success, CostDecrease)` or `(Success, IncrementSize)` where 0.11.8 returned
  `(Stalled, …)` at a non-stationary point, at a FINITE step; a step stop at a NaN wall stays no convergence,
  `(Stalled, NonFinite)`. `Stalled` otherwise remains for the rejection cap short of a stationary point.
- **`optical_axis` reads its own validity gate, never the LM's verdict alone.** An axis fit holds when its refine
  stopped on a rule (not a cap or a failure), its regression is stationary at the estimate (on the axis: Core 0.11.0
  reads a tolerance stop converged without that, and a fit can stop there ~12 px off the axis) and its lens does not
  fold inside the region. The order continuation and the whole-order fallback read the same gate (0.11.8's fallback
  read `converged` for a start folding past its refit band), so 0.11.8's guarantee holds under Core 0.11.0: a
  converged but off-axis fit is refitted or refused, never returned. `refine_camera`'s metadata records
  `family.stationary` (Core's `is_stationary(ews, lm, x, stops)` at the estimate).
- **A RANSAC's record** (`worst_retcode` of the search and its refits) reads the new verdict too; the LO refits do
  not read it (the scoring decides), so a RANSAC's model and inliers are unchanged.
- **Migration.** A caller that read `Stalled` from these fits as "short of a minimum" tests the estimate itself (its own
  validity gate, or Core's `is_stationary` on its rows), or tightens the fit's `ftol` / `xtol`.
## 0.11.9

A patch: the exact resample of a SplineLens source (`fit_camera(SplineLens, source, region; …)`) returns a lattice
whose valid domain always holds the region, a region on the source's lattice edge included. It fixes a regression of
0.11.8 that broke the registered RadiometricCamera 0.11.3. VisualGeometryToolkitCore's floor stays 0.10.10.

### Fixed

- **`region ⊆ valid_domain` of the resample always holds.** Core's `axis_gauged` re-expresses the lattice's
  normalized area under the axis's K′ (through K′⁻¹K), and that rounds; so does Core's constructor of the source.
  When the region lay on the source's lattice edge (a source calibrated over the whole sensor and resampled over it),
  `extend_lattice` rightly added no ring, and the result's domain could come back a rounding inside the region:
  0.11.8's axis (its order continuation) left the top edge of a Schöps source over a 640 × 480 sensor 2.8e-14 px
  below the sensor's, and `region ⊆ valid_domain` refused it. The turned lattice's area is now searched, per axis, so
  that its valid domain holds the extended lattice's and, by Core's own `⊆`, the region wherever the region reaches
  past the lattice's edge within the extension's rounding tolerance (1e-9 of a cell, where no ring is added). An edge
  is exact wherever a float lands on it, otherwise rounded OUTWARD to the nearest edge Core's map of the area through
  K′ reaches: one step of that map, fx·eps(x) px, so the domain claims at most that step beyond the data (2.8e-14 px
  here: the map skips the float 0 at that edge). Of the area values giving that edge the outermost is taken, so a
  pixel on the edge back-projects. Core's `⊆` and the gauge K′ are unchanged; the controls and the presence mask are
  kept. The area moves by a few ulps, or by as far as the region reaches past the edge (at most the extension's
  tolerance), so a ray moves by at most that much of its lattice coordinate.
- **RadiometricCamera 0.11.3's exact start works again.** On 0.11.8, `exact_start` of a SplineLens source whose
  resampled support is not exact (a Schöps source calibrated over the whole sensor; a subdivided start of one) threw
  `RegionBeyondSupport` in its coverage check: three items of RadiometricCamera 0.11.3's own grid I/O and lattice
  padding tests fail on the registered Core 0.10.11, IO 0.10.5 and Estimation 0.11.8. 0.11.9 restores it.

## 0.11.8

A patch: `optical_axis` fits the axis order by order (1 → 2 → 3 → 4 radial terms) and keeps the highest order that
converged without folding inside the region. VisualGeometryToolkitCore's floor is 0.10.10.

### Fixed

- **`optical_axis` fits the axis by order continuation.** The axis family is fitted at 1 radial term (its linear fit,
  then the refine), then at 2, 3 and 4 terms, each order's refine from the last order's camera (the higher coefficients
  held at 0, through `fixed`), and the result is the highest order whose refine converged without its lens folding
  inside the region (`metadata.family.fitted_terms`; configs/default.toml `[optical_axis] start_radial_terms = 1`). A
  lower order that does not hold does not stop the continuation: a rectilinear lens turning at its rim folds at 1 and 2
  terms with the axis unmoved, and its 3-term fit finds the axis. The 4-term
  linear start followed a source's profile where it bends at the region's edge and folded there: RadiometricCamera's
  ag10fe start (an 8 mm fisheye's Schöps source, its r(θ) slope falling from 11 to 3 px/° over 85–95°) folded at
  96.385° in a region to 96.359°, and its refine stalled 14.9 px and 1.16° off the axis. The 1-term start folds at
  169.5°; the continuation converges over the whole region, on the axis every start of order 1–3 finds (within
  0.26 px). Stepping one order at a time, not lifting the 1-term fit to 4 terms at once, keeps each refine in the last
  one's basin: a direct lift ends 1.8 px off on a fisheye whose slope collapses at the edge (a new test).
- **The fold refit is the fallback**, run only when no order holds. Its stall is now also read by a validity
  gate, so a refine that reads converged with its lens still folding inside the region is refitted (or refused) as an
  unconverged one is, whatever the LM's termination calls a tolerance stop (`_folds_inside`).

## 0.11.7

A patch: `optical_axis` refits a stall beside the start's fold, not only inside it. VisualGeometryToolkitCore's floor is
0.10.9.

### Fixed

- **`optical_axis`: a start that folds just past the region's widest angle no longer refuses the axis.** A stalled
  refine is refitted inside the fold (as a start folding inside the region is, the same disc, up to four refits) when
  the region reaches past 0.9 of its start's fold — the band the refit leaves out. RadiometricCamera's ag10fe start (the
  8 mm fisheye's Schöps source over the sensor ∩ its measured image circle ∩ his calibrated rectangle) folded at 96.385°
  in a region to 96.359° (0.9 of the fold, 86.75°, inside it), its refine stalled at 0.05°, and
  `fit_camera(SplineLens, …)` threw; it converges at 1.13° (the axis pixel (2137.9, 1439.6), within 1.7 px of the axis
  pixel fitted over 0.8–0.95 of the circle and over the whole circle on the extended lattice). `start_fold` stays the
  start's fold inside the region (`nothing` here); `metadata.region` is the refit's. A fit that converged, and a stall
  from a start folding past the region by more than the band (or not at all), are unchanged.

## 0.11.6

A feature: `fit_camera(SplineLens, …)` resamples a SplineLens source exactly, on Core 0.10.8's lattice operations, over
any region. A SplineLens result's family record gains `extrapolated_fraction` (and, for a SplineLens source, the
resample's record); no other result changes beyond rounding (a kept backward's held-out errors are now taken in the
turned frame).

### Added

- **`refine_camera_and_poses(camera, views::RotationCenterViews, correspondences, residual)`: a residual type.**
  `BearingResidual()` (the default) is the bearing refine as before; `ReprojectionResidual()` runs it, then a second
  stage from its estimate on the exact pixel reprojection error (`_BoardViewResidual` on a rotation-centre view; a
  SplineLens camera projected by inverting its backward spline, its forward dropped, Core's implicit-function
  derivatives). A candidate update that leaves a prediction undefined costs +Inf and is rejected by the LM, never clamped.
  The dots that do not project at the bearing estimate make no row: `without_projection` (metadata and result).
- **A SplineLens source resampled exactly: `fit_camera(SplineLens, source::BoundedCamera, region; lattice_spacing,
  tolerance, forward)`.** With a SplineLens camera source: its lattice extended on its own spacing until every node
  whose support meets `region` exists (Core's `extend_lattice`: the source's nodes bit for bit, the new ones by Core's
  bending-energy continuation and marked), subdivided by the integers `(m_x, m_y)` whose cell is nearest the target
  `lattice_spacing` (px, a number or `(sx, sy)`; near ties toward the target's cell aspect, square for one number; `nothing`, the source's own spacing:
  1 × 1) by Core's exact knot insertion (`subdivide_lattice`), then turned onto the source's optical axis
  (`optical_axis`, Core's `axis_gauged`), then the forward per `forward`. Inside the source's domain the result is the
  source's function to rounding (≤ 1e-9 rad). `region` may exceed the source's valid domain (no `RegionBeyondSupport`
  for a SplineLens source); the result's `valid_domain` holds it. The family record states the resample: `subdivision`,
  `lattice_spacing` (the resulting cell, px), `extension_offset`, `extrapolated` (the resulting lattice's marked nodes),
  `extrapolated_fraction` and `folds` (Core's `folded_pixels` report over the region, as given: reported only, the
  retcode and the result unchanged by it). A parametric source takes no `lattice_spacing` (an `ArgumentError`): its
  lattice is fitted, `grid_size` or the spacing search, as before.
- **`extrapolated_fraction`** in the SplineLens target's family record. A fitted lattice: the share of the image's area
  where the fit has no source ray (outside the region, or where the source images none), held by the penalty alone. A
  resampled SplineLens source: the share of the region's pixels where the source images no ray (0 inside its domain).
  With the held-out direction error against the source (`max_px`, `max_px_edge`, `rms`), it states the result's
  fidelity to its source.

### Fixed

- **The SplineLens and non-central fits' held-out error is the direct angle.** `max_px`, `max_px_edge`, `rms` (and the
  tolerance they meet) are `f·angle` to the source's ray where the source images one, `f` the lattice K's focal length,
  no longer a pixel mapping through the source's back-projection Jacobian, whose pseudo-inverse blew up where the source's
  ray field degenerates (a Schöps source's domain edge reported 2.6·10⁵ px for a 17 px angle). `n_held_out_dropped` is 0:
  no held-out pixel is dropped for its Jacobian. The spacing search stops where `f·angle` meets the tolerance: a coarser
  lattice than before past ~60° off axis.
- **`optical_axis` never silently returns a 0° axis.** A linear start that folds before the region's widest angle
  (`metadata.family.start_fold`, radians; `nothing` when it does not fold) is refitted, when its refine did not converge,
  over the region inside the fold (up to four refits, each inside the last; `metadata.region` the region used): the Sigma
  14 mm f/4 Schöps source (folding at 55.8° in a region to 61.9°) stalled at 0°, it converges at 0.39°. An axis fit that
  does not converge is an `ArgumentError`.

### Known

- No suite test reaches `optical_axis`'s refusal: no synthetic source was found whose every refit fails.
- The exact resample bounds neither the extension nor the subdivision beyond a factor of 2^20 per axis: a region far
  past the image, or a very fine `lattice_spacing`, builds a lattice as large as asked. A region in which the source
  images fewer than 16 quadrature points is refused by the fidelity quadrature ("the source images too few points").
- `extrapolated_fraction` is a share of the image's area for a fitted lattice and of the region's pixels for a
  resampled SplineLens source (both: where the result has no source ray).
- The non-central fit's line offset is reported, not bounded: the direction tolerance does not bound it (an offset
  tolerance for the spacing search is a follow-up).

### Changed

- **A `grid_size` with a SplineLens source is an `ArgumentError` naming `lattice_spacing`.** A SplineLens source is
  resampled exactly, and its lattice has `m (n − 3) + 3` nodes per axis, which no given count chooses: give the target
  cell, `lattice_spacing`. (0.11.5 refused a `grid_size` here too, the source's backward being kept; a branch draft of
  0.11.6 accepted one and refitted by least squares, and is superseded.) A caller that gave a `grid_size` with a
  SplineLens source gives `lattice_spacing` instead.
- **A region past a SplineLens source's valid domain is accepted** (0.11.5: a `RegionBeyondSupport`): the source's
  lattice is extended over it, the new nodes marked. A `support` the caller states is still checked (a re-gridded
  camera's calibration: its lattice is never extended past it); `support` now defaults to `nothing`, meaning the
  source's `valid_domain` for every other source. A parametric source's region is checked as before.
- Core compat floor `"0.10.8"` (package, test and docs environments; `extend_lattice`, `subdivide_lattice`,
  `folded_pixels`, `lattice_spacing`).
- The SplineLens target turns a gauge-`K` source onto its axis before its backward is kept or fitted (it turned the
  kept backward after): the same camera, rotation and metadata for every source it accepted before.

## 0.11.5

A patch: the posterior's non-finite rule is VisualGeometryToolkitCore's. No API change; this package's code changes no
result. The floor brings Core 0.10.6's own NaN fixes with it: a `fit_*` seed outside the LO's seeding (`fit_residual_mixture`,
`fit_division_camera`'s median-seeded posterior) that held a NaN residual now weighs it 0 (the median skips it) rather
than turning NaN.

### Changed

- **Core compat floor `"0.10.6"`** (package, test and docs environments): Core 0.10.6's mixture E-step
  (`_posterior_pair`, every `soft_posterior_weights!`, `seed_posterior!` and `update_weights!(pws, n)`) gives a datum
  whose squared residual is `Inf` or `NaN` robust weight and inlier posterior 0.
- **The duplicate `_zero_nonfinite_weights!` (0.11.2) is removed.** Its two sites, the LO's posterior seeding
  (`consensus_posterior`, after `seed_posterior!`) and `PosteriorLikelihood`'s E-step (after Core's `update_weights!`),
  rewrote to 0.0 exactly the entries Core 0.10.6 now writes as 0.0: the same weights, from one rule. The non-posterior
  policies keep their own guards, which Core's kernel does not reach: `LossPlainWeights` (every `Irls{K}`: a
  non-finite residual weighs 0 and is no inlier), the Triggs LO's 0/1 weights (`_triggs_weights!`) and the chart
  refit's zero-weight rows.

## 0.11.4

A patch: a zero-weight row is exactly 0, in the one chart refit. No API change.

### Fixed

- **A datum at weight 0 can no longer stop a chart refit.** Every chart LM of a RANSAC problem's model — the local
  optimization's `refine!`, a `refine_*`'s least squares, the Triggs local optimization and a `refine_*`'s Triggs —
  runs `_chart_refit`, whose rows are `√wᵢ·eᵢ`. A datum at weight 0 whose own residual is `Inf` or `NaN` in Float64
  (a NaN point of an ellipse, a NaN motion of a hand-eye set) gave `0·Inf = NaN`: the LM started at a NaN cost and the
  refit handed back its seed, or nothing. Every chart refit now runs on a state whose rows and Jacobian rows at a zero
  `√w` are exactly 0, whatever the problem's row is (one state type per workspace, so Core's kept LM run is never
  rebuilt); a row at a nonzero `√w` is the problem's own, bit for bit, and a refit with no zero `√w` overwrites
  nothing. PnP's own zero weights (a point out of the camera's reach at the anchor) go through it. The PnP and bearing
  pose rows were already finite for every input those problems accept: there the rule changes no result.

## 0.11.3

A patch: 0.11.2's two weight rules for the robustified chart LM, `Triggs{K}`. No API change.

### Fixed

- **The Triggs local optimization weighs a datum with a non-finite residual 0, under every shape.** It ran its one
  chart LM over every datum at unit weight, so an out-of-reach point (a residual beyond the storage range) made the
  LM's cost infinite at its start and the local optimization handed back its seed. A datum whose residual at the
  hypothesis (`residuals(buf)` on entry) is not finite now weighs 0 for that LM (the weights are fixed at the
  hypothesis for the one solve); the inliers stay the loop's re-score's, which counts no such datum. A zero weight
  gives a zero row wherever the problem's row is finite (a Sampson row's degenerate element is a zero row already, a
  residual beyond the Float32 storage range is finite in the Float64 row); a row non-finite in Float64 stays so at
  weight 0 (`0·Inf`), as in every chart refit.
- **`Triggs{GaussianShape}` refits the scorer's consensus set only**, as `Irls{GaussianShape}` does since 0.11.2:
  the consensus set of the score the local optimization starts from (`consensus_mask!`, after `check_fresh`) at unit
  weight, every other datum 0. It fitted every datum, outliers included. No new threshold.
- With neither rule excluding a datum the LM runs at unit weight on every row, as before: the robust shapes are
  unchanged on finite data. A `refine_*`'s Triggs (`optimization_strategy`) is unchanged.

## 0.11.2

A patch: the local optimization's two weight rules. Nothing breaks; the one addition is `LossPlainWeights`'s optional consensus set.

### Fixed

- **A non-finite residual weighs 0 in every local-optimization weight policy.** `Irls{GaussianShape}` weighed every
  datum 1, so one datum with an infinite residual (an out-of-reach point, an MSAC dustbin, an infinite Sampson
  distance) made the cost Σwᵢrᵢ² infinite at the seed and at every refit; `Inf < Inf` is false, so the local
  optimization never accepted a refit and returned its seed (`NoImprovement`), or its refit was handed the point at
  full weight and failed. `LossPlainWeights` (every `Irls{K}`), `PosteriorLikelihood`'s E-step and the posterior
  seeding of the local optimization (`consensus_posterior`) now give a datum whose squared residual is `Inf` or `NaN`
  weight 0 (robust weight and inlier posterior), and `is_inlier` calls it no inlier. (The `fit_*` seeds built
  outside `consensus_posterior`, and a residual that turns `NaN` between a posterior E-step and its scale update,
  still read Core's E-step as it stands: there the guard belongs to VisualGeometryToolkitCore's mixture kernel.) The robust shapes already weighed an infinite residual
  0; for them only a `NaN` residual changes (its weight was `NaN`).
- **`Irls{GaussianShape}` refits the scorer's consensus set only** (LO-RANSAC's least squares on the inliers): the
  consensus set of the score the local optimization starts from (`consensus_mask!`, the first `inlier_count` of the
  scorer's `consensus_order`) at unit weight, every other datum 0. It fitted every datum, outliers included, at
  unit weight. No new threshold: the set is the scorer's own decision. `LossPlainWeights(rws, n, loss, consensus)`
  carries the set (the 3-argument form, `consensus = nothing`, weighs every datum as before). The robust shapes are
  unchanged beyond the non-finite rule. `refine_absolute_pose` on bearings (`[pipelines.bearing_pose]`,
  `Irls{GaussianShape}`) is unchanged at its default scorer, whose threshold admits every correspondence; under a
  caller's tighter `scoring` it now refits that scorer's inliers.

## 0.11.1

A patch: one shared test fixture and one shared bench binding (the owner's no-duplication ruling), no API change.

### Added

- **`fundmat_scene(rng; n_inliers = 100, n_outliers = 30, σ = 0.5)`, THE two-camera fundamental-matrix scene**, in
  `synthetic_scenes().EpipolarScenes` (the shared synthetic scenes, built on its `stereo_pixel_pairs`): two pinhole
  cameras of different intrinsics, view 2 at `RotY(0.15)`, `(1, 0.2, 0.1)`, the pixel pairs (`source`, `target`,
  inliers first), the true `F` and the inlier count. `n_outliers = 0, σ = 0` is the exact scene. The local copy in
  this package's `test/ransac_fundmat_tests.jl` (`make_fundmat_data`, `make_exact_fundmat_data`) is deleted, its draws
  unchanged (the same RNG stream, in the same order); LocalOptimizationDoneRight's copy goes the same way.
- **`lo_call_set_arm(make_lo, problems, scorings, workspaces, pairs, reps)`** in `test/lo_timing/call_set.jl` (the call
  set's file, which LocalOptimizationDoneRight's bench includes from `pkgdir(VisualGeometryToolkitEstimation)`): THE
  binding of an LO strategy's timed arm, `locally_optimize` of each pair's problem from each recorded seed with that
  pair's scoring and workspace, through `call_set_arm`. This package's `lo_timing/bench.jl` uses it (its `lo_call` and
  `lo_arm` deleted); LocalOptimizationDoneRight's two identical definitions go the same way.

### Fixed

- **The LO timing bench runs again** (`test/lo_timing/bench.jl`, the opt-in timing gate's): it read the essential
  class's MSAC threshold as `[pipelines.essential] threshold`, a key 0.10 moved into the class's `scoring` table; it now
  reads `scoring.threshold` (the same 1 px).

## 0.11.0 (unreleased)

The breaking wave 10, on VisualGeometryToolkitCore 0.10.

### Breaking

- **`LiftableProblem` is retired, with no alias**: it was a second name for `MinimalSolveProblem`, the problem family a
  lifted local optimizer's `locally_optimize!` methods dispatch on. Write `MinimalSolveProblem`. Core's `check_naming`
  refuses the old name (RETIRED_NAMES).
- **The terminology ruling (2026-11-13): correspondence, observation, detection.** Every name built on the retired
  pairing abbreviation follows Core 0.10's rename: `AbstractCspondProblem` is `AbstractCorrespondenceProblem`, the
  problems take Core's `Correspondence`/`Correspondences`/`correspondences`, the file `problems/cspond.jl` is
  `problems/correspondence.jl`. The problems' noise hook and constraint Jacobian are Core's renamed contract
  generics, `observation_covariance(problem, i)` and `observation_gradient_jacobian`. A homography problem's K⁻¹-style
  maps are its observation maps, and the observation-noise rule (Core's `conventions/observation-noise.md`) is the
  measurement-noise rule renamed; no number moves.
- **A held SplineLens camera's `refine_camera_and_poses` returns the camera AS GIVEN** (the review of wave 10, E2):
  its controls are no variable, so there is no gauge to fix. The route no longer fits the optical axis first
  (`optical_axis`, a Fisheye624 fit and an LM, whose retcode it dropped), no longer turns the camera and the poses
  onto that axis (the poses come back in the camera's own frame), and no longer drops and refits the forward spline
  (a forward the camera holds is kept). A bare SplineLens `CameraModel` is accepted (no bound is needed). The
  keywords `refit_forward` and `forward_tolerance` are retired, refused by name (`ArgumentError`: nothing is
  refitted; give a camera its forward with `fit_forward_spline`), and `configs/default.toml`'s
  `[refine_camera_and_poses] forward_tolerance` key is deleted. The result's `spline` record is
  `(; n_dropped_window, n_dropped_unprojected)`: `forward`, `forward_max_px`, `axis_rotation` and
  `symmetry_residual` are gone.
- **The held SplineLens route takes the bundle's strategy** (E3, E4): it solves through the bundle's one held-camera
  path (`_refine_bundle`, with `_spline_problem` as its filter), so `optimization_strategy`, `scale` and `width` are
  read by the bundle's one reader. A robust strategy (`Triggs{K}`) is no longer refused, and the route's own default
  `optimization_strategy = nothing` is gone: the default is the bundle's, `Triggs{WelschShape}()`, which needs a
  `scale` or a `width` — give `optimization_strategy = nothing` for least squares.
- **`image_size` is deleted** (E5): it was an alias of Core's `extent(::BoundedCamera)` (a `Size2{Int}`). The spline
  fits read `extent`; a source that is not a `BoundedCamera` keeps its refusal. It is removed from `public` and from
  `CONTRACT_GENERICS` (no downstream method extended it).
- **`check_penalty_weight`'s keyword `allow_nothing` is retired** (E18; no caller since 0.10.0), refused by name. No
  penalty is `β = 0`.
- **The retired spellings of `fixed`** (`free`, `fix`, `fixed_params`, `hold`) are refused by Core's one refusal,
  `refuse_retired_keyword` (E13): the message is now Core's, "the keyword `free` is retired: give `fixed`".
- **`fit_residual_mixture` refuses a `stop` other than `NoImprovementStop`** (E22): its model is held, so a
  `ParameterChangeStop` (TOML `parameter_change`) would stop the EM at iteration 1 with the nuisance unconverged; it
  raised a `MethodError` (`parameter_vector` of the distances) instead. The `KeepModel` + `ParameterChangeStop`
  `stopping_criterion` method is deleted.
- **`optical_axis` fits 4 radial terms (θ³…θ⁹), not Fisheye624's 6** (the owner's ruling of 2026-11-13, from the wave-10
  order study): the smallest order whose principal point lies within ½σ of
  6 terms' on every converging RC camera, its cond(J) 47–160× lower. The order is configurable,
  `configs/default.toml [optical_axis] radial_terms` (read once). A camera fitted by `optical_axis`, and so the gauge
  `fit_camera(SplineLens, …)` takes for a SplineLens source, changes: its radial coefficients (four), and its focal by
  up to ~1e-5 relative (GRID's whole-image fit: 299.99977 → 300.00290 px); its principal point and axis by ≤ 1e-6 px
- **A camera fit over a region beyond its source's calibrated support is refused** (the owner's ruling of 2026-11-13):
  `optical_axis`, `approximate_camera`, `refine_camera`, `fit_camera` (every form) and `pspline_grid` call Core's
  `check_region_support` once at entry and throw its typed `RegionBeyondSupport`, never a warning. The support is the
  new keyword `support`, the source's `valid_domain` by default, or the calibration a re-gridded camera came from
  (RadiometricCamera's siemens start camera: refused over its whole sensor, extrapolated to 179.8°, fitted over its
  Schöps support). `optical_axis(camera, region)` takes a region (`region ∩ imaged_region(camera)`), and `fit_camera`
  / `refine_camera` of a bounded source fit over `region ∩ imaged_region(source)`, as `approximate_camera` does (the
- **Every LM runs through Core's one adapter** (the owner's "NO DUPLICATIONS" ruling, 2026-11-13): the chart refits
  (`_chart_refit`: the LO's `refine!`, a refine's least squares and its Triggs), `refine_camera`'s lens regression,
  the camera-and-poses bundles (`_solve_bundle`: every `refine_camera_and_poses` form, `refine_robot_world_hand_eye`)
  and the relative-pose bundle (`refine_relative_pose`, `RelposeBundleProblem`'s refit) call `lmsolve_chart!` with
  Core's `LmStops` (a bundle as an `LmProblem`, the relpose bundle's kept across refits). Their termination record is
  Core's ONE success rule: `ReturnCode.Success` only where the stationarity postcondition holds at the returned point,
  at every stop that is not a failure or a cap — the cost-decrease stop included (until 0.10 a bundle's cost-decrease
  stop was Success unchecked) — the robust bundles' postcondition √ρ′-weighted. A singular system in a bundle is
  `(Failure, NonFinite)` (the relpose bundle: no solution); any other exception propagates.
- **`[chart_lm]` and `[relpose_bundle] stationarity_tol` are retired** from `configs/default.toml`: the chart LMs' stop
  settings and every LM's stall tolerance are Core's `[lm]` (the same values: 1000, 1e-10, 1e-10, 0.05). The private
  `_CHART_LM_*` constants, `_bundle_retcode`, `_bundle_jacobian` and the bundles' stationarity-row copies are deleted.
  `_refine_relative_pose` returns `(; R, t, sol)` (`sol`: Core's `(; code, rule, iterations, cost)`; its `retcode` and
  `stationarity_tol` keywords are gone — the record is always computed).
- **The posterior IRLS's stop rules are methods of Core's `stop_rule(criterion, method)`** (Core 0.10's contract
  generic): `StopWhenParameterChangeLess` → `ParameterChange`, `StopWhenNoImprovement` → `NoImprovement`
  (`CostDecrease` under a held model); `block_coordinate_result` takes the fired rule as its new trailing argument.

### Fixed

- **`device` reaches a SplineLens source's ray sampling** (E6), the expensive step: `refine_camera`, the linear
  `fit_camera(L, source, region; device)` (a new keyword), `approximate_camera` (now to both stages) and
  `optical_axis(camera; device)` (a new keyword; `fit_camera(SplineLens, …)` hands it its `device`) back-project on the
  caller's backend; before, they used `default_device()` whatever the caller gave.
- **`fit_forward_spline` names a bounded `NoncentralSplineModel`** in its refusal (E16; it raised a `MethodError`).
- **A robust `fit_robot_world_hand_eye` with no degrees of freedom left** (E23: `6Σw ≤ N`, a redescending loss
  zeroing most rows) records `dof = 0`, `s2 = NaN` and an unbounded covariance; it recorded a negative dof and a
  covariance scaled by `RSS/eps` ≈ 1e15.

### Internal

- `_adaptive_trials`, a test-only wrapper of `first(_adaptive_count(…))`, is deleted (E18).
- `pixel_whitening_defect` and `BearingPoseProblem`'s whitening share one test, which forms `BᵀM` once (E19).
- ONE chart refit, `_chart_refit` (the LO's `refine!`, a refine's least squares and its Triggs LM): the three
  chart-LM prologues folded.
- `refine_camera`'s lens regression reduces through Core's `reduce_normal_equations` / `reduce_cost` (launch and
  reduce); its own unpack and launch pair deleted (the 0.10.2 patch line, ported; the same bits).

## 0.10.3 (unreleased)

A patch, on VisualGeometryToolkitCore 0.9.7 (`[compat]` VisualGeometryToolkitCore "0.9.7"). No API change, no result
changes.

- **Internal: `refine_camera`'s lens regression reduces through Core's launch-and-reduce**
  (`reduce_normal_equations(row!, …)`, `reduce_cost(row!, …)`), its own launch-then-reduce pair deleted; the same bits
  (tested against 0.10.2's two calls).

## 0.10.2 (unreleased)

A patch, on VisualGeometryToolkitCore 0.9.6 (`[compat]` VisualGeometryToolkitCore "0.9.6"). No API change; no result
changes.

- **Internal: `refine_camera`'s lens regression reduces its partial sums through Core's `reduce_normal_equations` and
  `reduce_cost`** (VisualGeometryToolkitCore 0.9.6), the one copy of that unpack; its hand-written copy is deleted. The
  same bits (tested against the deleted unpack).
- Core 0.9.6's `axis_gauged` fix (a posed `BoundedCamera` now turns its pose) changes nothing here: `fit_camera(SplineLens, …)`
  and the SplineLens `refine_camera_and_poses` gauge unposed cameras only, which come back identical.

## 0.10.1 (unreleased)

A patch, on VisualGeometryToolkitCore 0.9.5 (`[compat]` VisualGeometryToolkitCore "0.9.5"). Additive; no result changes.

- **Julia 1.13** (the owner's ruling of 2026-11-13: the whole stack requires 1.13): `[compat] julia = "1.13"` in the
  package and in every environment of its workspace; CI runs 1.13 only.
- **Every `[compat]` floor raised to the gated resolution** (the owner's ruling of 2026-11-13): a stack dependency at
  its registry latest or its in-wave version, a third-party one at the version the release gate resolved (a floor
  only, the semver upper bound kept); the monorepo's Downgrade workflow is deleted.
- **Internal: the private `_camera_poses_result`, a forward to `FitResult`, is deleted** (the owner's no-shim order); the
  `refine_camera_and_poses` entries build their `FitResult` directly.
- **New: `held_parameters(camera)`, public** — the `fixed` that holds every parameter of a camera in a refine: a
  parametric camera's `parameter_names`, a SplineLens camera's `(:controls,)`. It is the rotation-centre refine's
  held-camera rule, until now private (`_held_camera_parameters`, which also applied it to the keywords; that part is
  the private `_free_camera_parameters` now, reading it). A refine of `RotationCenterViews` takes
  `fixed = held_parameters(camera)`. A keyword value `fixed = :all` was considered and not taken: every `fixed` of the
  stack's refines is a tuple of parameter names, and one value of another type would need its own branch in each.
- **New: `pixel_whitening_defect(f, M) -> Union{Nothing, Symbol}`, public** — why a back-projection Jacobian cannot
  whiten a bearing residual into pixels (`:nonfinite`, `:not_tangent`, `:singular`), or `nothing`. It is
  `BearingPoseProblem`'s test of its `M` column, until now private (`_whitening_defect(f, B, M)`: the tangent basis is
  now formed inside), and the rotation-centre refine's test of a dot.
- **`fit_camera` reads Core's `farthest_radius`** for the region's exit radius on each azimuth, in place of its private
  `_exit_radii` (deleted). The bisection is the same; its bracket is the region's farthest box corner in pixels, so an
  exit radius may differ from 0.10.0's in its last bit.

## 0.10.0 (2026-11-13)

Breaking (the owner's ruling, 2026-11-13): **a SplineLens camera is refined only by back-projection, or held.**

### Breaking

- **The image-space refine of a free SplineLens camera's controls is retired.** `refine_camera_and_poses` on a
  SplineLens camera takes `fixed = (:controls,)` only: the camera held through its whole `project`, the poses
  refined. The call that refined the controls — the default `fixed = ()` — is an `ArgumentError` naming the retired
  route ("a SplineLens camera is refined only by back-projection, or held"), raised before the entry's optical-axis
  fit; so is a `penalty` (that route's smoothness weight, in any form). Fit a SplineLens camera's backward on
  back-projected rays instead (`fit_camera(SplineLens, …)`, `pspline_grid`).
- **`CameraPosesRefineMetadata.spline` of a SplineLens camera** keeps `n_dropped_window`, `n_dropped_unprojected`,
  `forward`, `forward_max_px`, `axis_rotation` and `symmetry_residual`; the retired route's `β`, `λ`, `gcv`,
  `gcv_at_bound`, `effective_dof`, `n_nodes_unrefined`, `rounds`, `windows_settled`, `cost_start`,
  `refined_axis_offset` and `refined_symmetry_residual` are gone. `free` is `()`.

### Changed

- The held SplineLens route solves with the bundle's one solve (`_solve_bundle`, the parametric and rotation-centre
  routes' own) and records its termination the same way; `refit_forward` and `forward_tolerance` are unchanged (the
  entry's turn of the frame leaves a given forward stale: refitted by `fit_forward_spline`, or dropped).
- Deleted with the route: its window blocks (`_SplineReprojection`), patch charts, third-difference blocks, GCV search,
  window-rebuild rounds and stages. `gcv_curve`, `gcv_select`, `gcv_score` and `check_penalty_weight` stay public
  (RadiometricCamera's linear solves call them).
- The rotation-centre bearing block's NLLSsolver methods take its own variable vector only (a JET precision fix; no
  behaviour change).

## 0.9.2 (2026-11-13)

Additive patch (`[compat]` VisualGeometryToolkitCore "0.9.2", unchanged): one fix and one public name.

- **Fixed: a held SplineLens camera is projected whole** (`fixed = (:controls,)`, and the poses-alone first stage of
  every free SplineLens refine). Its rows were each correspondence's 4 × 4 window at the guess, extrapolated when a pose
  moved the point to another cell and never rebuilt, so the poses came back optimal for those windows rather than for
  the camera (on the 3-view fixture 1.4e-3 px off the camera's own rows, the poses 3.6e-7 off the exact truth; now 2e-13
  px and 1e-15). Each row is now the parametric route's block, the whole camera a constant through `project`: no window,
  no node column, no rounds.
- **New: `fit_forward_spline(camera::BoundedCamera; tolerance, region, device)`**, public (not exported): give a
  SplineLens camera its forward spline with its backward, K and frame kept (`fit_camera(SplineLens, …)` turns a gauge-K
  camera onto its optical axis first). The stack's one forward fit, the one `fit_camera(…; forward = true)` and the
  refine's forward refit run. With a forward, `project` evaluates the spline: no projection solve, no cold start.
  `refine_camera_and_poses`' docstring names it as the refit (it named `fit_camera(SplineLens, …)`).

## 0.9.1 (2026-11-12)

Additive patch, on VisualGeometryToolkitCore 0.9.2 (its public `normalized_point`): `[compat]` VisualGeometryToolkitCore = "0.9.2".

- **`image_size(camera::BoundedCamera)`, public** (was `_image_size`): a bounded camera's image in whole pixels
  (`Size2{Int}` of its extent), the image a spline target's lattice covers; any other source an `ArgumentError`. A
  declared extension point (`CONTRACT_GENERICS`): RadiometricCamera adds its bounded lens type's method.
- The spline fits read a pixel's lattice point through Core's public `normalized_point` (was its private
  `Cameras._normalized_point`); values unchanged.
- **Tests hardened for Julia 1.12** (CI runs 1.12.7): the rotation-centre refine's noisy and clean sets draw from a
  `StableRNG` in sorted view order (were `Xoshiro` and `randn` over a `Dict`'s order, both of which change with the
  Julia version). Their references are re-measured on the new draws: the old pixel residual's estimates at 125d80dc
  (the bearing residual still agrees to 0.09 mm robust, 2.7 mm least squares), and the robust error bounds at this
  draw's errors with the same 1.6× margin (9 mm, so 1.4e-2; over 20 draws the robust error spreads 0.5–12 mm). The P3P
  LM refit's agreement with NLLSsolver's own layout is gated at 1e-8 (was 1e-9, missed by ~6e-10 on some runners).

## 0.9.0 (2026-11-12)

On VisualGeometryToolkitCore 0.9 (the central grid camera folded into `CameraModel` as a `SplineLens`; the
non-central one is a `NoncentralSplineModel`).

- **Changed: `refine_robot_world_hand_eye` runs the camera-and-poses bundle's one solve at its LM settings** (the owner's
  ruling, 2026-11-12). Its private LM — λ·I damping, `ftol = xtol = 1e-15`, and the `[refine_robot_world_hand_eye]`
  `ftol` (eps) of its stall postcondition — is deleted; it runs `_solve_bundle` at `[refine_camera_and_poses]`'s
  `max_iter`, `ftol` and `xtol` (1e-12) with Marquardt's DᵀD damping. `[refine_robot_world_hand_eye]` keeps only its
  strategy (`max_iter` and `ftol` removed). Numbers move at the LM's tolerance: on the test scenes (σ = 0.5 px) the
  calibration moves at most 5.2e-9 in its chart, the rms in the 10th digit, exact data stays exact (≤ 1.1e-15), and
  the LM takes fewer iterations (L2 9 → 6, Triggs 12 → 8 on one scene).

- **New: `irls_termination`** (public, was the internal `_irls_record`): the termination record of a reweighted fit's
  run, the one rule every IRLS fit records through.
- **`with_extent(problem, extent)`, public** (was `_with_extent`): a `find_*`'s `extent` keyword applied to a problem
  (`BoundedProblem(problem, extent)`, or the problem itself for `nothing`), for a caller's own `locally_optimize`.
- **`RetiredKeyword` and `refuse_retired_keyword` are VisualGeometryToolkitCore's** (the private `_RetiredKeyword` and
  `_refuse_retired_keyword` deleted); the strategy constant is Core's `efficiency_constant(lo, d)` and the estimate
  mapping Core's `map_estimate`.
- **Moved numbers:** `uncertain_rotation`'s covariance (and so `fit_rotation_averaging` over such edges) is read into the
  so(3) chart by Core's `transform_covariance` (`J⁺·Σ·J⁺ᵀ`, an SVD pseudo-inverse) instead of `Jᵀ·Σ·J/4`: last-ulp
  changes. `refine_camera_and_poses`' and the rotation-centre refine's `residual_norms` are Core's `point_norms!`
  (`√(x² + y²)`) instead of `hypot`: last-ulp changes, recorded metadata only.
- **`CountedLO` records each call:** beside its `calls[]` and `iterations[]` counters (unchanged), the field
  `call_records` holds one `(; iterations, retcode, stop_rule)` per `locally_optimize!` call (appended under a lock, so a
  threaded sweep loses none), for a consumer that reports each LO call's termination rather than the totals. It
  replaces a consumer-side `locally_optimize!` method on `CountedLO` that kept the same per-call record (RadiometricCamera's
  chrome index grid).
- **Refusal messages:** a refine's least-squares refusal names its class (`refine (<class>): …`), `refine_camera`'s is
  `bundle_loss`'s ("plain least squares … reads no scale"), and a TLS refusal names the strategy type, since one reader
  (`bundle_loss`) refuses for all of them. A caller matching the old text adapts.
- **Breaking: VisualGeometryToolkitCore's `chisq_median` is retired**; SIMFIT++'s naive variance (`unbiased_median_variance`)
  divides by Distributions' `quantile(Chisq(dg), 0.5)`, bit-identical (the same call).
- **Fixed: a robust refine's weights are normalized to a maximum of 1** (VisualGeometryToolkitCore's `IrlsWeights`
  contract). Every `refine_*` and both bundles (`refine_camera_and_poses`, `refine_robot_world_hand_eye`) under `Irls`
  or `Triggs` reported `ρ′(r²)`, which reaches 2 under `SmoothTLSShape` (its `ρ′(0)`); they now report
  (under `Triggs`: an `Irls` refine is refused, below) the fits' one rule `ρ′(r²)/ρ′(0)` (the reweighted fits' `_irls_weight`, not a second copy), a weight below `eps` an exact 0 as
  before. Every other shape has `ρ′(0) = 1` and is bit-identical. Under `SmoothTLSShape` the weights halve, the support's
  `eps` cut moves to `ρ′ < 2eps`, and what reads the weights follows: the bundles' √weight-scaled stationarity rows,
  and `refine_robot_world_hand_eye`'s weighted dof `2Σw − N`, s² and covariance, which counted every inlier twice
  under SmoothTLS (its covariance moves by the factor `(4Σw − N)/(2Σw − N)`, Σw the new weights' sum: ≈ 1 for many
  inliers).

- **Fixed: plain least squares on a pinhole PnP minimises pixels** (`refine_absolute_pose(…; optimization_strategy =
  nothing)`). Its chart LM descended the refit's calibrated-plane rows, while `Triggs` (since its fix above) and the
  docstring use the pixel reprojection residual; on a pinhole with `fx ≠ fy` the two weigh the axes differently and
  L2's minimum was not the pixels'. L2 now runs on the rows Triggs robustifies (`_triggs_state`), so L2 and `Triggs` at an
  unbounded width agree. Numbers move for L2 PnP on an anisotropic pinhole only (for `fx = fy` the two costs differ by
  a constant factor: the same minimum, last-ulp changes); every other refine class is bit-identical. Measured on the
  anisotropic test pinhole: the rotation moves by about 9e-4 and the pixel rms falls from 1.997 to 1.981 px.

- **Changed: three weighted Kabsch copies are VisualGeometryToolkitCore's `kabsch` with a `weights` column**
  (`fit_rotation`, `fit_rigid_alignment`, `fit_robot_world_hand_eye`'s robust seed). The private copies scaled the
  pairs, `Σ b(wa)ᵀ`; Core sums `Σ w(baᵀ)`, so the robust fits' estimates move in the last ulps; least-squares
  estimates are unchanged.

- **Changed: the SplineLens fit's record of its stages is Core's `worst_retcode`** (`fit_camera(SplineLens, …)` and
  `refine_camera_and_poses`' forward refit; the private `_spline_record` is deleted). An earlier stage's failure is no
  longer replaced by a later, less severe one (a capped backward search followed by a Stalled gauge was `Stalled`, now
  `(MaxIters, IterationCap)`), and on a tie the later stage's rule is kept, as `worst_retcode` states.
- **`default_student_t_uniform_scoring(P, outlier_halfwidth)`, public**: the Student-t + uniform scorer of record at a
  half-width, its priors the defaults table's (hoisted from BlobBoards' `_scoring` and CaliBlobs' copy);
  `fit_division_camera`'s refusal of `outlier_halfwidth` names it.

- **The threshold-scorer TOML table is every `AbstractThresholdScoring`'s**: `scoring_from_toml` builds any threshold
  family as `T(problem; threshold)`, and `config_dict(scoring; tags = SCORING_TAGS)` writes its tag from the registry it
  is given (a downstream merge for a downstream family), so a package's loss-width families need no reader or writer.

- **`rotation_center_pose(R, center, offset)`, public** (the rotation-centre view's pose `(R, offset − R·center)`, the
  private `_rotation_center_pose` renamed: its chart argument is now the rotation, `model(chart)` at the block), so a
  caller builds a view's pose from a result's `RotationCenterViews` instead of copying it.
- **`pooled_noise_scale(scales, dofs)`**: the pool from the recorded numbers (each result's scale and degrees of
  freedom), the one pooling body; `pooled_noise_scale(results)` is it on `noise_scale(rᵢ)` (`NaN` for `ScaleNone`)
  and `rᵢ.dof`, bit-identical.
- **Breaking (Changed): ONE fixed-scale robust refine path — `Triggs{Shape}`, one robustified NLLSsolver LM — and an
  `Irls{Shape}` refine is refused** (dup-audit item 6, the owner's ruling, 2026-11-12). The three reweighting loops a
  refine ran with `optimization_strategy = Irls{K}` are deleted — the camera-and-poses bundle's (`_solve_bundle`: it
  stopped on a relative robust-cost decrease `≤ ftol`), `refine_robot_world_hand_eye`'s (on `!(cost < prev)`) and every
  RANSAC-class `refine_*`'s (`_irls_cycles`: on `cost′ < cost`, keeping the better model, its Symbol stop mapped through
  `retcode_from_symbol`). Each kept its result and stopped by its own rule; now every robust refine is the strategy's
  ONE robustified LM at the caller's frozen scale or width (Core's `loss_robustifier`), its termination record
  NLLSsolver's bits through Core's `nlls_termination` (a `StopRule`). `refine_homography`, `refine_fundmat`,
  `refine_essential`, `refine_rotation`, `refine_circle`, `refine_ellipse`, `refine_absolute_pose` (both forms),
  `refine_radial_homography`, `refine_radial_camera`, `refine_hand_eye`, `refine_camera_and_poses` (every
  parametrization) and `refine_robot_world_hand_eye` given an `Irls{K}` (and `bundle_loss`, so a downstream bundle on it)
  throw an `ArgumentError` naming `Triggs{K}` — the same loss at the same efficiency constant; the `(MaxIters,
  IterationCap)` record of an Irls run capped at its cycles is gone (the LM's own `max_iter` cap still records it).
  Defaults (`Triggs{Welsch}`) and least squares are bit-identical. Moving numbers, Irls → Triggs of the same loss and
  width on the existing test fixtures: the estimates agree to the LM's tolerance — the parametric bundle's camera within
  3.1e-6 px (rms 0.97964947 → 0.97964944), the rotation-centre bundle's centre within 6.1e-8 m, the robot-world bundle's
  poses within 3.5e-10, `refine_circle` within 7.9e-7 px (Welsch) and 3.2e-10 px (TLS), `refine_ellipse` within 1.6e-10
  — and the iteration counts fall (the sum over an Irls run's LMs was 28–58; one LM takes 12–15).
- **Breaking: one metadata record for the reweighted fits** (the owner's ruling on the duplication audit's item 11,
  2026-11-12). `fit_linear`, `fit_rotation` and `fit_rigid_alignment` return `FitMetadata{L, W}` (public), with the
  fields the three twins had (`weights`, `residuals`, `scale`, `scale_source`, `loss_width`) and the same `weight_kind`
  trait; values are unchanged. `LinearFitMetadata`, `RotationFitMetadata` and `RigidAlignmentMetadata` are deleted, no
  alias (retired in `check_naming`'s `RETIRED_NAMES`): a dispatch on one of them dispatches on `FitMetadata`.
  `RotationCenterRefineMetadata` stays apart from `CameraPosesRefineMetadata`: they share eight fields, but the
  camera-and-poses record carries `free` and `spline` where the rotation-centre one carries `n_without_bearing` and
  `without_bearing`.

- **Breaking: the rotation-centre refine's residual is the bearing, for every camera, and its metadata type changes** (the
  owner's ruling (B)(ii), 2026-11-12). Its result's metadata is the new `RotationCenterRefineMetadata`, no longer
  `CameraPosesRefineMetadata`: the `metadata(r).spline` field is gone (the SplineLens route's dropped-window counts), and
  the dots without a bearing are read by the new `n_without_bearing(r)` and `without_bearing(r)`. `refine_camera_and_poses(camera, ::RotationCenterViews, csponds)` back-projects each dot once
  (`backproject_with_jacobian`) and refines on the existing `BearingPoseProblem` residual — the tangent angle to the
  predicted bearing of `R_k (X − c) + d`, whitened into pixels by the back-projection Jacobian — no longer on the pixel
  reprojection error. The camera is never projected inside the solve, so a lens's pixel domain or a SplineLens's
  windows can no longer stop it: the pixel residual stalled or refused on SplineLens fisheyes whose frame differs from the
  start's (the rim dots predicted off the domain). A dot the camera does not back-project makes no row and is counted
  (`n_without_bearing`, `without_bearing`). On parametric cameras the estimates agree with the pixel residual's to
  first order (0.15 mm on the test scene, rms within 0.2%). A dot whose back-projection Jacobian cannot whiten its
  residual (not finite, not tangent, singular: `BearingPoseProblem`'s own test) is counted without a bearing, not an
  error. The pixel path is deleted: `_BoardViewResidual`'s `:rotation_center` view and the SplineLens rotation-centre
  block (`_SplineCenterBlock`, `_spline_center_problem`).

- **Breaking: every result records its termination (VisualGeometryToolkitCore's §14 record)**, a `ReturnCode` and a
  `StopRule` in the FitResult core, so `converged(r) == successful_retcode(retcode(r))` for every `fit_*`, `find_*`,
  `refine_*`, `ransac` and `locally_optimize` result. Estimates, residuals and iteration counts are unchanged; what
  changes is the record and the Symbol `retcode_symbol(r)` reads where noted:
  - an IRLS fit (`fit_linear`, `fit_rotation`, `fit_rigid_alignment`, `fit_rotation_averaging`,
    `fit_robot_world_hand_eye`): `(Success, IncrementSize)`, `(MaxIters, IterationCap)`, least squares
    `(Success, ClosedForm)`, a degenerate input `(InitialFailure, NoRule)`, a weighted solve that cannot be solved inside
    the loop `(InternalLinearSolveFailed, NoRule)` (was `:degenerate`, now `retcode_symbol` `:solve_failed`; the owner's
    ruling); `fit_line`, `fit_radial_camera`,
    `pspline_grid` and `fit_camera`'s linear fit are closed forms (`converged` now true, as for every `:solved`);
  - the NLLSsolver bundles (`refine_camera_and_poses`, its SplineLens form, `refine_robot_world_hand_eye`) and the
    chart LMs (`refine_*`, `refine_camera`, the `Triggs` local optimization) record `nlls_termination`'s
    `(code, rule)` (an `Irls` refine is refused, below); `refine_camera` with nothing free a closed form, `(Success, ClosedForm)` (was `:converged`, now `:solved`; the owner's
    ruling);
  - the EM fits (`fit_division_camera`, `fit_residual_mixture`, the posterior-IRLS local optimization) record the
    configured stop's rule (`ParameterChange`; `NoImprovement` under `WeightedRefine`, `CostDecrease` under
    `KeepModel`); **behaviour change:** `fit_division_camera` combines its two legs (around the branch audit) by
    `worst_retcode` — the resumed leg's record, or the more severe of a converged first leg and the resumed one (it
    reported the last leg's Symbol); a leg that stopped at the checkpoint does not enter;
  - `approximate_camera` starts from the linear fit when it `converged` (was: unless its retcode was `:solve_failed`;
    the same starts, the linear fit's records being `(Success, ClosedForm)` or `(Failure, NonFinite)`);
  - the SplineLens and non-central spline fits carry their stages' records through (the backward and forward spacing
    searches, the optical-axis gauge, the forward refit of `refine_camera_and_poses`' spline route): a stage that did
    not succeed gives the result its own record, rule included (a Stalled gauge stays `(Stalled, IncrementSize)`);
  - the spline spacing searches (`fit_camera(SplineLens | NoncentralSplineModel, …)`) record `ToleranceMet`, or
    `(MaxIters, IterationCap)` at the finest spacing;
  - **a RANSAC search** records `(Success, AdaptiveCount)` when its confidence count ended it, `(Success, TrialBudget)`
    when an exhaustive sampler drew every sample, `(MaxIters, TrialBudget)` when it drew `max_trials` without the
    confidence (was `:converged`: no longer `converged`, though `found_model`), and `(Failure, TrialBudget)` with no
    model (`:no_model`). The confidence is reached when its trial count is at most `max_trials` — a count equal to the
    budget reached it at the cap (`AdaptiveCount`), and so does a fixed budget (`min_trials == max_trials`) whose
    confidence count is within it. A seeded
    `locally_optimize` records its kept refit's record, or `(Success, ClosedForm)` for the seed kept (was
    `:converged`); a terminal local optimization keeps the search's record unless its refit did not succeed;
  - **Breaking: `RansacMetadata`'s local-optimization outcome is the same record** (the owner's ruling): `lo_retcode`
    is a `ReturnCode.T` (was a Symbol) beside a new field `lo_stop_rule::StopRule` — the core record of the best
    model's `lo_estimate` refit, concretely typed. Behaviour changes, by former Symbol (each through
    `retcode_from_symbol`, the one map):
    - `:not_run` (no local optimization ran for the best model: no model, the seed kept unscored, a refit not kept)
      → `(ReturnCode.Default, NoRule)`, SciMLBase's "the solving process has not been run";
    - `:no_lo` (the strategy `nothing`) → `(Success, ClosedForm)`: the seed returned as it is;
    - `:thin_partition` (a consensus too thin to refine) → `(InitialFailure, NoRule)`: the refit could not start; the
      RESULT then records the seed's `(Success, ClosedForm)` (a seeded refine), or keeps the search's (a terminal LO);
    - `:guard_kept_seed` → the refit's own code with the rule `SeedKept`;
    - an iterative refit's Symbol (`:converged`, `:max_iterations`, `:stalled`, `:solve_failed`, …) → its record.
    No estimate, residual or count moves. Migration: `r.lo_retcode === :sym` →
    `retcode_symbol(r.lo_retcode, r.lo_stop_rule) === :sym` (`:not_run` and `:guard_kept_seed` read back as before), or
    `r.lo_retcode == ReturnCode.X`; `RansacMetadata(…, sar, :sym[, nonfinite])` → `RansacMetadata(…, sar,
    retcode_from_symbol(:sym, rule)...[, nonfinite])`; the workspace's `best_lo_retcode` (an `on_improvement` callback's)
    is a `ReturnCode.T` beside `best_lo_stop_rule`.
  - `pooled_noise_scale` records `(Success, ClosedForm)` (was `:pooled`; `retcode_symbol` `:solved`), or
    `(InitialFailure, NoRule)` when no result enters the pool; `refine_camera_and_poses` under `RotationCenterViews`
    records its bundle's solve, as the other parametrizations do.
  - Every `find_*` docstring says to test `found_model(result)` before reading the model. The terminal placement
    refines a search that found a model (`found_model`), as before.

- **Breaking: the strategy registry is `OPTIMIZATION_STRATEGY_TAGS`** (was `LO_TAGS`; the owner's ruling, after the
  strategy keyword rename): the tags of `optimization_strategy_from_toml`, `lo_from_toml` and `lo_concrete`, and the
  downstream merges `merge(VisualGeometryToolkitEstimation.OPTIMIZATION_STRATEGY_TAGS, LocalOptimizationDoneRight.LODR_STRATEGY_TAGS)`
  and `merge(…, PoseLib.POSELIB_STRATEGY_TAGS)`. No alias: the old name is retired in VisualGeometryToolkitCore's `check_naming`.
- **New: `bundle_loss(optimization_strategy; scale | width, codimension = 2, caller) -> (; strategy, input, loss)`**
  (public), the one reading of a bundle adjustment's robust keywords by the refine contract: the strategy admitted
  (`Triggs{K}`, `Irls{K}` or `nothing`, with the refine refusals), exactly one of `scale`/`width` (neither for least
  squares), and the loss deployed at the residual's codimension. `refine_camera_and_poses` and
  `refine_robot_world_hand_eye` call it (they ran the private `_bundle_loss`, bit for bit the same), and a
  downstream bundle (PanoramaStitching's rotation bundle) calls it instead of its copy.
- **The view-graph filters take Uncertain edges**: `rotation_loop_angle` (`filter_cycles`' residual),
  `filter_by_orientation` and so `fit_filtered_rotation_averaging` at a `cycle_tol` or `orientation_tol` read each edge's
  rotation through VisualGeometryToolkitCore's `geom`, so `Attributed(Uncertain(R_ij, CovMat(Σ)), (; weight))` (the
  edges `fit_rotation_averaging` accepts) and an `Uncertain` absolute rotation no longer throw `DimensionMismatch`.
- **A RANSAC result's estimated scale is finite.** `_finalize` records `ScaleEstimated` only for a finite scale; a
  non-finite one (an overflowing RSS) is dropped to `ScaleNone` (scale `NaN`, the contract's) and recorded in
  `RansacMetadata`'s new field `nonfinite_scale` (the 8-field constructor records `false`). With Core's sample-point
  rule (a minimal-sample point with a non-finite residual is no longer in the consensus set, its dof not counted),
  the case that produced an Inf `ScaleEstimated` scale — a spurious detection in the winning sample — is gone at the
  source.

- **`fit_camera(L, source, region; fixed = ())` holds coefficients too** (found by the CaliBlobs port: its OpenCV target
  held p and d while the linear start fitted them, and resetting them after the fit left a 19.7 px median). The names
  and groups resolve through Core's `free_parameter_names`, as `refine_camera`'s. A held coefficient's column leaves the
  ONE linear solve and keeps the target's value: the family's anchor for a type `L`, or a given lens's,
  `fit_camera(target::AbstractLensModel, source, region; fixed)`. `:f` held is the source's focal, and `fixed`
  covering everything returns the target unchanged. A lift holding a coefficient must hold `:f` too (its linear form
  rescales every coefficient with the focal). `free`, `fix`, `fixed_params` and `hold` are refused, naming `fixed`.
  `approximate_camera` forwards `fixed` to both stages. With `fixed = ()` every fit is unchanged.
- **Docs: the `find_*`/`refine_*` docstrings state no literal defaults**: their signatures name `scoring`,
  `max_trials`, `min_trials` and the strategy keyword without a value, and the text points at the
  `configs/default.toml` table that holds it (`[ransac]`, `[pipelines.<class>]`) instead of restating
  `MsacScoring(problem; threshold = …)`, `Irls{TLSShape}()` or `Triggs{WelschShape}(efficiency_constant = 2.5)`,
  which could drift from the file.
- **`fit_robot_world_hand_eye` solves its translations normalized** (the stack's normalize-LS rule): the joint
  `[t_Y; t_X…]` least squares runs on each side's translations about their centroid at one isotropic scale (the rig
  side's 3-D `HartleyNormalization`), unnormalized on the way out. The design's rotation blocks, and so its singular
  values, are unchanged; the right-hand side no longer cancels when a frame sits far from its origin. Results move at
  rounding level only.
- **Breaking: two names take the verb of their kind** (conventions/naming.md): the relative-pose bundle, which needs
  a seed, is `refine_relative_pose(pose, K1, K2, cs; max_iter)` (was `bundle_refine_relpose`; public, as before), and
  the averaging behind the view-graph filters, a staged fit, is `fit_filtered_rotation_averaging(vg; cycle_tol,
  orientation_tol, kwargs...)` (was `filtered_rotation_averaging`; exported, as before). Same arguments and results;
  no aliases (the old names are retired in VisualGeometryToolkitCore's `check_naming`).
- **The strategy keywords' internal names follow them** (no aliases): `default_local_optimization(scoring)` (the
  `ransac`/`locally_optimize` keyword's default) is `default_local_optimization_strategy`, and the fits' private
  default reader (B2's `_fit_strategy_default`) no longer spells `_fit_local_optimization`. Both old names are retired in VisualGeometryToolkitCore's
  `check_naming`.
- **Config: a new key `[fit_division_camera] seed_nu = 1.0e4`** (a config table that names its keys gains it): the median-seeded posterior's start ν, which VisualGeometryToolkitCore's
  `median_seeded_posterior` no longer defaults (its priors are required). Unchanged in value.
- **Breaking: parameters are held by `fixed`, the stack's one parameter-holding keyword** (the owner's ruling;
  NLLSsolver's word, OpenCV's `CALIB_FIX_*`). `refine_camera_and_poses` takes `fixed = ()` (every parameter refined but
  the gauge, the skew, held by construction), naming the parameters held: the former `free = X` is `fixed =` its
  complement, bit for bit (the refined set keeps `parameter_names` order). A SplineLens camera takes `fixed = ()` (its
  controls refined; was `free = (:controls,)`) or `fixed = (:controls,)` (the poses alone; was `free = ()`). The result
  still records the refined set (`result.free`). `free`, `fix`, `fixed_params` and `hold` are `ArgumentError`s naming
  `fixed`. Its `fixed` is resolved by VisualGeometryToolkitCore's `free_parameter_names`, so it takes a group
  (`fixed = (:k,)` holds k1…) and accepts `:skew`.
- **`Irls`, `Triggs`, `LOSS_TAGS` and the strategy registry machinery are VisualGeometryToolkitCore's** (moved, A2):
  this package uses them internally and **no longer exports or publishes them** (a name is published only by the
  package that owns it): `Irls`, `Triggs`, `LOSS_TAGS`, `@lo_registry`, `lo_construct`, the registry hooks (`lo_tag`,
  `lo_defaults`, `lo_parametric`, `lo_admits`, `lo_admits_shape`, `lo_key`, `lo_field`, `lo_field_from_toml`,
  `lo_absent`, `lo_validate`, `lo_efficiency_constant_shape`), `strategy_loss`, `lo_loss`, `lo_width_value`,
  `fixed_width` and `refine!` are reached as `VgtkCore.…` (`VgtkEstimation.Irls` still resolves, but it is not
  public there, so the public-names gate flags it), and `using VisualGeometryToolkitEstimation` no longer brings `Irls`/`Triggs`
  into scope (`using VisualGeometryToolkitCore` does). Its `OPTIMIZATION_STRATEGY_TAGS` is Core's `STRATEGY_TAGS` merged with its own (`"terminal_lo"`, `"none"`). The machinery's hooks are
  Core's contract generics; this package's `CONTRACT_GENERICS` keeps its TOML reader's (`lo_concrete`,
  `lo_resolve_efficiency_constant`), the writer and the placement. The `[optimization_strategy.irls]` defaults moved
  to Core's `configs/default.toml`.
- **Breaking: the strategy keywords are `local_optimization_strategy` (find) and `optimization_strategy` (refine, fit)**
  (the owner's ruling). `find_*`, `ransac` and `locally_optimize` take `local_optimization_strategy`; every `refine_*`,
  `refine_camera_and_poses` and `fit_linear`/`fit_rotation`/`fit_rotation_averaging` take `optimization_strategy`. A fit
  takes `Irls{K}` or `nothing` (plain least squares) and refuses a `Triggs` (a robustified LM needs a guess). The
  retired keyword `local_optimization` (and `local_optimization_strategy` on a refine) is an `ArgumentError` naming its
  successor. `NoLocalOptimization` is removed: no local optimization is `nothing`, TOML `"none"` (the tag
  `"no_local_optimization"` is retired, naming it). One reader, `optimization_strategy_from_toml` (was
  `local_optimization_from_toml`), one registry (family `:optimization_strategy`); TOML keys `local_optimization_strategy`
  in `[pipelines.*]`, `optimization_strategy` in `[fit_*]`, and the strategies' defaults table `[optimization_strategy.<type>]`.
- **Breaking: `scale_multiple` is `efficiency_constant`, the plain multiple for every loss** (VisualGeometryToolkitCore's
  rename; keywords, TOML keys — `[pipelines.*] local_optimization`, `branch_audit_efficiency_constant`, the lift seed's —
  and the hooks `lo_resolve_efficiency_constant`, `lo_efficiency_constant_shape`). The half-weight currency is
  retired: `plain_scale_multiple` and `deployed_shape` are removed, and `Irls{GemanMcclureShape}(efficiency_constant = c)`
  deploys at `c·ŝ`. Stored Geman–McClure values were migrated at full precision (`decision_width(GM, m)`; the
  `currency migration` test item lists every one, the ports' included), so results are bit-identical.
- **One weighted support/rms rule** (the owner's dedup rule): `fit_linear`, `fit_rotation`, `fit_rotation_averaging`,
  `fit_rigid_alignment` and the robust `fit_robot_world_hand_eye` compute `n` (the support, every non-zero solve
  weight) and `rms` (√(Σ wᵢrᵢ²/Σ wᵢ) over it, the sums in Float64 in index order) with the one helper the `find_*`
  posterior results and the EM fits use (whose posterior form stores a weight below eps as 0 first). `n` is unchanged;
  `rms` moves by at most 3 ulp (relative 5.6e-16) on B2's scenes (Σ wᵢ is now summed in order, as the posterior rule always did, where
  the fits summed it with Base's pairwise `sum`). The least-squares hand-eye report is unchanged.
- **`fit_rotation_averaging(…; optimization_strategy = nothing)` is the plain least squares** (the owner's ruling,
  "nothing = L2"): the Lie-algebra iterations from the seed at unit loss weights, at most `[fit_rotation_averaging]
  max_iter` (new key, 100), retcode `:converged`/`:max_iterations`. It no longer returns the seed alone; the seed is
  VisualGeometryToolkitCore's `spectral_rotation_averaging`. The other fits' `nothing` was already their least squares
  (one closed-form weighted solve: linear least squares, Kabsch, the staged hand-eye solve).
- **Breaking (behaviour): the reweighted fits take one FIXED scale** (the robust-estimation contract, B2).
  `fit_linear`, `fit_rotation` and `fit_rotation_averaging` keep their objective; their only robustness is
  `optimization_strategy = Irls{K}(…)` (was `local_optimization`; `nothing` is the plain least squares, a refine's
  `Triggs` is refused), at ONE loss width set from exactly one of `scale = σ`, `scale = <upstream result>` (its
  `noise_scale`) or `width = w`. The width is `w` or `efficiency_constant × σ`, the constant the strategy's (the plain
  multiple for every shape) or `efficiency_constant(K, d)` at the fit's codimension (1, 2, 3). Neither, both, a
  non-positive value, a `ScaleNone` upstream result, or a scale given to `optimization_strategy = nothing` is an
  `ArgumentError`, and so is `Irls{K}(loss_width = w)` (the width is the call's `width`). They no longer re-estimate
  the MAD scale σ̂ every iteration (≈ 1.3σ at 20 % contamination, a ~30 % wider width than the constant intends), so
  their numbers move. At the true σ, 20 seeds each, median / max error before → after: fit_linear 1.67e-4 / 2.44e-4 →
  1.60e-4 / 2.28e-4; fit_rotation 1.83e-4 / 3.80e-4 → 1.90e-4 / 3.63e-4 rad; fit_rotation_averaging (max frame error)
  0.945° / 2.394° → 0.961° / 2.393°. Accuracy is unchanged within noise; the iteration counts move by a few. A hard
  cutoff (TLS) at a fixed width must contain the least-squares seed's residuals, or every datum is rejected
  (`:degenerate`). The defaults stay Huber
  (`[fit_*] optimization_strategy = { type = "irls", loss = "huber", … }`, was `local_optimization`), so a bare call
  now needs its `scale` or `width`. Every fit, `fit_rigid_alignment` and `fit_robot_world_hand_eye` included, refuses the
  retired `local_optimization` keyword with an `ArgumentError` naming `optimization_strategy`.
- **Breaking: the fits' metadata follow the contract's record.** `LinearFitMetadata{L, W}`, `RotationFitMetadata{L, W}`,
  `RotationAveragingMetadata{K, L, W}` (`L` the strategy type) carry `weights`, `scale`, `scale_source`, `loss_width`;
  `sigma` is retired (`noise_scale(result)`), and `RotationAveragingMetadata`'s `irls_weights` dictionary is replaced by
  `edges` and the index-aligned `weights`. `weights(result)` is the loss weight `ρ′` normalized to 1 (`IrlsWeights`:
  `inlier_mask(result)` needs a cut), the caller's prior NOT folded in (the solve's weight is prior × weight); least
  squares carries lazy unit weights (`BinaryWeights`). `n` is the support (data of positive solve weight) and `rms`
  the weight-weighted root mean square, `√(Σwᵢrᵢ²/Σwᵢ)` (`fit_rotation`'s was over every pair).
- **New: `fit_robot_world_hand_eye(…; optimization_strategy = Irls{K}(), σ_rot, σ_trans, scale | width, tol)`**: the
  staged solve reweighted per observation on the whitened 6-residual (codimension 6): weighted Kabsch pairs, weighted
  chordal means, the weighted translation least squares; the covariance and diagnostics at the final weights. A robust
  fit requires `σ_rot`/`σ_trans` (its scale's units). The default `optimization_strategy = nothing` is the former
  staged solve, bit for bit. `RobotWorldHandEyeMetadata{K, S, L, W}` gains `weights`, `scale`, `scale_source`,
  `loss_width` (shared with `refine_robot_world_hand_eye`). This is icra2026's "failure B" fix: five sparse,
  mis-registered frames no longer poison the mount. Synthetic (30 frames × 2 markers, 2 mrad / 2 mm, five gross poses,
  20 seeds): `Y` 1.84° / 43.5 mm (least squares) → 0.025° / 0.55 mm (Huber). A redescending loss from the poisoned seed
  may reject a whole marker: an `ArgumentError` naming Huber.
- **New: per-edge rotation covariances in `fit_rotation_averaging`, from the keypoints' own covariances** (the owner's
  rulings). `RotationProblem` takes `Uncertain` pixels (`RotationProblem(camera1, camera2, pixel_cs)`): each keypoint's
  2×2 covariance is a `Σ₁`/`Σ₂` column (Core's `noise_columns`), and scoring, the chart LM and `solver_covariance` whiten
  by `blockdiag(Σ₁ᵢ, Σ₂ᵢ)` through Core's Sampson layer (`measurement_covariance`), so `find_rotation`'s residuals,
  threshold and scale are Mahalanobis (whitened units). Plain pixels are unit isotropic noise, bit for bit as before.
  `RotationProblem` declares `provides_solver_covariance`: its `solver_covariance(problem, R, inliers)` is the existing
  constraint sandwich, the implicit-function covariance of the whitened Sampson LM its local optimization runs.
  New public `uncertain_rotation(problem, result; scale = result)`: `Uncertain(R, CovMat(Σ_R))` with
  `Σ_R = noise_scale² × solver_covariance` in the so(3) chart of `R` (left exp, radians²), by default at the result's
  own scale — `find_rotation`'s scorer estimates it on the consensus set (`ScaleEstimated`, in whitened units) — or at
  another scale input (`σ`, an upstream result). An edge `Attributed(Uncertain(R_ij, CovMat(Σ)), (; weight))` (or a bare
  `Uncertain`; Σ 3×3 in that chart or 9×9 over vec(R)) is whitened by Core's `whitening_factor(R_j, Σ)` (the chart
  transported to the residual's) before the loss and in the update. The covariances are ABSOLUTE, so such a graph
  takes no `scale` (an `ArgumentError`; the result records scale 1, `ScaleUpstream`; a `width` is in whitened units),
  and a graph mixing Uncertain and plain edges is refused. Edges sharing a keypoint are treated as independent (the
  first-order approximation). This replaces the isotropic-σ_px edge path. Monte Carlo (300 trials, 40 points,
  anisotropic keypoint covariances up to 4:1): `find_rotation`'s error covariance against Σ_R within 25 % (and closer
  than the isotropic model's); bare graphs are solved exactly as before.
- **New: `fit_rigid_alignment(cs; optimization_strategy, scale | width, tol)`**, the rigid `b ≈ R·a + t` from point
  pairs (the ATE alignment): the weighted Kabsch on weighted centroids, least squares by default, a fixed-scale IRLS
  with an `Irls` strategy. `RigidAlignmentMetadata{L, W}`. A 150-frame walk (5 mm noise) with five centres 0.9–2.4 m
  wrong: tilt 1.20° / ATE 36.3 mm (least squares, the former Kabsch ATE) → 0.027° / 8.6 mm (Huber; the noise floor). `configs/default.toml` gains `[fit_rigid_alignment] tol` and
  `[robot_world_hand_eye] tol`.
- **Breaking: the EM fits take a `weighting`, never a `scoring`, and record the robust-estimation contract's scale
  and weights** (B3). The Student-t + uniform E-step of `fit_division_camera` and `fit_residual_mixture` is their
  `weighting`: the keyword, and `[fit_division_camera] weighting` (was `scoring`; the same table schema, read by the
  same `scoring_from_toml`). `fit_residual_mixture(distances; weighting, model_dof, config)` replaces
  `fit_residual_mixture(distances, scoring; …)`. The old positional scorer and a `scoring` keyword are an
  `ArgumentError` naming `weighting`. The fits run bit for bit as before (every golden, test and MC (e) fit
  replayed). Both now ORIGINATE their scale: the metadata's `scale` = the E-step's ŝ with `scale_source`
  `ScaleEstimated`, read by `noise_scale(result)`. `DivisionCameraMetadata.sigma` is gone (`noise_scale(result)`).
  Their `weights(result)` are the E-step's posterior inlier probabilities (`PosteriorWeights`: `inlier_mask(result)`
  is the MAP rule, > ½; a posterior below eps, and a datum the fit did not take, is an exact 0). For the division
  camera these are flat in the views' key order; the views' `weights` column keeps the IRLS row weight the solve ran
  with. `n` is now the support, `count(>(0), weights)`, and `rms` the posterior-weighted RMS `√(Σwᵢrᵢ²/Σwᵢ)`:
  - fit_division_camera: `n` was the rows that entered the fit, `rms` their unweighted RMS;
  - fit_residual_mixture: `n` was the MAP inlier count, `rms` theirs — that count is now `count(inlier_mask(result))`.
- **Breaking: a RANSAC result carries per-point weights of its scorer's kind, and the scale the scorer originates**
  (the robust-estimation contract, §2 and §12). `RansacMetadata{T}` becomes `RansacMetadata{T, S}`, `S` the scorer's
  type (so `RansacEstimate{M, T}` is `RansacEstimate{M, T, S}`; a two-parameter `isa` still matches).
  - **The `inlier_mask` field is removed.** The mask is `inlier_mask(result)` (VisualGeometryToolkitCore, public), cut
    from `weights(result)` by the scorer's `weight_kind`: a threshold scorer's (MSAC, RANSAC) binary 1/0 weights at
    `w > 0` — the same mask as before —, the Student-t + uniform scorer's posterior at the MAP rule `w > ½`.
    `inlier_mask(result, cut)` takes an explicit cut. `result.inlier_mask` → `inlier_mask(result)`.
  - **The `sigma` field is `scale`, with `scale_source`**: `noise_scale(result)` reads it (the hand-off a later stage
    takes as `scale = result`), `scale_source(result)` is `ScaleEstimated`, or `ScaleNone` (scale `NaN`, which
    `noise_scale` refuses) for a result with no model or a consensus set too thin to scale. `result.sigma` →
    `noise_scale(result)`. Same values.
  - **`n` and `rms` follow the weights**: `n = count(>(0), weights)`, `rms = √(Σwᵢrᵢ²/Σwᵢ)`. For a threshold scorer this
    is the consensus set's size and rms, bit for bit as before. For the Student-t + uniform scorer it changes: before,
    the rms over the scorer's consensus partition; now every point of non-negligible posterior, at its weight (a
    posterior below `eps(T)` is stored as an exact 0 and is out of the support). Measured on 24 seeded scenes (homography,
    160 correspondences of which 40 outliers, and circle, 80 rim points + 30 clutter; σ 0.3 and 1.0; 6 seeds each), the
    same scenes under MSAC unchanged bit for bit: model, scale, `dof` and `inlier_mask` identical (the MAP mask equals
    the old partition mask on every scene); `rms` moves by −2.1 % … +3.4 % (median −0.48 % homography, −0.57 % circle);
    `n` by +0 (homography: every outlier's posterior is below `eps(Float32)`) to +4 (circle).
  - `RansacResultBuffers` holds `residuals` and `weights` (no mask); `inlier_ratio(r)` is
    `count(inlier_mask(r)) / length(weights(r))`.
  - `locally_optimize` keeps its scorer: its result is the scorer's kind too.
- **Breaking: the camera-from-camera regression follows the verbs** (owner ruling, 2026-11-11; contract §11).
  - **`fit_camera(L, source, region)` is linear only** (a fit has no guess): ONE least-squares solve for the focal
    rescale and the family's coefficients from the samples' radial relation, with its residual reported (the returned
    camera's round-trip error per sample, `metadata.residuals`, `max_px`, `rms`; `retcode` `:solved`, 0 iterations).
    A lift (`Division`, `Scaramuzza`, any `LiftLens`) and a fixed projection with an even radial factor and decentering
    deltas (Kannala–Brandt, the polynomial and the RATIONAL OpenCV models, Fisheye624) are linear; the rational
    factor's denominator is now fitted (one Steiglitz–McBride reweighting by the first solve's denominator). A family
    with no linear form (`DoubleSphere`, `Unified`, `ExtendedUnified`, `Tilt`, `FieldOfView`) is an `ArgumentError`
    naming `refine_camera` and `approximate_camera`. A gauge-K (SplineLens) source is read about its own principal
    point and ẑ; the axis is the refine's. The `max_iter` and `device` keywords moved to the refine.
  - **New: `refine_camera(guess::CameraModel, source, region; weight, max_iter, device, optimization_strategy = nothing)`**:
    the former `fit_camera` chart LM, from the guess's lens and focal, to the exact pixel least-squares minimum; a
    SplineLens source's principal point, aspect and axis are free. Every parameter moves but the gauge's skew and
    `fixed`, the held ones by name or group (`fixed::Tuple{Vararg{Symbol}} = ()`; a group is a coefficient family's
    stem: `:k`, `:d`, `:p`, `:sx`, `:sy`; `approximate_camera` forwards it); a held parameter keeps the guess's value.
    The keywords `free`, `fix`, `fixed_params` and `hold` are refused, naming `fixed`. A forward lens's radial
    denominator is free by default (it was held at zero; `fixed = (:d,)` holds it). A physical source holds its
    principal point, aspect and decentering terms (its radial profile does not see them); `optical_axis` holds
    Fisheye624's decentering (`fixed = (:p, :sx, :sy)`). L2 only: a `scale`, `width` or robust
    `optimization_strategy` is an `ArgumentError`. `configs/default.toml`'s `[fit_camera] max_iter` is
    `[refine_camera] max_iter`.
  - **New: `approximate_camera(L, source, region; …)`** = `refine_camera(estimate(fit_camera(L, source, region)), source, region)`;
    a family with no linear form starts from its anchor (the former start). It reproduces 0.8's `fit_camera` goldens to
    1e-6, except the perspective polynomial over a 155° field (`OPENCV3`), whose LM never left its zero start
    (925 672 px at the edge): it is now refused (below).
  - **A region past the target family's view-angle limit is refused** (`fit_camera`, `approximate_camera`,
    `refine_camera`): the limit is Core's `view_angle_limit` of the family (a gnomonic family — the OpenCV polynomial
    and rational models, Brown–Conrady, ± tangential and thin-prism terms — applies its distortion on the perspective
    plane, which ends at 90°; a fixed fisheye projection at its own edge). It was fitted over the clipped field with a
    warning; it is now a `ViewAngleLimitError` (public), whose fields carry the measurement — `family`,
    `field_angle` (the region's largest view angle, radians) and `limit` (the family's, radians) — so a caller catches
    it by type and quotes the angle; its message names the plane (or the limit) and the region's extent, and points
    to a lift (division) model or the same radial factor in an equidistant frame. No margin angle: near the limit the fit is
    ill-conditioned, the caller's choice of region. The family record's `clipped` now says only that the region reached
    past the radii the SOURCE images.
  - **`optical_axis` is unchanged in meaning**: it is now `approximate_camera` of the Fisheye624 family.
  - **icra2026 failure A**: the rational OpenCV linear fit of the fisheye's Kannala–Brandt calibration (to 84° off
    axis) lands at f 925.3 px against OpenCV's own rational calibration's 921.9 px, its coefficients OpenCV's in sign
    and size; 0.8's LM from the zero start stalled at the pinhole (927.4 px, |k| < 1e-3, 6008 px at the edge).
  - `CameraFitMetadata` gains `residuals` (px per sample; a spline target's held-out errors) and the robust stages'
    scale record, `scale` (`NaN`) and `scale_source` (`ScaleNone`): no camera regression has a robust loss, so
    `noise_scale` refuses to hand one on.
- **Breaking: the refine contract — every `refine_*` runs no scorer, estimates no scale and returns
  `FitResult{M, RefineMetadata}`** (the robust-estimation contract, §1, §2, §12; owner rulings 2026-11-11).
  - The keywords are `optimization_strategy`, `scale` | `width` and `workspace`. The strategy is `Triggs{Shape}` (the
    DEFAULT, `Triggs{WelschShape}()`, read from the new `configs/default.toml [refine.<class>] optimization_strategy`),
    `Irls{Shape}` or `nothing` (plain least squares, one chart LM). A robust strategy needs EXACTLY ONE of `scale = σ`
    (a number, or an upstream result whose `noise_scale` it takes) and `width = w`; least squares takes neither. Anything
    else is an `ArgumentError` (Core's `scale_input`).
  - The loss width is `efficiency_constant × scale`: Core's `efficiency_constant(Shape, d)` at the problem's
    codimension, or the constant the strategy states (always the plain multiple). TLS has none: state one, or give a width.
  - The result: the refined model, `retcode`/`iterations` the LM's (an Irls run's cycles), `n` the weights' support
    and `rms` the weighted one, and `RefineMetadata` (public): per-datum `weights` (the loss's ρ′, `IrlsWeights`; all ones
    as a lazy `unit_weights` under least squares, `BinaryWeights`), `residuals`, `scale`/`scale_source` (`ScaleGiven`,
    `ScaleUpstream`; `NaN`/`ScaleNone` for a width alone and for least squares), `loss_width` and the diagnostic
    `residual_scale`. No `inlier_mask`: `inlier_mask(result, cut)`.
  - Refused, each naming its replacement: `scoring`, `threshold`, `outlier_halfwidth`, `loss`, `loss_width`,
    `scale_multiple`, `local_optimization`, `robust`, `extent` (an extent check validates a consensus set) and the
    sampling keywords; a strategy other than Triggs/Irls/`nothing` (it needs a consensus set) names
    `locally_optimize`, which stays the RANSAC-family seeded refine with its scorer.
  - Too few data for a minimal sample: the guess back unrefined, `retcode` `:degenerate`, `n` 0 (was the
    `:no_model` RansacEstimate).
  - `refine_hand_eye` now hosts Triggs (every refine class is a chart problem).
  - `Triggs{K}()` is constructible with no multiple (in a RANSAC it then follows the scorer's `decision_boundary`, as
    `Irls{K}()` does).
- **Breaking: the bundles take the refine contract's strategy and scale.** `refine_camera_and_poses` and
  `refine_robot_world_hand_eye`: `optimization_strategy` (default `Triggs{WelschShape}()`, their tables'
  `optimization_strategy`), EXACTLY ONE of `scale`/`width` for a robust strategy, `nothing` for least squares (the
  former default, bit for bit). `local_optimization` and `robust` are refused naming `optimization_strategy`.
  `CameraPosesRefineMetadata{L, W}` and `RobotWorldHandEyeMetadata{K, S, L, W}` carry `weights` (lazy unit weights
  under least squares), `scale::Float64`, `scale_source`, `loss_width::Float64` (`NaN` under least squares; was
  `nothing`). `refine_robot_world_hand_eye` gains Triggs/Irls (it was least squares only). A SplineLens camera's
  bundle stays least squares only (`optimization_strategy = nothing`, its default; a robust one is refused).
  - **Before/after, measured** (the core_defaults scenes, 2026-11-11): from each class's raw RANSAC incumbent (no
    local optimization), the old default refine (the class scorer + `Irls{TLS}`; Triggs{Welsch} 2.5·ŝ for the conics)
    against the new default `Triggs{Welsch}` at `scale` = that search's ŝ. The rms over find_*'s inliers moves by at most
    0.006 px (F 0.301 → 0.307, its LM at its 1000-iteration cap from the raw start; 0.302 and `:converged` from
    find_*'s model); errors to truth: circle centre 0.028 → 0.024 px, ellipse centre 0.034 → 0.031 px, H 0.00406 →
    0.00409 (relative), PnP 0.035° / 3.6 mm → 0.032° / 3.4 mm, rotation 0.010° → 0.016°, radial H 5.8e-4 → 5.2e-4
    (H) and 2.9 % → 2.8 % (k), hand-eye 0.047° / 1.08 mm → 0.035° / 1.06 mm. The API alone is bit-identical: `width = w`
    reproduces the old Triggs at an absolute width (every class where the old path kept the refined model).
  - **Fixed: Triggs on a pinhole PnP robustified calibrated rows** (its refit rows are calibrated, the width pixels),
    so `Triggs{K}` on `AbsolutePoseProblem` ran least squares over every datum (from the raw incumbent: 6.3° off).
    Its rows are now whitened into pixels (`_triggs_state`); a `find_absolute_pose` with a Triggs strategy changes too.
- **Breaking (behaviour): a robust `refine_camera_and_poses` runs no least-squares stage and estimates no scale** (the
  owner's rulings, 2026-11-11). The Triggs or Irls solve starts directly from the caller's start (camera and poses), at
  the strategy's efficiency constant times the caller's `scale` (the detections' σ), or at the caller's `width`. Gone: the frozen Student-t scale of the
  least-squares rows, the scale anchored on a scorer's consensus partition (the `scoring` keyword and
  `configs/default.toml`'s `[refine_camera_and_poses] scoring`) and its thin-partition refusal. On the 8 %-outlier
  fixture (5 views × 60, σ 0.2 px, 8 % at 20–60 px, a start 20–80 px off), at σ: camera error 0.175 px (Irls{Huber},
  as with the stage) and 0.30 px (Triggs{Welsch}, 0.20 with the stage: one Welsch LM from 25 px off); from a start
  near the data, 0.175 / 0.202 px.

- **New: a SplineLens camera's principal point is its OPTICAL AXIS.** Breaking for every SplineLens fit's frame and K.
  - **`fit_camera(L, source, region)` dispatches on the source's K** (Core's `IntrinsicsRole`). A physical K: today's
    fit, its principal point and ẑ the source's own. A gauge K (a SplineLens camera): the principal point, the aspect
    and the axis are free, the axis on a 2-coordinate sphere chart at ẑ embedded as the minimal rotation onto ẑ, so its
    roll is fixed exactly. They live in the one chart builder, `_regression_manifold`.
  - **One 2-D residual replaces the radial one**, for every pair. A forward target's residual is in pixels (its
    `projected_radius` along the ray's azimuth, finite past a fold). A lift target's is angle-style, in the
    equidistant chart about ẑ, scaled by the radius.
    - At a physical K's sample (azimuth 0) both are exactly the former rows, so every recorded profile regression
      keeps its minimizer: the golden test is unchanged (OPENCV3, the decentered OPENCV target and the double sphere
      past its image circle included), and so is the own-family test's exact zero.
  - **Every `fit_camera` method's `CameraFitMetadata` gains `rotation`** (a frame-labelled `RotationMap`,
    `ViewFrame{:source}` → `ViewFrame{:fitted}`: exactly the identity where nothing turns) **and `symmetry_residual`**
    (px: the azimuthal misfit about the fitted principal point; `NaN` where not measured). The lens families' record
    gains `aspect`.
  - **A non-central source** of a lens-family fit is an `ArgumentError` (not supported yet).
- **NLLSsolver ≥ 5.3.4** (`[compat]` floor, the package and its tests): 5.3.4 adds our pull request #69, the run-time
  block views (a residual block of a run-time size assembled without a per-block allocation).

- **The lens-family regression runs on the device** (`fit_camera(L, …; device = default_device())`).
  - Each sample's 2-D residual and its Jacobian rows (ForwardDiff duals of the chart vector inside the kernel), and
    their reduction to ½‖r‖², Jᵀr and JᵀJ, are one KernelAbstractions kernel on every backend, through Core's
    `_launch_rows!`.
  - Only the N × N step is the host's: Core's `lmsolve_chart!` through its new reduction protocol, the same chart
    and stops.
  - Measured on the 5° synthetic: 0.20 s on the 4090, 0.27 s on 32 CPU threads (the former host ForwardDiff over
    every row: 3.9 s). The CPU and CUDA fits agree to 1e-13.
- **The re-gauge takes the fitted K**: principal point, focal lengths and aspect (`axis_gauged(camera, R, K′)`, no ray
  changes).

- **New: `optical_axis(camera::BoundedCamera)`** (exported), the one `fit_camera` call of the Fisheye624 family
  (`Additive(Tangential, ThinPrism{2}) ∘ Radial{Even, 6}`, its decentering held at zero) onto a camera, over the
  camera's own bound (`imaged_region`, never a default): its axis, principal point, rotation and symmetry residual.
  A bare model is an `ArgumentError` naming the wrap. The family's manifold frees a composition's first radial stage
  (Core's `_bounding_radial`), so a composed target fits at all.
- **`fit_camera(SplineLens, …)` gauges a gauge-K source onto its optical axis first** (`optical_axis`, then Core's
  `axis_gauged`: every ray turned by R, exactly), the axis fitted over the source's bound. Its forward is fitted there, and the metadata's `rotation` says by how
  much. A physical source is unchanged.
- **The SplineLens `refine_camera_and_poses` starts on the guess's optical axis.** The camera is turned and its
  principal point moved to the axis's pixel, the poses turned with it. Breaking: the camera must be a `BoundedCamera`
  (its bound is the axis fit's region); a bare SplineLens model is an `ArgumentError`.
  - The refine holds that frame and K exactly. Its end step (the ray at x = 0 onto ẑ, the roll, the mean-length
    rescale: `_gauged`, `_gauge_rotation`, `_turned_variables`) is deleted; with it, `spline.gauge_angle` and
    `gauge_roll`.
  - `spline` gains `axis_rotation`, `symmetry_residual` and the diagnostic `refined_axis_offset`,
    `refined_symmetry_residual`: one `optical_axis` fit of the refined camera, from which nothing is re-gauged.
  - Breaking: the refine returns the entry-gauged K, not the caller's.
  - Breaking: `spline.forward === :kept` is gone. A forward spline is now refitted or dropped, never kept (the turn
    leaves it stale). It is refitted by
    `fit_camera(SplineLens)`'s own forward fit, which does not re-gauge.

- **Breaking: the RANSAC entries take a scorer, never a bare width** (the owner's ruling: the `find_*` pipelines follow
  the one robust-estimation schema). Every `find_*` and `refine_*` (homography, fundmat, essential, rotation, circle,
  ellipse, absolute_pose — the bearing form too — radial_homography, radial_camera, hand_eye) and both
  `locally_optimize` methods take `scoring = <scorer>` beside `local_optimization`: `MsacScoring(problem; threshold)`,
  `RansacScoring(problem; threshold)`, `StudentTUniformScoring(problem, outlier_halfwidth; scale_prior, label_prior)`,
  a downstream family. The `threshold` keyword is removed, and so is the function-level `outlier_halfwidth`: each is
  refused with an `ArgumentError` naming `scoring` (not a retired name: `threshold` is a threshold scorer's field and
  keyword, and stays one). Write `find_homography(cs; scoring = MsacScoring(HomographyProblem; threshold = 2.0))` for
  `find_homography(cs; threshold = 2.0)`. `locally_optimize` has no class to default from: its `scoring` is required
  (`UndefKeywordError`). The physical `find_hand_eye`/`refine_hand_eye` forms no longer strip a `threshold` length: a
  scorer's width is a plain number in metres.
- **Breaking (TOML): `[pipelines.<class>]` states its scorer as a table**, `scoring = { type = "msac", threshold = … }`,
  read by `scoring_from_toml` for the problem's type, in place of the bare `threshold` key (which a pipeline table now
  never holds). The defaults are today's — MSAC at every class's convention, unchanged — and every `find_*`/`refine_*`
  result is bit-identical (the 473 pipeline calls of the suite's 55 items that call one, replayed against the parent and compared field by field with `isequal`). Hand-eye's and
  the bearing pose's file widths stay unit-free (a fraction of `L`, of the residual's bound), scaled by the problem
  (`_width_unit`); a caller's scorer is never rescaled.
- **Each scorer takes its own width key, and only it**: `scoring_from_toml` refuses `outlier_halfwidth` in a threshold
  scorer's table and `threshold` in the Student-t + uniform scorer's (it has no threshold), naming the key the scorer
  takes; a missing key is refused, the Student-t priors inheriting `[scoring.student_t_uniform]` as before.
- **Internal:** `_default_scoring`/`_default_scoring_at` and `_threshold_unit` are gone (`_class_scoring`,
  `_refuse_width_keywords`, `_width_unit`).

- **Breaking: `fit_division_camera` runs on the stack's shared robust machinery** (the owner's ruling (4), one
  schema). Its E-step is the posterior of the shared `StudentTUniformScoring` (keyword `scoring`, default
  `[fit_division_camera] scoring` read by `scoring_from_toml` with `problem = DivisionCameraProblem`, absent keys
  inheriting `[scoring.student_t_uniform]`); its loop is the posterior-weight iteration, `PosteriorIrlsMethod` /
  `PosteriorIrlsState`, of a `MixtureEmConfig` (keyword `mixture_em`, default `[fit_division_camera] mixture_em`
  read by `mixture_em_from_toml`, absent keys inheriting `[mixture_em]`), over the stack as the new public
  `DivisionCameraProblem` (its `refine!` the weighted, whitened `division_camera_step`). The private IRLS
  (`DivisionCameraIrls`, its state and its focal-change criterion) is removed. Removed keys and keywords: the
  `[fit_division_camera]` keys `outlier_halfwidth` (now the scorer table's) and `max_iter` (now the EM table's);
  the keywords `outlier_halfwidth` and `max_iter` are an `ArgumentError` naming the new form. The table keeps
  `ncoef` and `branch_audit_scale_multiple`. The `max_iter = 0` form (iteration 0 alone) is gone: the EM runs at
  least one iteration; the seeded step alone is `division_camera_step(N, radial_cameras, views; whiten_at =
  focal_seed)`. Results: every test and golden fit, and every stack of the MC calibration item (e), within 5e-13
  relative of before (4e-12 in the MC), the same iteration counts, branch decisions and gate statistics; the
  difference is rounding (the shared residual block squares the whitened norms the solve returns squared).
  Downstream: a caller's `outlier_halfwidth = h` becomes `scoring = scoring_from_toml(Dict("type" =>
  "student_t_uniform", "outlier_halfwidth" => h); problem = DivisionCameraProblem)`.
- **New: a selectable stop rule of the posterior-weight EM, `stop`** (`STOP_TAGS`, a required key of the EM table,
  defaulted in configs/default.toml only): `"no_improvement"` (`NoImprovementStop`, the incumbent's cost —
  under `keep_model` its NLL at `tol` — returning the incumbent; `[mixture_em]`'s and the RANSAC local
  optimization's rule, unchanged bit for bit) or `{ type = "parameter_change", rtol = … }`
  (`ParameterChangeStop`: the relative change of the problem's `change_parameters`, a contract generic,
  returning the LAST iterate — for a fixed-point iteration that re-linearizes its residuals each iteration, where
  no cost is comparable between iterations; `StopWhenParameterChangeLess`). `MixtureEmConfig` gains the field
  (positional order `model_update, nuisance, stop, max_iter`) and `PosteriorIrlsMethod` a third, `stop`
  (`PosteriorIrlsMethod(ws, config::MixtureEmConfig)` builds the EM's). The incumbent rule was measured on the
  division camera and rejected: it stopped the contaminated stacks at their second iteration, f 2 % off, and
  diverged 79 of 100 stacks at 8 % gross outliers (0 before).

- **New: the Student-t scorer's table, its priors required keys** (the owner's ruling (c)). `scoring_from_toml` reads
  VisualGeometryToolkitCore's `StudentTUniformScoring` (moved there from RANSACScoringDoneRight):
  `{ type = "student_t_uniform", outlier_halfwidth = h, scale_prior = "jeffreys" | "ig" (alpha0, beta0),
  label_prior = "flat" | "profiled" | "beta" (alpha, beta) }`. The stack's default priors (Jeffreys, flat) live in
  `configs/default.toml`'s new `[scoring.student_t_uniform]`, the one defaults place: a key the table leaves out
  inherits it there, as a strategy's keys inherit `[local_optimization.<type>]`; nothing is defaulted in code. A
  prior's parameters are required with it and refused with another. `config_dict` writes both priors, and reads back.

- **Faster: `refine_camera_and_poses`' residual blocks read their variables as concrete types** (the problem's
  variable vector holds a Union; each block asserts its camera chart's and pose charts' types), so the block's
  residual and ForwardDiff Jacobian no longer box every variable: a warm 3-board, 6-view refine (756
  correspondences) allocated 22 MB, now 17 MB. Core's restricted camera chart (`model` of a `SubsetManifold` of a
  `ParameterManifold`, 128 B a call) and `reprojection_error` (32 B) still allocate per evaluation.
- **New: `scoring_from_toml(table; problem, section, tags)`**, the scorers' TOML reader on the local optimization's
  schema (the owner's one-schema policy): `{ type = "msac", threshold = 3.0 }` through a scoring registry
  (VisualGeometryToolkitCore's `SCORING_TAGS`, or a downstream merge), every key required, unknown keys refused;
  `config_dict` writes a scorer at its threshold back. A downstream scorer adds its method of
  `scoring_from_toml(T, table; problem, section)` (a contract generic).
- **New: a robust refine, `refine_camera_and_poses(…; robust, scale)`** (the owner's one-schema policy): `robust` takes
  the RANSAC local optimization's own strategies, `Irls{Shape}` and `Triggs{Shape}` with Core's loss shapes and a
  `scale_multiple` (or an absolute `loss_width`), read by the same TOML reader (`local_optimization_from_toml`). From the
  least-squares estimate, Triggs runs one robustified LM and Irls weighted solves, at the loss width the strategy's
  multiple of a FROZEN scale gives: the caller's `scale`, else Core's Student-t scale of the least-squares rows
  (`partition_student_t`). No new loss, strategy or scale rule. A strategy without a width of its own (it would follow a
  scorer's threshold), or one that needs a RANSAC consensus set, is an `ArgumentError`. The metadata adds
  `residual_norms`, `weights` (ρ′), `scale` and `loss_width`. `robust = nothing` (the default) is the least-squares
  refine bit for bit. Both forms (one board, several boards); parametric cameras.

- **`SimFitPP`'s defaults are the TOML's** (robust-schema audit): its keyword defaults (`alpha`, `max_iter`, `ftol`,
  `train_fraction`, `min_loss_width`, `max_loss_width`, `dg`) read the new `[simfitpp]` table of
  configs/default.toml through `_dflt` (the reference's values, unchanged); the completeness test holds the table to
  the struct's fields.

- **The division camera's branch audit trims through the stack's loss** (robust-schema audit): `_branch_residual`'s
  two trimmed depth refits keep the rows inside a TLS loss at `scale_multiple` × σ̂ (σ̂ Core's `noise_sigma` of the
  lift's residual norms, codimension 2), the multiple the new `[fit_division_camera] branch_audit_scale_multiple`
  (3·√chisq_median(2), three medians), in place of the private cut `9 × median(r²)`. The held posterior was not
  taken: the audit exists for the views whose inliers the posterior has rejected. Every branch decision of the suite
  is unchanged (91 audits replayed, 14 of them switches; 356 of 364 candidate scores bit-identical, the rest within
  4e-15 relative). fit_division_camera's posterior EM is untouched.

- **The radial homography's lifted seed reads its gate from the TOML** (robust-schema audit): `lift_init` of a
  plain-homography hypothesis seeds k on the correspondences inside a TLS loss at `scale_multiple` × σ̂ (σ̂ Core's
  `noise_sigma` of the plain-H reprojection norms, codimension 2; the multiple the new table
  `[pipelines.radial_homography.lift_seed]`, 3·√chisq_median(2) — three medians, the former private `3 * median`).
  The scorer's decision point was not taken: the gate is relative to the hypothesis' own residuals, not an absolute
  width. The partition equals the former one on the test scenes (to rounding of the multiple).

- **Breaking: `fit_linear`, `fit_rotation` and `fit_rotation_averaging` take the stack's one robust-estimation schema,
  an `Irls{K}` strategy** (`local_optimization = Irls{HuberShape}(…)`; owner policy, robust-schema audit). Their
  private keywords `loss`, `scale_multiple` and `max_iter` are gone (a `MethodError`): the loss is the strategy's `K`,
  the iteration cap its `max_iter`, the width its width mode — `scale_multiple = m` (m·σ̂ in the loss's currency,
  `plain_scale_multiple`: a Geman–McClure or Cauchy multiple is now a half-weight depth, `m_old =
  decision_width(shape, m_new)`), `loss_width = w` (new: an absolute width) or none (the shape's efficiency
  constant at the fit's codimension, as before; a fit has no scorer to follow). The width resolves through
  `lo_loss` (Core's `loss_at`) at the fit's σ̂. TOML: `[fit_linear]`, `[fit_rotation]` and
  `[fit_rotation_averaging]` replace `loss = "huber"` and `max_iter` with `local_optimization = { type = "irls",
  loss = "huber", max_iter = … }`, read by `local_optimization_from_toml`; `tol` stays. The private weight step
  `_irls_weights!`/`_irls_loss` is replaced by one that resolves the strategy (`_fit_weights!`). Results are
  bit-identical to the previous release (15 reference calls: every loss, width and iteration cap, the estimate,
  the counters and the metadata compared with `isequal`).

- **New: board poses in `refine_camera_and_poses(camera, poses, board_poses, views; held_boards, held_views)`** (owner
  decision 20): several rigid boards, each board → world pose a variable of the same bundle (one more pose chart of the
  same NLLSsolver problem and assembler as the camera and the view poses), the correspondences keyed by
  `(view, board)`. The gauge of each connected component of the view–board graph is fixed exactly by a held pose (by
  default its first board; `held_views` holds a view instead), no pin and no prior; a component without one is an
  `ArgumentError`. The single-board refine is the same bundle with one held identity board. CaliBlobs' own refine
  moves onto it.
- **Breaking: `fit_camera(SplineLens, …)`'s forward fields are one nested `forward`** in its metadata family:
  `family.forward` is `(; spacing, counts, λ, outer_iterations, max_px, max_px_edge, rms)`, or `nothing` with
  `forward = false` (seven `nothing` fields before: `spacing`, `counts`, `forward_λ`, `forward_outer_iterations`,
  `forward_max_px`, `forward_max_px_edge`, `forward_rms`). The refine's own `forward_max_px` metadata is unchanged.
- **Changed: `fit_camera` and `pspline_grid` read every camera source's quadrature rays and held-out Jacobians
  through Core's batched `backproject` / `backproject_with_jacobian` on `device`** (a parametric source ran as a host
  map, and its Jacobians always did). No per-lens-type branch; values unchanged on the CPU.
- **New in `synthetic_scenes()`: `EpipolarScenes.box_point_far(rng)`**, the wider, farther box of the stereo pixel
  scenes, which this package's F tests and LocalOptimizationDoneRight's problem arms each spelled as `_box`.

- **Tests: the call set's timed runs are call_set.jl's too** (`call_set_size`, `run_call_set(call, pairs)`,
  `time_call_set(call, pairs)` and `call_set_arm(make, pairs, reps)`, an arm as the bench record measures it): the
  timing benches of this package and LocalOptimizationDoneRight (whose accv2026 bench restated `run_set`/`time_set`)
  build their arms on them.

- **Tests: the recorded LO call set has one reader, test/lo_timing/call_set.jl** (`CALL_SET_FIXTURE`,
  `read_fixture`, `pool_csponds`, `problem_of`), which this package's timing bench and LocalOptimizationDoneRight's
  include from `pkgdir(VisualGeometryToolkitEstimation)` (the latter carried its own copy of the reader and of the
  fixture file).

- **New in `synthetic_scenes()`: `EpipolarScenes.contaminated_pixel_pairs(rng, n; planar)` and `PIXEL_PAIRS_K`**: the
  contaminated two-view pixel scene of the block-coordinate-descent `Recorded` tests (a homography scene with
  `planar = true`, else F/E; 40 % gross outliers), which LocalOptimizationDoneRight's recorded-BCD test restated as
  `two_view`.

- **New in `synthetic_scenes()`: the scene builders downstream tests restated** (LocalOptimizationDoneRight's
  accv2026 test_problem_arms.jl copied them from this package's tests): `PoseScenes.lens_board_scene(rng, camera, R,
  t; σ, n_out)` (the absolute-pose board through a distorting lens), `DivisionBoards.radial_board(rng; f, k, n_out, σ)`
  with `RADIAL_BOARD_FRAME`/`RADIAL_BOARD_CENTER` (one board for the radial camera), a new family `RadialScenes`
  (`RADIAL_HOMOGRAPHY_FRAME`, `radial_homography_truth(k_norm)`, `radial_homography_pairs(rng, model; n_in, n_out, σ)`),
  `Contamination.contaminated_line(rng)` (the contaminated line problem and its seed), and `EpipolarScenes.box_point`
  takes its box as keywords (`width`, `height`, `near`, `far`; the default box unchanged). Every draw is in the order
  the private copies drew it, so the pinned tests keep their values; Contamination now loads first (the other
  families build on it).

- **Text: LocalOptimizationDoneRight's strategy registry is `STRATEGY_TAGS`** (renamed from `LO_TAGS` in its 0.9): the
  `scale_multiple = "cross_validated"` refusal of `local_optimization_from_toml`, its docstring, the guides and
  CLAUDE.md name the merge `merge(VisualGeometryToolkitEstimation.OPTIMIZATION_STRATEGY_TAGS, LocalOptimizationDoneRight.STRATEGY_TAGS)`.
- **Breaking: a SplineLens refine's gauge is fixed by its parametrization, and only the live controls are variables.**
  `refine_camera_and_poses` on a SplineLens camera held its rotation and scale gauges with zero-cost pin blocks and its
  unread coordinates (pad slots, absent nodes, nodes no row reads) with anchor rows `coordinate − guess`. Now each patch
  variable is Core's `restrict` of its chart to its live controls' coordinates (a static index: NLLSsolver assembles its
  system from statically sized blocks; a block's patches are ordered and typed by their restriction, so the compiled
  block types stay few; a patch with none is no variable), the
  view holding the rotation gauge has a translation-only pose chart and the scale node no log-scale coordinate; a block
  reads only the 2 × 2 to 3 × 3 patches its window lies in. The patch `offset` layout knob is gone. The spline metadata
  loses `cost_before_gauge`, `cost_after_gauge` and `anchor_cost` (each an invariant the parametrization now guarantees);
  `cost_start` is NLLSsolver's start cost of the joint solve. The estimates agree with the pinned form to the solver's
  tolerance (3-view fixture: controls within 3e-7 under GCV, 1e-8 at β = 1e-8; GCV's β to 1e-5 relative; the noisy GCV
  case to 2e-11), and the point-does-not-project condition travels as a status, stated once at the public boundary.
- **Fixed: GCV's start solve cut short by `max_time`** returned the β = 1 estimate with the searched β and tr H in its
  metadata; it now reports β = 1, no curve and no tr H. **Fixed: `windows_settled`** was `true` for a solve cut short by
  `max_time`, whose windows were never rebuilt; it is `false`.
- **Faster: a SplineLens refine's rebuilds.** A rebuild with its weight given forms no unit weight (the data's
  Gauss–Newton diagonal and the Δ³ operator's mean eigenvalue, a sparse QR); the correspondences' projections that
  build each problem run batched on the device (Core's projection kernel), a rebuild's warm-started at the last build's;
  a block's projection solve is reused between NLLSsolver's trial cost and its linearization at the same point; its
  gradient is lazy like its normal matrix, and its tangents are formed only for the controls it reads.
- **Breaking: `gcv_curve` loses its `hold` keyword** (both forms; the refine's anchor rows were its only user). The rows
  form past `exact_max` now drops the parameters nothing reads, as the pencil already did (it threw "not positive
  definite" on one), and factors its sparse matrix with one symbolic analysis for every λ. Both forms share one pencil
  curve.
- **Internal: dispatch and the graph's own refusal.** `fit_camera`'s decentering reads Core's `RadialSymmetry` trait by
  dispatch (was an `isa` branch); `fit_rotation_averaging` refuses a disconnected graph through `require_connected`,
  which names the components.
- **Internal: Core's primitives.** `fit_camera`'s spacing search counts its nodes with Core's `_node_counts`, a
  source ray's off-axis angle is Core's `angle_between`, SIMFIT++'s naive σ² divides by Core's `chisq_median`; the
  full-lattice Δ³ operator's mean eigenvalue (a sparse QR) is formed once per lattice size, not at every spacing tried.
- **Internal: one rows-and-Jacobian assembler.** The three refines' stall postconditions (the parametric and spline
  camera refines, `refine_robot_world_hand_eye`) read Core's `nlls_rows_and_jacobian`; the refines share one input
  contract (`_pose_charts`, `_correspondence`, `_plain_pose`).

- **New: `synthetic_scenes()`** (public, not exported; a Test extension, `using Test` loads it): the stack's shared synthetic
  test scenes, the module whose families `EpipolarScenes`, `HomographyScenes`, `PoseScenes`, `DivisionBoards`,
  `P3PScenes`, `Cameras` and `Contamination` export their seeded builders (`calibrated_pairs`, `stereo_pixel_pairs`,
  `homography_pairs`, `frustum_point`, `board_camera`, `noisy_board_views`, `p3p_scene`, `contaminated_pairs`, …). They
  were this package's private test setups, which LocalOptimizationDoneRight's paper tests copied; every stack package's
  tests now draw from the one definition (the package's own setups re-export them). The draws are unchanged.
- **Internal: one guarded entry for every `find_*` / `refine_*`.** The minimal-sample guard each entry point restated
  (`_holds_minimal_sample(P, n) || return _too_few(P, n)` before its pipeline) is `_guarded_ransac` /
  `_guarded_refine`; the two pose refines, whose result is relabelled, keep the guard at their call. A view graph's
  loop and orientation angles are `Rotations.rotation_angle` (was `‖log R‖` by hand).
- **Internal: one posterior support-and-rms rule.** The EM fits (`fit_residual_mixture`, `fit_division_camera`)
  restated the `find_*` results' rule for posterior weights (a weight below eps stored as an exact 0; `n` the support,
  `rms` the weighted root mean square over it); all three call `_posterior_support_rms!`. `n` and `rms` are unchanged
  bit for bit on every fit of their tests. One edge case follows the `find_*` rule: a NaN posterior (none arises on
  finite data) is now counted in an EM fit's `n` and makes its `rms` NaN, where the fits' own helpers left it out.
- **Fixed: too few data refuses the keywords enough data refuse.** Below a minimal sample, a `find_*` / `refine_*`
  accepted any keyword and returned the `:no_model` result. The too-few path is now the pipeline itself (run on
  `_TooFew{P}(n)` in place of the problem), so a retired keyword (`local_optimization`, a refine's
  `local_optimization_strategy`), a width keyword (`threshold`, `outlier_halfwidth`) or an unknown one raises the same
  error with too few data as with enough.
- **Internal: one IRLS weight step.** `fit_linear`, `fit_rotation` and `fit_rotation_averaging` each restated the same
  reweighting (σ̂ = median/√χ²_d-median, the loss deployed at σ̂², its weights times the prior) with only the
  codimension differing; they share `_irls_weights!`, whose σ̂ is Core's `noise_sigma`. The results are unchanged bit for
  bit.
- **Docs: `Triggs`'s Huber second derivative.** ρ″ is zero inside the width only; in the tail it is `−w/(2s^{3/2})`,
  as Core's `loss_robustifier` gives it, so the Triggs term corrects the tail (the docstring said zero everywhere).
- **New: SIMFIT++ loss-width estimation, moved from RANSACScoringDoneRight** (Edstedt, "Less Biased Noise Scale
  Estimation for Threshold-Robust RANSAC", CVPRW 2025; a step-for-step port of github.com/Parskatt/simfitpp):
  `SimFitPP` (the reference's defaults), `simfitpp_loss_width(fit, residuals_sq, n, initial_loss_width, cfg; ...)`
  over a caller's estimator callbacks and `simfitpp_select` on a pool's residual matrix or a `PoolPair` (pixels in,
  pixels out) are exported; `unbiased_median_variance` (the reference's `UnbiasedMed`, σ²) and `with_residual_unit`
  are public. The train split's MSAC-best pool model is scored by Core's threshold `score!`, bit for bit the sum
  RANSACScoringDoneRight's copy computed. New dependency: Distributions (the χ² noise model). The stack's dependency
  allow-list gives RANSACScoringDoneRight Estimation, its consumer.
- **Fixed: a SplineLens `refine_camera_and_poses` always returns.** Its blocks hand NLLSsolver their linearizations
  through Core's `finite_linearization` (a non-finite one made NLLSsolver 5.3.2's damping loop spin: a fixed
  `penalty = 1e-9` on noisy detections ran > 60 min on dgx01), its rebuild rounds are a bounded loop, and a lattice
  that folds where a point projects (the backward's Jacobian exactly singular) raises the not-projected error, naming
  the fold, instead of being linearized.
- **Compat: NLLSsolver ≥ 5.3.3** (NLLSsolver#68: the damping loop stops at a non-finite step).
- **Breaking: a view-graph edge's weight and transform are Core's `weight_of` and `value_of`** (the private
  `_edge_weight`/`_relative` are gone; an edge without `:weight` still weighs 1). `fit_rotation_averaging`'s spectral
  seed hands Core's `spectral_rotation_averaging` the live (weight > 0) `Attributed` edges directly.
- **Breaking: `PosteriorIrlsState.best` is Core's `Attributed(θ, (; cost))`**, formerly an `Incumbent`.

- **New: view graphs.** `ViewGraph` (frames and their verified pairs, Graphs.jl underneath; an edge is the pair's
  relative transform or Core's `Attributed(transform, (; weight))`, a bare transform weighing 1) with
  `spanning_tree`, `chain`, `filter_cycles` (Theia's rule: an edge stays when one of its triangles closes to `tol`),
  `rotation_loop_angle` and `filter_by_orientation`; `ObservationGraph` (frames × what they observe) with
  `components` (largest first) and `covisibility(og; side)`, whose edges are `Attributed(shared, (; weight))`.
- **New: `filtered_rotation_averaging(vg; cycle_tol, orientation_tol, kwargs...) -> (; fit, graph)`**: the cycle
  filter, the averaging, the orientation filter and a refit, tolerances in radians.
- **Breaking: `fit_rotation_averaging(relative; loss, scale_multiple, max_iter, tol, seed)`** takes a pair's weight
  from its edge (`Attributed(R, (; weight))`) and no positional prior or `j_from_i` keyword; it also takes a
  `ViewGraph`. `seed = :spectral | :spanning_tree | Dict`, and every seed is re-gauged so the first sorted frame is the
  identity. The per-edge IRLS weights are the metadata's `irls_weights`.
- **`fit_camera`'s warning of a source's non-radial terms reads Core's `RadialSymmetry` trait** (a lens type
  declared `RadiallySymmetric()` is not measured for decentering); `_decentering` still measures the magnitude.
- **Breaking: `fit_camera(SplineLens, source, region; tolerance, grid_size = nothing, forward = true)`** fits ONE
  camera: a `CameraModel` with a `SplineLens`, its K the source's own (skew 0). Its backward spline is the P-spline
  of Core's full-image lattice (`spline_lattice`) on the source's rays at x = K⁻¹u — at `grid_size` when given, else
  at the lattice the spacing search chooses to `tolerance` (the held-out direction error in pixels, as before). A
  SplineLens source's backward is kept exactly and only the forward is fitted. Its forward spline (`forward = true`)
  is a `ChartSpline{2}` on the equidistant chart about ẑ (Core's one derivation, `_forward_chart`), fitted to the camera's own rays by the same
  solve and the same spacing search, to `tolerance` in pixels of the held-out round trip; the camera then projects
  through it. The metadata `family` is the union of the old central grid's and the old forward map's records
  (`λ, grid_size, stride, outer_iterations, n_held_out_dropped, tolerance`, then `spacing, counts,
  forward_λ, forward_outer_iterations, forward_max_px, forward_max_px_edge, forward_rms`, `nothing` without a
  forward). It replaces `fit_camera(CentralGenericModel, …)` and `fit_camera(SplineProjection, …)`, both deleted. A
  0.8 `SplineProjection`'s spline is not a valid forward (its chart is about the region-centroid ray, the forward's
  about ẑ): refit with `fit_camera(SplineLens, …)`, never reuse it.
- **Breaking: `fit_camera(NoncentralSplineModel, source, region; tolerance, grid_size = nothing)`** replaces
  `fit_camera(NoncentralGenericModel, …)`: the same lines, anchor and one solve, returning a `NoncentralSplineModel`
  (its directions and points `ChartSpline`s over the K-normalized plane).
- **Breaking: `pspline_grid(SplineLens | NoncentralSplineModel, source, region, grid_size)`** replaces the
  `CentralGenericModel`/`NoncentralGenericModel` forms (a SplineLens camera without a forward, or the non-central
  model).
- **Breaking: the spline targets take a `BoundedCamera` source only** (the lattice is laid over its image): a
  non-central source is `BoundedCamera(model, Size2(w, h))`, and a function of the pixel is no longer a source — build
  its SplineLens camera with Core's `CameraModel(SplineLens, f, size)` (which gauges its K) and fit that, which keeps
  its backward and fits its forward.
- **Breaking: a function of the pixel goes through `CameraModel(SplineLens, f, size)`**: its backward is Core's
  quasi-interpolant at the default lattice (`init = :quasi_interpolate`), and `fit_camera(SplineLens, …)` keeps that
  backward exactly and fits only its forward. The P-spline backward fitted to `tolerance` from a bare function of
  the pixel is gone (a camera source still gets it).
- **`fit_camera(L, source, region)` takes a SplineLens camera** (a `CameraModel` or a `BoundedCamera`): a gauge K has
  no radial profile of its own lens, so the regression samples the camera's rays on the image over the region (each
  pixel's view angle and normalized radius, the `:image` density; another `weight` is an `ArgumentError`) — the route
  VisualGeometryToolkitIO's exporters name for a SplineLens camera, which has no OpenCV/COLMAP form.
- **`fit_camera(SplineLens | NoncentralSplineModel, …)` and `pspline_grid` take `device = default_device()`**: the
  KernelAbstractions backend of a SplineLens source's batched back-projection (the rest of the fit runs on the host).
- **Breaking: a spline fit's `grid_size` is `(columns, rows)`** everywhere — the keyword, `pspline_grid`'s argument and
  the metadata's `family.grid_size` — Core's `grid_size(m)` order (a fit once reported `(rows, columns)`).
- **`fit_camera`'s P-spline weight is in the stack's one convention**: `λ = β·penalty_scale(tr AᵀA, nodes, m̄)` with
  β = 3e-7 (`_PSPLINE_BETA`) and m̄ the Δ³ operator's mean positive eigenvalue (≈ 31 on a 12 × 10 lattice, → 40 on
  large ones), in place of `1e-8·mean(diag(AᵀA))`: λ is 3e-7/m̄ ≈ 0.75–1 × the former one, so the fitted lattices
  move within the fit's tolerance (the metadata's `family.λ`, formerly `penalty`, and `forward_λ`, formerly `forward_penalty`).
- **New (public, not exported): the stack's one generalized cross-validation of a penalty weight** — `gcv_score(n, rss,
  dof)`, `gcv_curve(G, h, rr, Q, q, n; hold)` and `gcv_curve(J, r, D, c; hold, exact_max = 3000, probes = 64, seed)`
  (the closed-form GCV curve of one penalized least squares, and its solution `y` at each λ: ONE generalized eigendecomposition of the pencil
  `(DᵀD, JᵀJ + RᵀR + DᵀD)` up to `exact_max` parameters, else per λ a sparse Cholesky and a Hutchinson trace from a fixed
  seed; `hold = R` rows that are in the system but not data; no ridge: a gauge is refused, `ArgumentError`),
  `gcv_select(score, scale; log10_bracket, points)` → `(; β, λ, gcv, rss, dof, log10_β_bracket, at_bracket_end)` (a
  coarse scan of log₁₀ β from the top down, then Brent's method through Core's `grid_brent_minimum`, a least value at
  a scan end refined on its one interval; `at_bracket_end` when the result lies at the end) and
  `check_penalty_weight(w, what; allow_nothing = false)`. The weight's normalization, `penalty_scale` and
  `mean_positive_eigenvalue`, is Core's (VisualGeometryToolkitCore 0.9; not re-exported here). Moved from
  RadiometricCamera's linear solves (its `_gcv_curve`, `gcv_select`, `_brent_minimize`, `_mean_positive_eigenvalue`,
  `_check_penalty_weight`: its copies go when it adopts these); `refine_camera_and_poses` on a SplineLens camera uses
  them too.
- **`refine_camera_and_poses` refines a SplineLens camera's controls with its poses, K frozen** (bit-identical): the
  present nodes' backward controls, any norms (a `fit_camera` lattice, a quasi-interpolant), each `c = e^ℓ·D` its
  direction on its sphere (Core's `ControlPatchManifold`) and its log-scale, grouped into 2 × 2 patches (NLLSsolver's
  10-variable block cap); one block per correspondence on its window's 3 × 3 patches and its pose, its Jacobian
  analytic by implicit differentiation of the projection solve at x* (Core's `_solved_projection` and
  `_projection_jacobians`: no ForwardDiff reaches the solve); a scale-free third-difference penalty over the present
  nodes (Core's `difference_rows`, each row divided by the mean control length of its own 4 nodes, its denominator in
  the analytic Jacobian), weighted by the stack's normalized β (`λ = β·energy/N/m̄`, the data's Gauss–Newton energy per
  direction coordinate and the Δ³ operator's mean positive eigenvalue; Core's `penalty_scale`) set by `penalty`:
  `:gcv` (the default) chooses β by generalized cross-validation, `GCV = n‖r‖²/(n − tr H)²`, of the refine's
  linearization: ONE nonlinear solve at β = 1 (the bracket's top, where no weakly held node swings), the GCV curve of
  its Gauss–Newton step for every λ from one decomposition (`gcv_curve`: the pencil up to 3000 coordinates, else a
  sparse Cholesky per λ and a 64-probe Hutchinson trace with a fixed seed; the gauge's held coordinates removed, the
  anchors a hold), `gcv_select` over 1e-12…1 (one β a decade, then Brent's method), then ONE final solve at the chosen
  β from the linearization's Gauss–Newton step there (two full solves in place of the per-weight search's 13–17), a number fixes β (GCV off; a small one that lets noisy data swing a
  node until a correspondence no longer projects is an `ArgumentError` naming `:gcv`), and `0` or `nothing` turns the smoothness off (the nodes no correspondence's window reads then held at their guesses); the
  poses refined alone first, then the directions with the scales held exactly (a directions-only patch variable, no
  weighted rows), then everything; the blocks rebuilt at the
  estimate until every window is its own; the gauge (the rotation and the common scale, both exact symmetries)
  held exactly during every solve (the first view's rotation and one node's log-scale get the step 0, no cost row,
  so the normal matrix is full rank), and the estimate moved after the solve, in one step, to the canonical
  representative (the lens axis onto ẑ, the roll putting the x-derivative at x = 0 in the xz plane, the live
  controls' mean length the guess's; the cost unchanged). `result.spline` carries the weight `β` and `λ`,
  the GCV curve `[(; β, λ, gcv)]` (every weight evaluated), whether its minimum is a bracket end (`gcv_at_bound`),
  tr H (`effective_dof`) and the present nodes no row reads
  (`n_nodes_unrefined`). `free` is `(:controls,)` or `()` (the
  poses alone). A forward spline is dropped and, with `refit_forward = true` (the default), refitted by
  `fit_camera(SplineLens, …; tolerance = forward_tolerance)` over the camera's imaged region (a `BoundedCamera` then
  required). Correspondences detected on an absent window are dropped and counted, and those not projected within a
  cell of one counted apart. `CameraPosesRefineMetadata` gains a fifth field, `spline` (`nothing` for a parametric
  camera; a positional construction now takes it). Every camera argument may be a `BoundedCamera` of a `CameraModel`
  (the estimate comes back bounded alike). CPU (NLLSsolver); a correspondence block hands NLLSsolver its rank-2 normal
  matrix lazily (`computecostgradhess`), not as a dense 114 × 114 matrix.
- `fit_camera(L, …)` warns about non-radial terms only when Core's type-level radial-symmetry test flags the lens; the
  decentering norm is the warning's magnitude (a symmetric `∘` composition is no longer measured as decentered).

## 0.8.0 (2026-11-09)

Needs the VisualGeometryToolkitCore release with `RadialHomography{T, N}` (its
`RadialHomography{T, 1}` is a TypeError on VisualGeometryToolkitCore 0.5.x).

- **Breaking: `RadialHomographyProblem` is over `RadialHomography{T, 1}`**
  (`RadialHomography{T}` is a UnionAll in VisualGeometryToolkitCore now; the
  RANSAC workspace's model placeholder needs a concrete type). The problem and
  its results are unchanged bit for bit.
- **Breaking: `division_coeffs` is VisualGeometryToolkitCore's function.**
  Estimation adds its `DivisionCameraState` method to it and no longer declares
  a public `division_coeffs` of its own, so a module that loads both packages
  sees one generic (`VisualGeometryToolkitCore.division_coeffs(state)` works;
  `using` both no longer conflicts).
- **`refine_radial_homography` takes `RadialHomography{<:Any, 1}` only**: an
  `N > 1` model is a `MethodError` at dispatch.
- The division-camera solve eliminates the per-board pose blocks by an arrow
  (Schur) solve over blocks of any static size, each factored once by
  Cholesky; the camera's one-coefficient solve is unchanged bit for bit (a
  golden fixture pins it). A block whose `D` has a non-finite entry is left out
  like one that is not positive definite (its pose NaN), and the blocks may be any
  `AbstractVector`.
- The radial-homography extent gate calls VisualGeometryToolkitCore's public
  `radial_in_front` (no private names of another stack package).

## 0.7.0 (2026-11-07)

### Breaking

- **`fit_residual_mixture(distances, scoring; …)`**: the input is the held model's DISTANCES (`≥ 0`, what
  `mahalanobis_distances!` fills); a negative entry is refused with an `ArgumentError` naming `abs` (it is a signed
  residual). The positional was named `residuals`.
- `RelposeBundleProblem` and `BearingPoseProblem` answer `whitened_residual` (the bundle's: the reprojection
  distance signed by the epipolar constraint's side; the bearing pose's: the whitened tangent 2-vector), and the
  conformance suite runs `test_constraint_problem` on both. `RotationProblem`'s hemisphere gate is on the residual
  (`(Inf, Inf)` for an antipodal pair; its distance is Core's default norm). `RadialHomographyProblem`'s residual
  is the reprojection offset in target pixels — the whitened residual, since the problem admits only exact (or
  plain) sources and plain targets — and, out of field, points `OUT_OF_FIELD_RESIDUAL` along the target's radial
  direction (its norm the distance's constant), no longer along x.
- The instance fallback `codimension(p::AbstractRansacProblem)` is deleted: VisualGeometryToolkitCore's
  `codimension(p::AbstractConstraintProblem) = codimension(typeof(p))` answers every problem.
- The chart LM's Sampson rows are VisualGeometryToolkitCore's `weighted_whitened_residuals!` /
  `weighted_whitened_jacobian_rows!` (Core's `whitened_*` are now unweighted); the rows are bit for bit unchanged.
- `fit_camera`'s P-spline penalty is Core's `difference_rows((ny, nx), 3)` (`DᵀD` identical, entry for entry), its
  direction chart Core's `equidistant_chart` (the same basis rule), and the relative-pose bundle's points Core's
  `Eliminable`; the private `_third_difference` and the bundle's own point wrapper are deleted.

- **`RansacWorkspace` takes its storage eltype as an optional LEADING
  positional** on every form, as the stack's signature rule places a type
  argument in a non-mutating call:
  `RansacWorkspace([T = Float32,] problem, scoring[, local_optimization])`,
  `RansacWorkspace([T = Float32,] P, n_max, scoring[, local_optimization])` and
  `RansacWorkspace([T = Float32,] P, n_data)`. The keyword `T` of the
  `(P, n_max, scoring[, lo])` form and the trailing positional `T` of the
  `(P, n_data)` and `(problem, scoring[, lo])` forms are removed, with no
  deprecated path: an old call is a `MethodError`. Migrate
  `RansacWorkspace(P, n, sc, lo; T = Float64)` to
  `RansacWorkspace(Float64, P, n, sc, lo)`, `RansacWorkspace(P, n, Float64)` to
  `RansacWorkspace(Float64, P, n)`, `RansacWorkspace(problem, sc, Float64)`
  to `RansacWorkspace(Float64, problem, sc)` and
  `RansacWorkspace(problem, sc, lo, Float64)` to
  `RansacWorkspace(Float64, problem, sc, lo)`. Calls without an eltype are
  unchanged.
- **The RANSAC protocol rename of VisualGeometryToolkitCore 0.7** (its
  changelog states it): every problem's per-point scalar is the Mahalanobis
  DISTANCE (`≥ 0`), computed by `mahalanobis_distances!(d, problem, model)`;
  scores are bit for bit unchanged. The problems' Jacobian-free overrides of
  the old `whitened_residual` hook — `AbsolutePoseProblem`,
  `BearingPoseProblem`, `RadialHomographyProblem`, `RotationProblem` (behind
  its hemisphere gate) and `RelposeBundleProblem` — are now
  `mahalanobis_distance` methods. `EssentialProblem`'s signed Sampson
  override stays `whitened_residual`, the signed residual, and
  `RadialHomographyProblem` gains a `whitened_residual` (the 2-component
  reprojection offset; out of field `(OUT_OF_FIELD_RESIDUAL, 0)`, whose norm
  is the distance's). `BoundedProblem` forwards `mahalanobis_distances!`,
  `residual_context`, `mahalanobis_distance` and `whitened_residual` to its
  inner problem.
  `DivisionCameraState`'s field `sq_residuals` is `sq_distances`
  (`board_sq_residuals(state)` is unchanged). `fit_residual_mixture`'s held
  residuals are scored as given; their square is what the mixture reads.

## 0.6.1 (2026-11-06)

VisualGeometryToolkitCore 0.6 (compat `"0.6"`).

- A pose is converted to the problem's model type once, where refinement and
  local optimization start; any other model type is refused.
- `fit_camera` reports a non-finite focal scale as `:solve_failed`.
- The spelled-out `CovMat` types follow Core 0.6's `CovMat{N, T, M}` (a
  static matrix held, full, diagonal or isotropic).

## 0.6.0 (2026-11-04)

- **`fit_camera(T, source, region; …)`: one model-to-model regression** —
  the camera model of type `T` regressed onto `source` over `region` (Core's
  `imaged_region`, an `Ellipse`, a `Rect`, their `∩`), minimizing the
  integrated squared pixel error of the round trip; `FitResult{…,
  CameraFitMetadata}` (`max_px`, `max_px_edge`, the region, and the family's
  own record; the round trip's rms is the result's `rms`). Only the lens
  family takes a `weight` (the spline and grid targets' quadrature is on the
  image). The target type selects the family:
  - a lens family `L` (`fit_camera(L, model, region; weight)`): what
    `fit_lens` did, its radial profile's exact 1-D reduction with the density
    weighted by the region's share of each radius; on `fit_lens`'s cases it
    reproduces its parameters to 1.4e-9;
  - `SplineProjection` (`fit_camera(SplineProjection, source, region;
    tolerance)`): the forward map ray → pixel as Core's `ChartSpline` on the
    equidistant direction chart, penalized linear least squares (a P-spline,
    `λ = 1e-8·mean(diag(AᵀA))`) with its knot spacing searched — doubled, then
    bisected — to the largest whose held-out maximum meets `tolerance`
    (`:converged`; `:max_iterations` with what the finest spacing reached when
    it cannot). The search's fits are outer iterations, the metadata's
    `outer_iterations`; `iterations(result)` is 0;
  - `CentralGenericModel` (`fit_camera(CentralGenericModel, source, region;
    tolerance)`): a grid on Core's full-image lattice (a `BoundedCamera`'s
    extent or a grid source's image), the region restricting the quadrature
    only; the lattice spacing chosen by the same search (`grid_size` is not an
    input; the metadata records the chosen one), `:converged` or
    `:max_iterations`. The tolerance bounds the held-out direction error in
    pixels, the non-central target's metric (the fitted grid's direction
    against the source's, through the source's back-projection Jacobian): no
    seeded projection, so no solver floor reads an error as 0;
  - `NoncentralGenericModel` (`fit_camera(NoncentralGenericModel, source,
    region; tolerance)`): the same lattice search and penalized solve on
    the source's observation lines (a non-central grid, or any central source
    the central target takes), directions and points from one solve. Each
    line's point is its point closest to c*, Core's `nearest_point` of all
    the quadrature lines, so the points stay bounded for rays past 90°; they
    are absolute, in the source's frame, and c* is `metadata(r).family.center`.
    The tolerance bounds the held-out direction error in pixels (through the
    source's back-projection Jacobian); the line offset is reported as
    `max_offset`, `rms_offset`, `max_offset_edge` (metres). On a synthetic
    non-central fisheye to 97°, on a 40 × 40 lattice: 7.1e-4 px and 7.9e-9 m at
    most, against 0.39 px and 5.9e-6 m for sampling the source's lines at the
    nodes; `tolerance = 1e-3` chooses 26 × 26 (9.2e-4 px, 5.1e-8 m).
  The grid targets' held-out errors — the direction error and the
  non-central grid's line offset alike — skip a held-out pixel where the
  source's back-projection Jacobian is not finite (counted as
  `n_held_out_dropped`), as the quadrature skips non-finite samples. The
  `:image` density differentiates the source's radius exactly (ForwardDiff,
  one Dual evaluation per node, for `:image` only); the regression's target
  radii are the source's plain `projected_radius`, so a lens refitted onto its
  own family at its anchor has exactly zero residuals. A source that is
  neither a camera nor a function — any value with a batched `backproject` —
  is sampled as it is, and a function source is evaluated serially (a user
  function is not known to be thread-safe).
- **`pspline_grid(G, source, region, grid_size)`: the grid targets' one
  P-spline solve on a GIVEN lattice** (`G` a `CentralGenericModel` or
  `NoncentralGenericModel`, `grid_size = (columns, rows)` of Core's
  full-image lattice) — an algorithm name (one penalized least squares, fixed
  weights): no spacing search, no tolerance, `retcode = :solved`, the same
  `CameraFitMetadata` and held-out errors. `fit_camera`'s grid targets run it
  at every spacing they try, so at the lattice `fit_camera` chose it is
  `fit_camera`'s result.
- **Breaking: removed `fit_lens` and `LensFitMetadata`** (retired in
  `check_naming`). `fit_lens(L, model; max_radius_px = R)` is
  `fit_camera(L, model, Ellipse(pp, R, R, 0.0))` (a disc about the principal
  point), `max_view_angle = θ` the disc of radius `f·r(θ)`; the metadata's `s`,
  `θ_max`, `θ_source`, `clipped` are `metadata(r).family`'s `focal_scale`,
  `θ_max`, `θ_source`, `clipped`. `fix_focal` and `n` are gone (the focal
  rescale is always fitted; the quadrature has 129 nodes), and the `:inverse`
  direction has no successor (`SplineProjection` is the forward map). The
  `[fit_lens]` table of `configs/default.toml` is `[fit_camera]`.
- CoordinateTransformations joins the dependencies (the chart's `LinearMap`).

## 0.5.0 (2026-11-03)

- **Breaking: a failed RANSAC has no estimate.** `RansacEstimate{M, T}` is
  `FitResult{Union{M, Nothing}, RansacMetadata{T}}`: a search in which no
  hypothesis survived (`retcode === :no_model`, `converged` false) returns
  `estimate(result) === nothing`, not a `zero(M)` placeholder that a forgotten
  `converged` test read as a model (a zero homography, a point ellipse at the
  origin). `estimate(result)` of a RANSAC result is `Union{M, Nothing}` —
  Base's `findfirst` idiom; test `converged(result)` before reading it. A
  converged result has the same type. The other diagnostics of a failed search
  are kept (its trials, sample-acceptance rate, `quality = -Inf`, an all-false
  `inlier_mask`, `rms`/`sigma` NaN).
- **Breaking: too few points is the same failure.** Every `find_*` and
  `refine_*` given fewer data than a minimal sample returns that `:no_model`
  result with `iterations == 0` (sample-acceptance rate NaN, the mask as long
  as the data, in the supplied workspace's storage eltype), not a bare
  `nothing`: one failure shape, tested with `converged`. A caller's
  `find_*(…) === nothing` becomes `!converged(r)`.
- The metre and frame re-wrappers of the physical (unitful) and labelled
  `find_absolute_pose`, `refine_absolute_pose`, `find_hand_eye` and
  `refine_hand_eye` forms return a failed result unchanged (no estimate to
  read back in metres or relabel).

## 0.4.0 (2026-11-02)

- NLLSsolver ≥ 5.3.1: the relative-pose bundle always uses NLLSsolver's typed
  `OptimizeCache` (its internal `cache` keyword is gone; `schur = false` still
  forces the sparse LDL while upstream #60 is open).

- Follows VisualGeometryToolkitCore's Sampson layers: the essential problem's
  residual is `only(sampson_residual(E, f₁, f₂; M₁, M₂))` and the division
  lift's `‖g‖²` is `constraint(m, X, x)`.
- One Sampson path, ONE chart-rows method: every chart problem whose residual
  is its constraint's whitened Sampson residual — F, E, H, the circle, the
  radial camera and the rotation — descends VisualGeometryToolkitCore's
  `whitened_residuals!`/`whitened_jacobian_rows!` over its `cs` (its noise and
  keyword columns, the LM's √w as `sqrt_weights`), at the chart's model, along
  its `retract_jacobian`; the per-problem row methods and the epipolar stamping
  are gone (`_constraint_model(problem, chart, a)` is the one per-problem fact,
  the rotation's bearing transfer form).
- Breaking in results: **the homography's and the rotation's LM descend the
  exact rows** of the residual they are scored with — the algebraic constraint
  whitened by the endpoints' noise for H (an exact source: the transfer error),
  the bearing transfer form for the rotation — with the whitening re-evaluated
  at every iterate and its derivative carried, instead of a transfer whitening
  frozen at the chart's anchor (a different function away from the anchor,
  whose fixed point is not the Sampson cost's minimum). Measured: H's refined
  models move ≤ 1.3e-5 relative (Frobenius, unit-normalized), the transfer RMS
  on the inliers by ≤ 3e-7 px, the inlier sets unchanged, the Sampson cost at
  the new fixed point lower (10.1491997 vs 10.1492046 on the test scene); the
  rotation ≤ 4.1e-7; an exact-source board homography unchanged (5e-16).
- The pool record's residual matrix is `sampson_distances!` and its RSS a
  composition of `sampson_distance`.
- Every problem's constraint is `(g, G_x, G_θ)`: a correspondence's noise is its
  `measurement_covariance(problem, i)` (the `Σ₁`/`Σ₂` columns; a line fit's
  per-point shapes) and its rounding scale `constraint_rounding_scale(problem,
  model, i)` (H, F, E, circle, ellipse, radial camera). The homography's
  data-frame model is its `residual_context`, formed once per model.
- Breaking: the whitening-policy keyword of `fit_radial_camera`,
  `fit_division_camera` and `division_camera_step` is removed with no
  replacement: the fits always whiten (the rows' frozen `whitening_factor`)
  from their second iteration; `fit_radial_camera(…; iterations = 1)` is the
  algebraic solve.
- Results: every `find_*`/`fit_*` agrees with 0.2 to ≤ 7e-14 relative except
  where a chart LM stops at its tolerance on rows now rounded in another order
  (`find_fundmat`: ≤ 7e-8 px on any residual, the inlier set unchanged).

## 0.2.0 (2026-10-29)

### Added

- **`fit_rotation_averaging(relative[, prior])`**, robust rotation averaging on
  a view graph: VisualGeometryToolkitCore's `spectral_rotation_averaging` seed,
  then the Lie-algebra IRLS of Chatterjee & Govindu over every edge (a sparse
  linear solve per iteration, a stack loss shape at the χ²₃-median scale);
  `[fit_rotation_averaging]`.
- **`RotationProblem` and `find_rotation`**: the pure rotation between two
  calibrated views (the infinite homography) by RANSAC on unit bearings with
  their back-projection Jacobians — VisualGeometryToolkitCore's `Rotation2pt`,
  the Sampson distance of the joint measurement (`Σ = I`) to the bearing
  transfer constraint, in pixels, the chart-LM refit
  on VisualGeometryToolkitCore's `SO3Manifold` through the transfer rows;
  `[pipelines.rotation]` (1 px, the essential problem's convention). The
  bearing checks and the sub-detector half-width refusal of the essential
  problem are shared (`_BearingProblem`).
- **`fit_linear(A, y[, prior])`**, the robust coefficients of a linear model:
  a reweighted least squares under a loss shape (default Huber at its
  efficiency constant 1.345) at the residuals' MAD scale, with fixed prior row
  weights; `configs/default.toml` `[fit_linear]`. Hoisted from
  RadiometricCamera's rooftop vignetting fit.

- **A `refine_*` for every `find_*`** — `refine_homography`, `refine_fundmat`,
  `refine_essential`, `refine_absolute_pose`, `refine_rotation`,
  `refine_radial_homography`, `refine_radial_camera`, `refine_hand_eye`,
  `refine_circle`, `refine_ellipse`: the `find_*`'s local optimization alone,
  run once from a given model (`locally_optimize` with the class's
  `[pipelines.<class>]` defaults). The model leads, then the `find_*`'s data;
  the keywords are the `find_*`'s strategy keywords (`threshold`, `scoring`,
  `local_optimization`, `workspace`, and its model-specific ones) without the
  sampling ones, so any local-optimization strategy plugs in.
- `EllipseProblem` provides the one model covariance (`solver_covariance`),
  so predictive scoring and an ellipse's covariance on its inliers.

### Changed

- **`Triggs` defaults to Welsch** in `[pipelines.circle]` and
  `[pipelines.ellipse]` (`Triggs{WelschShape}(scale_multiple = 2.5)`, was
  Cauchy; the multiple in Welsch's own currency): on a fisheye image circle's
  contour the Cauchy ellipse sat ~0.9 px from the inliers' least squares, the
  Welsch one on it. `Triggs{K}` admits exactly the shapes `Irls{K}` does, and
  `Triggs{GaussianShape}` is the plain chart LM, with no width.
- **`refine_ellipse(ellipse, points; kwargs...)`** (was `refine_ellipse(points,
  init = direct_ellipse(points); max_iter)`): the guess is required (a
  self-seeding refine is a fit) and the result is a `RansacEstimate`. The
  orthogonal (foot-point) distance it minimized is now the `EllipseProblem`'s
  refit rows, so `find_ellipse` and every strategy descend it; the Sampson
  distance still scores. Plain least squares is `local_optimization =
  Irls{GaussianShape}()` at a threshold above every residual; the covariance
  is `s²·solver_covariance(EllipseProblem(points), e, inliers)`.
- **`refine_absolute_pose(pose, camera, pairs; kwargs...)`** (was
  `refine_absolute_pose(pose, bearings; max_iter)`): `find_absolute_pose`'s
  step on the `AbsolutePoseProblem` rows, `X => u` pixel pairs through the
  camera (any lens; rays past 90°). On clean data it returns the same pose as
  the bearing form did (both to 1e-15); on 0.3 px noise the two differ by
  ≤ 6e-7. The refined pose carries the guess's frame labels (frames.md rule 1),
  in both forms.
- **`refine_absolute_pose(pose, bearings; kwargs...)`** keeps its bearing and
  generalized (ray-origin) forms, now inside the refine interface: `X => f`
  unit bearings with optional `origins`, `M` (pixel whitening) and `weights`
  columns, on the new **`BearingPoseProblem`** (the `MinimalSolveProblem` of
  `Extrinsics3` with a `BearingPoseContext`; `AbsolutePoseProblem` is now the
  one with a `PoseContext`) whose rows are the old whitened tangent-plane
  residual. Defaults `[pipelines.bearing_pose]`: least squares over every
  correspondence (`Irls{GaussianShape}()`, the threshold a fraction of the
  residual's bound), the same pose as the previous bearing form to ≤ 8e-14 on
  pinhole, 110° fisheye and non-central scenes, clean and at 0.3 px; any
  strategy plugs in (`Triggs`, `Irls{K}`). Refine-only for a non-central
  camera (no generalized minimal solver: `solve` refuses it). `max_iter` is
  gone (the cap is the strategy's): drop it from the call.

### Removed

- `refine_absolute_pose`'s `max_iter` and `[refine_absolute_pose]`, and
  `AbsolutePoseRefineMetadata` (its result is a `RansacEstimate`);
  `EllipseFitMetadata`.
