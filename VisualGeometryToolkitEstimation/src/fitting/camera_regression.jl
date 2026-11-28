# ==============================================================================
# CameraRegression — one model-to-model regression with no guess: a camera model of
# type T regressed onto a source camera over a region of its sensor, linearly
# ==============================================================================
#
# THE OBJECTIVE is the integrated SQUARED pixel error of the round trip over the
# region, ∫ ‖π_T(π⁻¹_source(u)) − u‖² du, by a quadrature over the region. The
# target TYPE selects the family; every family is ONE linear least squares (a
# fit has no guess):
#
#   a lens family L          the radial relation of each sample — a physical K's
#                            radial profile (the exact 1-D reduction of the
#                            integral, at azimuth 0), or a gauge K's image
#                            samples about its own principal point and ẑ — solved
#                            for the focal rescale and the family's coefficients
#                            where the family has a linear form (a lift, or a
#                            fixed projection with an even radial factor); the
#                            exact pixel minimum from a guess is the camera-regression refine's
#                            (camera_regression_refine.jl), the two in turn the fit-then-refine recipe
#   SplineLens               a CameraModel with a SplineLens: its backward spline
#                            (pixel → ray, x = K⁻¹u) on Core's full-image lattice,
#                            the source's rays by penalized linear least squares,
#                            its lattice spacing bisected to the largest one whose
#                            held-out maximum error meets `tolerance` (a SplineLens
#                            source is resampled exactly: its lattice extended over
#                            the region and subdivided, `lattice_spacing`); then its forward
#                            spline (ray → x), a ChartSpline on the equidistant
#                            direction chart about ẑ, fitted to the
#                            camera's own rays by the same solve and the same
#                            spacing search
#   NoncentralSplineModel    the same lattice, the source's LINES: the directions
#                            and each line's point closest to the lines' common
#                            nearest point c*, by the same penalized solve
#
# THE PENALTY of the spline families is a P-spline's: λ(‖Dₓ³c‖² + ‖Dᵧ³c‖²), third
# differences of the controls along both lattice axes. Every node is free; the
# penalty holds the nodes the data determine weakly (outside the region, at its
# edge) to their neighbours' curvature. λ is a fixed relative rule, not
# searched: the data are noise-free (the source model), so a smaller λ is better
# until the normal equations lose conditioning — measured 2026-11-03 on the
# FX3 + Sigma 8 mm grid (`λ = 1e-6` absolute held the edge to the interior's
# accuracy at every lattice size; a larger λ only lost accuracy), here in the
# stack's one weight convention (Core's penalty_scale): `λ = β · penalty_scale(tr AᵀA, nodes, m̄)`,
# β = `_PSPLINE_BETA` = 3e-7 relative to the data's energy per node and the Δ³
# operator's mean positive eigenvalue m̄ (≈ 31 on a 12 × 10 lattice, → 40 on large
# ones): 3e-7 / m̄ ≈ the former 1e-8 · mean(diag(AᵀA)) relative weight.
#
# THE HELD-OUT CHECK of the spline families is the quadrature offset by half its
# stride over the region, and its edge band: the held-out points within
# `_EDGE_BAND_PX` of the region's edge.


# ------------------------------------------------------------------------------
# The metadata
# ------------------------------------------------------------------------------

# The rotation every fit reports, from the source's camera frame to the fitted camera's (`_source_to_fitted`): one
# concrete type, so a fit's metadata is the same type whatever its source's K.

"""
    AbstractImageMeasure

The density a camera regression's samples are weighted by over its region (`CameraRegressionProblem(…; weight)`):
`ImageMeasure()` uniform on the image (the default), `SolidAngleMeasure()` uniform on the sphere (`sin θ`),
`UniformMeasure()` uniform in the view angle `θ`. A lens family's radial profile takes any of them; a gauge-`K`
source and the spline targets are sampled on the image, so `ImageMeasure()` only. Their tags are the type names in
snake case without `Measure` (`"image"`, `"solid_angle"`, `"uniform"`).
"""
abstract type AbstractImageMeasure end
"The density uniform on the image, the default ([`AbstractImageMeasure`](@ref)); its tag `\"image\"`."
struct ImageMeasure <: AbstractImageMeasure end
"The density uniform on the sphere, `sin θ` ([`AbstractImageMeasure`](@ref)); its tag `\"solid_angle\"`."
struct SolidAngleMeasure <: AbstractImageMeasure end
"The density uniform in the view angle `θ` ([`AbstractImageMeasure`](@ref)); its tag `\"uniform\"`."
struct UniformMeasure <: AbstractImageMeasure end

# Core's lazy all-ones weights of an L2 result (`unit_weights`): one concrete type.
const _UnitWeights = typeof(VgtkCore.unit_weights(Float64, 0))

"""
    CameraFitMetadata{R, F}

`FitResult` metadata of [`CameraRegression`](@ref), the regression's refine ([`CameraRegressionProblem`](@ref)) and the linear fit then its refine: the `region`
fitted over, the `weight` measure ([`ImageMeasure`](@ref)`()` for every target but a lens family), the round trip's error in pixels —
`residuals` (per sample), `max_px` (their maximum) and `max_px_edge` (their maximum within 100 px of the region's
edge); √ of their weighted mean square, the objective's quantity, is the result's `rms` — the target family's own
record `family`, a `NamedTuple`, and:

- `rotation`: from the source's camera frame to the fitted camera's, a
  frame-labelled `RotationMap` (`ViewFrame{:source}` → `ViewFrame{:fitted}`; one
  type for every fit). For a source whose `K` is physical it is exactly the
  identity: its ẑ is the axis, not fitted. A gauge-`K` (SplineLens) source's
  refine gives the fitted rotation, for a lens family and for the SplineLens
  target (its axis gauge) alike; a linear fit keeps the source's ẑ.
- `symmetry_residual`: px. The root mean square of the round trip's azimuthal
  component about the fitted principal point, the misfit that no radially
  symmetric camera about the fitted axis represents. It is `NaN` where not
  measured: a physical `K`'s radial profile, a lattice fit of a physical source.
- `weights`, `scale`, `scale_source`: the robust stages' weight and scale record.
  No camera regression has a robust loss: its weights are Core's lazy
  `unit_weights` (one per sample, binary by `weight_kind`), `scale` is `NaN` and
  `scale_source` `ScaleNone`, so `noise_scale(result)` refuses to hand it on.

The family records:

- a lens family: `(; focal_scale, aspect, θ_max, θ_source)`. These are the
  joint focal rescale `s`, the aspect `fy′/fy` (1 for a physical `K` and for a
  linear fit) and the fitted and the source's angular domains (radians); a region
  past the radii the source images is refused at entry, never clipped. The errors are at the quadrature's
  samples;
- `SplineLens`: `(; λ, grid_size, stride, outer_iterations,
  n_held_out_dropped, extrapolated_fraction, tolerance, forward)`, `forward` being `(; spacing, counts, λ,
  outer_iterations, max_px, max_px_edge, rms)` or `nothing` —
  the backward lattice's P-spline weight `λ` (`nothing` for a resampled
  SplineLens source), its `(columns, rows)` (Core's `grid_size`), the quadrature's stride in
  pixels, the spacing search's fits (0 for a given or resampled lattice), the
  held-out pixels dropped (below), the share where the backward has no source
  ray (`extrapolated_fraction`: of the image's area, the full-image lattice's,
  for a fitted lattice — outside the region, or where the source images none, held by
  the penalty alone; of the region's pixels for a resampled SplineLens source — 0
  inside its domain), and the tolerance asked for. A resampled SplineLens source adds
  `subdivision` (the integers `(m_x, m_y)`), `lattice_spacing` (the resulting cell,
  px), `extension_offset` (Core's `extend_lattice` offset: the source's first node in
  the extended lattice), `extrapolated` (the resulting lattice's nodes Core
  continued, a `BitMatrix` `[row, column]`) and `folds` (Core's `folded_pixels`
  report over the region, as given; reported, never acted on). Then the forward
  spline's knot spacing `h` (radians in the chart), its control counts per chart
  axis, its `λ`, its search's fits and its held-out round trip
  `‖K·forward(chart(ray)) − u‖` in pixels (maximum, edge-band maximum, rms) —
  `forward` is `nothing` with `forward = false`. The result's errors
  (`residuals`, `max_px`, `max_px_edge`, `rms`) are the backward's held-out direction error,
  as the non-central target's (below): the angle to the source's ray, `f·angle` in
  pixels, over the held-out pixels where the source images a ray
  (`n_held_out_dropped` is 0: no pixel is dropped from them since 0.11.6);
- `NoncentralSplineModel`: `(; λ, grid_size, stride, tolerance,
  outer_iterations, center, max_offset, rms_offset, max_offset_edge,
  n_held_out_dropped)` —
  `center` the anchor c* (the
  least-squares point nearest to the source's quadrature lines, in the
  source's frame, plain metres as the model's points), and the held-out line
  offset `‖(I − ddᵀ)(o_fit − o_src)‖` (plain metres); the pixel errors are the
  held-out DIRECTION error, the angle to the source's ray scaled by the lattice
  K's focal length (`f·angle`).
"""
struct CameraFitMetadata{R, F <: NamedTuple} <: AbstractFitMetadata{Nothing}
    region::R
    weight::AbstractImageMeasure
    max_px::Float64
    max_px_edge::Float64
    family::F
    rotation::VgtkCore.RotationMap{3, Float64, RotMatrix{3, Float64, 9}, VgtkCore.ViewFrame{:source}, VgtkCore.ViewFrame{:fitted}}
    symmetry_residual::Float64
    residuals::Vector{Float64}
    weights::_UnitWeights
    scale::Float64
    scale_source::VgtkCore.ScaleSource
end
# No camera regression has a robust loss: every one is L2, its weights all ones (binary by kind) and no scale.
CameraFitMetadata(region, weight, max_px, max_px_edge, family, rotation, symmetry_residual, residuals) = CameraFitMetadata(
    region, weight, Float64(max_px), Float64(max_px_edge), family, rotation, Float64(symmetry_residual), residuals,
    VgtkCore.unit_weights(Float64, length(residuals)), NaN, VgtkCore.ScaleNone
)

const _EDGE_BAND_PX = 100.0
# The P-spline penalty's normalized weight β (`penalty_scale`; see the file header).
const _PSPLINE_BETA = 3.0e-7
# The radial profile's quadrature order (n + 1 Clenshaw–Curtis nodes) and the
# azimuths the region's coverage of a radius is counted over.
const _PROFILE_NODES = 128
const _REGION_AZIMUTHS = 720

# ------------------------------------------------------------------------------
# The problem and its algorithms
# ------------------------------------------------------------------------------

"""
    CameraRegressionProblem(target, source, region; support, fixed = (), weight = ImageMeasure(), device = default_device())
    CameraRegressionProblem(source, region; support, fixed = (), weight = ImageMeasure(), device = default_device())
    CameraRegressionProblem(camera[, region]; support, device = default_device())

The `f` of every camera-from-camera regression: a camera model of the `target` (a lens family `L <: AbstractLensModel`,
a lens INSTANCE whose `fixed` coefficients keep its values, `SplineLens` or `NoncentralSplineModel`) regressed onto
`source` over `region` (pixels of the source's sensor). Its settings are the problem's: `support` (the source's
calibrated support, its `valid_domain` by default), `fixed` (the parameters held, by name or group: Core's
`free_parameter_names`), `weight` (the density, an [`AbstractImageMeasure`](@ref): `ImageMeasure()`, `SolidAngleMeasure()` or `UniformMeasure()`) and `device` (where the
samples are back-projected); a setting a target does not read is refused at the solve (a `MethodError`), never
ignored.

- `solve(EstimationProblem(CameraRegressionProblem(L, source, region)), CameraRegression(…))` — the regression from
  scratch ([`CameraRegression`](@ref)); [`PSpline`](@ref) on a given lattice for the spline targets;
- `solve(RefineProblem(CameraRegressionProblem(source, region), guess), LevenbergMarquardt())` — the exact pixel
  least squares from a camera `guess` of the family (Core's [`LevenbergMarquardt`](@extref VisualGeometryToolkitCore.LevenbergMarquardt)
  through the block contract: plain least squares only, `stops` default `[camera_regression_problem]`);
- `solve(EstimationProblem(CameraRegressionProblem(camera[, region])), OpticalAxis())` — the radially symmetric camera
  closest to a bounded `camera` ([`OpticalAxis`](@ref)); [`ForwardSpline`](@ref) gives a SplineLens camera its forward.

A family with no linear form starts its refine from its anchor: the family's zero lens at the source's `K`. The two
steps of a fit from no guess are the linear fit, then its refine.
"""
struct CameraRegressionProblem{T, S, R, K <: NamedTuple} <: VgtkCore.AbstractChartProblem
    target::T
    source::S
    region::R
    settings::K
end
CameraRegressionProblem(target::Union{Type, AbstractLensModel}, source, region; settings...) =
    CameraRegressionProblem(target, source, region, values(settings))
CameraRegressionProblem(source, region = nothing; settings...) = CameraRegressionProblem(nothing, source, region, values(settings))
model_type(f::CameraRegressionProblem) = _regression_model_type(f.target)
_regression_model_type(::Type{NoncentralSplineModel}) = NoncentralSplineModel
_regression_model_type(::Nothing) = VgtkCore.AbstractCamera
_regression_model_type(_target) = CameraModel

# The settings a regression's algorithm states (its fields not `nothing`): handed to the target's fit with the problem's.
_given(nt::NamedTuple) = NamedTuple{Tuple(k for k in keys(nt) if nt[k] !== nothing)}(nt)

"""
    CameraRegression(; tolerance = nothing, grid_size = nothing, lattice_spacing = nothing, forward = nothing,
                     refine = nothing)

A [`FitKind`](@extref VisualGeometryToolkitCore.FitKind): `solve(EstimationProblem(CameraRegressionProblem(T, source, region)), CameraRegression(…))`,
the camera model of type `T` regressed onto `source` over `region`, a region of
the source's sensor in its pixel frame (an [`imaged_region`](@extref
`VisualGeometryToolkitCore.Cameras.imaged_region-Tuple{BoundedCamera}`), an `Ellipse`, a `Rect`, their `∩`;
bounded, and inside the source's calibrated support — the keyword `support`, its `valid_domain` by default, or a
re-gridded camera's calibration's — else Core's `RegionBeyondSupport` at entry; for a SplineLens source, whose lattice
the resample extends over the region, only a `support` the caller states), by ONE linear least squares — a fit has no guess. The objective is the
integrated squared pixel error of the round trip, `∫ ‖π_T(π⁻¹_source(u)) − u‖² du`
over the region. The target type selects the family and the solve:

- **a lens family `L <: AbstractLensModel`** (`CameraRegressionProblem(L, source::CameraModel,
  region; weight = ImageMeasure(), fixed = ())`): a `CameraModel` with lens `L`, its focal rescale `s`
  (`fx′ = s·fx₀`, the skew with it) and its coefficients from the samples' radial
  relation — radius `ρ` against view angle `θ` — in one solve. The family's class
  decides the linear system:
  - **a lift** (`LiftLens`: `Division`, `Scaramuzza`, BabelCalib's rational lift): the
    lifted ray `(x·N(ρ), D(ρ))` is parallel to the sample's ray, linear in every
    coefficient and the rescale, its rows weighted to the angle residual times the
    radius to first order;
  - **a fixed projection** `g(θ)` (`Perspective`, `Equidistant`, `Stereographic`,
    `Equisolid`, `Orthographic`) with an even radial factor `N(g)/D(g)` and decentering
    deltas — Kannala–Brandt, the polynomial and the rational OpenCV models, Fisheye624:
    `ρ·D(g) = s·g·N(g)`, linear in `s`, `s·k` and `d`. Without a denominator the row's
    residual is the pixel error itself, so the fit IS the integral's least squares at a
    physical `K`'s samples; with one (the OpenCV rational model) the rows are divided by
    the denominator of a first solve, once. The decentering deltas are zero (the radial
    relation does not see them);
  - **no linear form**: a projection with a shape parameter (`DoubleSphere`, `Unified`,
    `ExtendedUnified`), a `Tilt` or `FieldOfView` term — an `ArgumentError` naming
    the regression's refine ([`CameraRegressionProblem`](@ref)) and the linear fit then its refine.
  The samples depend on the source's `K`, by Core's `IntrinsicsRole`:
  - A PHYSICAL `K` (a parametric lens): the principal point and ẑ are kept. The samples are
    the source lens's radial profile `r(θ)` (its radial part: decentering terms are
    stripped, warned when non-negligible) on Clenshaw–Curtis nodes. The integral over the
    region reduces exactly to one over `θ`, with the density weighted by the fraction of
    each radius's circle about the principal point that lies in the region (the region
    must be star-shaped about the principal point, as a convex one containing it is).
    The domain is the region's farthest radius. A region reaching past the radii the
    source images reaches past its `valid_domain` and is refused at entry (Core's
    `RegionBeyondSupport`), never clipped (0.11.0; it was clipped with a warning). A region reaching past the TARGET family's view-angle
    limit (Core's `view_angle_limit`: a gnomonic family applies its distortion on the
    perspective plane, which ends at 90°) is a [`ViewAngleLimitError`](@ref) (the region's angle and the limit in its fields): the family cannot represent
    the source there, and it is never fitted over a clipped field. (The region's extent is measured along 720 azimuths: a corner between
    two of them is reached to within half an azimuth's arc.) `weight` is the density:
    `ImageMeasure()` (uniform on the image), `SolidAngleMeasure()` (`sin θ`) or `UniformMeasure()` (in `θ`).
  - A GAUGE `K` (a `SplineLens` camera source, a `CameraModel` or a `BoundedCamera` of one)
    has no radial profile of its own lens. The samples are the CAMERA's rays on the image
    over the region (the spline targets' quadrature, below, back-projected on the backend
    `device`, `default_device()` by default), each pixel one sample of equal
    weight: the same image integral with the `ImageMeasure()` density (another `weight` is an
    `ArgumentError`). The linear fit reads their radii about the source's principal point
    and their angles about its ẑ; the principal point, the aspect and the axis are freed by
    the regression's refine ([`CameraRegressionProblem`](@ref)) ([`OpticalAxis`](@ref)). This is the route to a parametric
    lens, an OpenCV or COLMAP form, for a SplineLens camera:
    `the linear fit then its refine`.
  - The result reports the linear fit's residual: the round trip's error of the returned
    camera at each sample, in pixels (`metadata.residuals`, `max_px`, `max_px_edge`; the
    result's `rms` their weighted root mean square). The record is `(Success, ClosedForm)`, `r.stats.nsteps`
    0; a degenerate solve (a non-positive or non-finite rescale) is `(Failure, NonFinite)` (its
    camera's focals non-finite), never a throw.
  - **`fixed`** (`fixed = ()`: every coefficient and the focal solved) holds parameters by name or group, resolved by
    Core's `free_parameter_names` as the regression's refine ([`CameraRegressionProblem`](@ref))'s: a held coefficient's column leaves the ONE linear solve
    and keeps the target's value — the family's anchor (zero) for a type `L`, or a given LENS's,
    `CameraRegressionProblem(target::AbstractLensModel, source, region; fixed)` (the target lens's family, its held values its own:
    a calibration's lens target); `:f` held is the source's focal (`s = 1`); `fixed` covering everything returns the
    target unchanged. The decentering deltas the radial relation does not see keep the target's values. A lift's
    linear form rescales every coefficient with the focal, so a lift holding a coefficient must hold `:f` too (an
    `ArgumentError` otherwise). The keywords `free`, `fix`, `fixed_params` and `hold` are refused, naming `fixed`.
  - `Division` alone fits `Division{1}`; any other type must carry its arities
    (`KannalaBrandt{4}`). A non-central source (`NoncentralSplineModel`) is an
    `ArgumentError`: not supported yet.
- **`SplineLens`** (`CameraRegressionProblem(SplineLens, source, region; tolerance,
  grid_size = nothing, lattice_spacing = nothing, forward = true, device = default_device())`): a `CameraModel` with a
  VisualGeometryToolkitCore `SplineLens`, its `K` the source's own (skew 0).
  Its BACKWARD spline is Core's full-image lattice on the source's image
  (`spline_lattice`; the source is not sampled: the solve sets every control),
  fitted to the source's rays at the normalized points `x = K⁻¹u` by linear
  least squares with the P-spline penalty — [`PSpline`](@ref) at
  `grid_size` (columns, rows; reported back in the metadata in that order,
  as Core's `grid_size(camera)`) when given, else at the lattice THE SPACING
  SEARCH chooses: the spacing is doubled down from 4 cells along the longer
  side and then bisected to the LARGEST spacing whose held-out maximum error is
  at most `tolerance` (px), `(Success, ToleranceMet)`; a fit that cannot reach it at
  the finest spacing of the bracket (a cell of three quadrature strides)
  returns `(MaxIters, IterationCap)` with what it reached. The region restricts
  the quadrature only, never the lattice: a node whose support misses it is
  held by the penalty. The tolerance bounds the held-out DIRECTION error in
  pixels, the non-central target's metric (below). A physical source's lattice
  takes its own K and ẑ, already the axis.
  A SPLINELENS SOURCE is resampled EXACTLY, never refitted (`lattice_spacing =
  nothing`, px, a number or `(sx, sy)`): its lattice extended on its own spacing
  until every node whose support meets `region` exists (Core's `extend_lattice`:
  its nodes bit for bit, the new ones by Core's bending-energy continuation,
  marked), subdivided by the integers whose cell is nearest `lattice_spacing`
  (near ties toward the target's cell aspect, square for one number; `nothing` keeps the source's spacing) by Core's
  exact knot insertion (`subdivide_lattice`), and turned onto the source's optical
  axis: [`OpticalAxis`](@ref) of the source over its own bound (an
  the linear fit then its refine; refused when it does not converge), Core's exact
  `axis_gauged` — K's principal point at the axis's pixel, every ray turned (the
  metadata's `rotation`, its `symmetry_residual`). Inside the source's domain the
  backward is the source's function to rounding; its held-out error against the
  turned source's rays (`max_px`, `max_px_edge`, `rms`, where the source images a
  ray) states it. `region` may exceed the source's valid domain (no
  `RegionBeyondSupport`), and `region ⊆ valid_domain` of the result holds (Core's own
  `⊆`), a region on the source's lattice edge included: each edge of that domain is
  the extended lattice's, or the region's where the region reaches past it within the
  extension's rounding tolerance (1e-9 of a cell, so no ring is added), exact wherever
  a float lands on it, otherwise rounded OUTWARD to the nearest edge Core's map of the
  lattice's area through K′ reaches: one step of that map (fx·eps(x) px; 2.8e-14 px
  for a 640 × 480 source), so the domain claims at most that step beyond the data.
  Core's `⊆` and the gauge K′ are unchanged. A `grid_size` with
  a SplineLens source is an `ArgumentError` naming `lattice_spacing`, and a
  `lattice_spacing` with any other source is one too.
  Its FORWARD spline (`forward = true`) is a `ChartSpline{2}` from the
  equidistant direction chart about ẑ to `x`, fitted to the
  camera's own rays over the region by the same penalized solve and the same
  spacing search, to `tolerance` in pixels of the held-out round trip; the
  camera projects through it (NaN outside the fitted chart). Each fit of a
  search is an outer iteration, counted in the metadata; `result.stats.nsteps`
  is 0; the record is `(Success, ToleranceMet)` when every search met the tolerance.
- **`NoncentralSplineModel`** (`CameraRegressionProblem(NoncentralSplineModel, source,
  region; tolerance, grid_size = nothing, device = default_device())`): the same lattice and search on the
  source's observation LINES — a non-central model's `Ray3`s, or a central
  source's rays through its centre. Both splines, the unit directions and the
  points, come from ONE penalized solve on the same lattice. A line's point is
  pinned by an anchor: c*, Core's `NearestPoint` of all the quadrature lines,
  and each line contributes its point closest to c*, `o + ((c* − o)·d) d` —
  bounded for rays at and past 90°, where a plane anchor (the pupil plane) runs
  off. The points are in the source's frame (frame in = frame out; plain
  metres, the model's unit), c* in the metadata; a central source's are all
  c*. The tolerance bounds the held-out DIRECTION error in pixels: the angle
  to the source's ray scaled by the lattice K's focal length (`f·angle`, where
  the source images a ray); the line offset is reported beside it, in metres.

The spline targets' `source` is a [`BoundedCamera`](@extref
VisualGeometryToolkitCore.Cameras.BoundedCamera) — the lattice is laid over its
image (a bare model has none: an `ArgumentError`) — of a `CameraModel`, and for
the non-central target also of a `NoncentralSplineModel`. Their quadrature is
on the image (they take no `weight`). Their per-point steps run as batches: a
SplineLens source's backprojection is Core's KernelAbstractions kernel on the
backend `device` ([`default_device`](@extref
VisualGeometryToolkitCore.default_device)`()` by default: an accelerator when
one is functional), its rays brought back to the host; any other source's
backprojection, the chart, the design rows, the evaluation and the errors run
on the host ([`pointwise!`](@extref VisualGeometryToolkitCore.pointwise!)), and
the penalized normal equations are solved by a sparse Cholesky factorization.

The metadata ([`CameraFitMetadata`](@ref)) records the region, the round trip's
`residuals`, `max_px` and `max_px_edge`, the family's own record and no scale
(`ScaleNone`: no camera regression has a robust loss); the result's `rms` is
the round trip's root mean square in pixels. For the spline targets these are
their held-out errors.

The algorithm's fields are the spline targets' settings (`nothing`: not stated): `tolerance` (px, required by a
spline target), `grid_size`, `lattice_spacing` and `forward`; a lens family reads none.

**The fit then its refine.** `refine`, an algorithm of the refine (`LevenbergMarquardt()`), makes the regression the
two-stage composition: the linear fit above — for a family with no linear form, or a linear fit that failed, the
family's anchor (its zero lens at the source's `K`) — then `solve(RefineProblem(CameraRegressionProblem(camera,
part), start), refine; stops)`, the exact pixel least squares from it. A bounded source is refined as its model over
the part of the region it images, the region the fit ran over. The solve keyword `stops` is the refine's. The
result is the refine's (`r.u` the refined camera, its termination record and metadata), recorded as this solve's.
`Division` alone fits `Division{1}`.

```julia
region = imaged_region(with_lens_coverage(camera, image_circle(camera, 8.0mm)))
lin = solve(EstimationProblem(CameraRegressionProblem(KannalaBrandt{4}, model(camera), region)), CameraRegression())   # linearly
kb = solve(RefineProblem(CameraRegressionProblem(model(camera), region), lin.u), LevenbergMarquardt())                  # its exact pixel least squares
sl = solve(EstimationProblem(CameraRegressionProblem(SplineLens, camera, region)), CameraRegression(; tolerance = 1.0e-3))   # backward and forward
project(sl.u, ray)                                                     # its pixel through the forward, NaN outside the fitted chart
```
"""
struct CameraRegression{T, G, S, F, R} <: AbstractEstimationAlgorithm
    tolerance::T
    grid_size::G
    lattice_spacing::S
    forward::F
    refine::R
end
CameraRegression(; tolerance = nothing, grid_size = nothing, lattice_spacing = nothing, forward = nothing, refine = nothing) =
    CameraRegression(tolerance, grid_size, lattice_spacing, forward, refine)
estimator_kind(::CameraRegression) = FitKind()
# The regression's settings this algorithm states (its spline-target fields not `nothing`).
_given(alg::CameraRegression) =
    _given((; tolerance = alg.tolerance, grid_size = alg.grid_size, lattice_spacing = alg.lattice_spacing, forward = alg.forward))
function __solve(prob::EstimationProblem{<:Any, <:CameraRegressionProblem, NullParameters}, alg::CameraRegression; stops = nothing)
    f = prob.f
    f.target === nothing && throw(ArgumentError(
        "CameraRegression: the problem names no target family: `CameraRegressionProblem(target, source, region)` " *
            "(a problem without one is a refine's, `RefineProblem(f, guess)`, or the optical axis's)"))
    alg.refine === nothing || return _regression_then_refine(f.target, f.source, f.region, f.settings, alg, stops)
    stops === nothing || throw(ArgumentError("CameraRegression: `stops` are the refine stage's: give `refine = LevenbergMarquardt()`"))
    return _fit_camera(f.target, f.source, f.region; f.settings..., _given(alg)...)
end

# The fit then its refine (`CameraRegression(; refine)`): the stages are solves, so each is recorded by the front end;
# the refine's result is returned and the front end records it as the composed solve's.
_regression_then_refine(::Type{Division}, source, region, settings, alg::CameraRegression, stops) = _regression_then_refine(Division{1}, source, region, settings, alg, stops)
function _regression_then_refine(target, source, region, settings, alg::CameraRegression, stops)
    camera, part = source isa BoundedCamera ? (model(source), _imaged_part(source, region)) : (source, region)
    start = if _linear_form(target isa Type ? target : typeof(target)) isa _NoLinearForm
        source isa BoundedCamera && (part = _bounded_part(source, region, get(settings, :support, VgtkCore.valid_domain(source)), "CameraRegression"))
        _anchor_camera(target, camera)
    else
        fit = CameraRegression(alg.tolerance, alg.grid_size, alg.lattice_spacing, alg.forward, nothing)
        lin = solve(EstimationProblem(CameraRegressionProblem(target, source, region; settings...)), fit)
        part = lin.metadata.region
        successful_retcode(lin) ? lin.u : _anchor_camera(target, camera)
    end
    refine = source isa BoundedCamera ? (; (k => v for (k, v) in pairs(settings) if k !== :support)..., support = part) : settings
    f = CameraRegressionProblem(camera, part; refine...)
    return stops === nothing ? solve(RefineProblem(f, start), alg.refine) : solve(RefineProblem(f, start), alg.refine; stops)
end

"""
    PSpline(; grid_size)

A [`ClosedFormKind`](@extref VisualGeometryToolkitCore.ClosedFormKind): `solve(EstimationProblem(CameraRegressionProblem(T, source, region)), PSpline(; grid_size))`
with `T` `SplineLens` or `NoncentralSplineModel` — the P-spline of the spline target's lattice of `grid_size =
(columns, rows)` nodes onto `source` over `region`: the one penalized solve [`CameraRegression`](@ref) runs at each
spacing it tries. The problem's `device` and `support` settings apply; the result is a
`FitResult{<:model of T, CameraFitMetadata}`.

The P-spline (penalized B-spline least squares, Eilers–Marx) of a spline
camera's lattice onto `source` over `region`, on the GIVEN lattice: `T` is
`SplineLens` (a `CameraModel` with a [`SplineLens`](@extref
VisualGeometryToolkitCore.Cameras.SplineLens), its backward spline, no forward)
or `NoncentralSplineModel` (its direction and point splines). The lattice is
Core's full-image layout of `grid_size = (columns, rows)` nodes on the source's
image (`spline_lattice`, the source's own `K`), the region restricting the
quadrature only, ONE penalized solve with the third-difference penalty
`CameraRegression` uses — the non-central model's points anchored on c*, its
directions and points one right-hand side — in the source's frame. No spacing
search and no tolerance: the one deterministic least-squares step
`CameraRegression(; tolerance)` repeats at each spacing it tries
(the same implementation), so `PSpline(; grid_size = (gw, gh))` at
the lattice `CameraRegression` chose is its backward — for a gauge-`K` source (a
SplineLens camera) once that source is turned onto its optical axis, the frame
`CameraRegression` fits in.

`source` is a [`BoundedCamera`](@extref
VisualGeometryToolkitCore.Cameras.BoundedCamera) (the lattice needs the image:
a bare model is an `ArgumentError`) of a `CameraModel` or, for the non-central
target, also of a `NoncentralSplineModel`. The result's record is `(Success, ClosedForm)`,
`r.stats.nsteps` 0; its metadata is `CameraRegression`'s, the held-out errors (the
direction error in pixels; for the non-central model also the line offsets in
metres, and `center`) and `family = (; λ, grid_size, stride,
n_held_out_dropped, …)` with `grid_size` the lattice's `(columns, rows)`, as
`CameraRegression` reports it, and no `tolerance` or `outer_iterations`.
"""
struct PSpline <: AbstractEstimationAlgorithm
    grid_size::Tuple{Int, Int}
end
PSpline(; grid_size::Tuple{Integer, Integer}) = PSpline((Int(grid_size[1]), Int(grid_size[2])))
estimator_kind(::PSpline) = ClosedFormKind()
__solve(prob::EstimationProblem{<:Any, <:CameraRegressionProblem, NullParameters}, alg::PSpline) =
    _pspline_fit(prob.f.target, prob.f.source, prob.f.region, alg.grid_size; prob.f.settings...)

"""
    ForwardSpline(; tolerance)

A [`FitKind`](@extref VisualGeometryToolkitCore.FitKind): `solve(EstimationProblem(CameraRegressionProblem(camera[, region])), ForwardSpline(; tolerance))`,
a SplineLens `camera` (a `BoundedCamera`) given its forward spline over `region` (its `imaged_region` by default), the
camera itself kept; the problem's `device` setting applies.

Give a SplineLens `camera` its FORWARD spline, the camera itself kept: its K, its
backward lattice (the camera's rays), its presence mask and its frame exactly as
they are, any forward it held replaced. The forward is a `ChartSpline{2}` from
the equidistant chart about ẑ (Core's `forward_chart(SplineLens)`) to the
normalized point, fitted to the camera's own rays over `region` (pixels) with the
P-spline penalty, its knot spacing searched until the held-out round trip
`‖K·forward(chart(ray)) − u‖` meets `tolerance` (pixels) — the one forward fit of
the stack, `CameraRegression(; forward = true)`'s on a SplineLens target. With a forward, `project` evaluates it inside its
fitted chart: no projection solve, no cold start.

Unlike `CameraRegressionProblem(SplineLens, camera, region)`, which turns a gauge-`K` camera onto
its optical axis first (a new frame), this keeps the frame, so poses estimated
against the camera stay valid.

The result's estimate is the bounded camera with its forward; its `rms` and the
metadata's `max_px` / `max_px_edge` are the held-out round trip's (pixels), with
the knot `spacing`, the `counts` of controls, `λ` and the search's
`outer_iterations`. Any other camera (a lens that is not a `SplineLens`, a bare model) is an `ArgumentError`.
"""
struct ForwardSpline <: AbstractEstimationAlgorithm
    tolerance::Float64
end
ForwardSpline(; tolerance::Real) = ForwardSpline(Float64(tolerance))
estimator_kind(::ForwardSpline) = FitKind()
function __solve(prob::EstimationProblem{<:Any, <:CameraRegressionProblem{Nothing}, NullParameters}, alg::ForwardSpline)
    f = prob.f
    return f.region === nothing ? _forward_spline_fit(f.source; tolerance = alg.tolerance, f.settings...) :
        _forward_spline_fit(f.source; tolerance = alg.tolerance, region = f.region, f.settings...)
end

# ==============================================================================
# A lens family: one linear least squares on the radial profile
# ==============================================================================

# The linear form of a target family, read off its type: a lift (`LiftLens`: the ray `(x·N(ρ), D(ρ))` is linear in
# every coefficient and, rescaled, in the focal), a fixed projection with at most one even radial factor and
# decentering deltas (`Lens{Perspective | Equidistant | Stereographic | Equisolid | Orthographic}`: the radius
# `s·g·N(g)/D(g)`, `g` the projection's, linear in `s`, `s·k` and `d` once multiplied by `D`), or none (a projection
# with a shape parameter, a `Tilt` or `FieldOfView` term, a second radial factor).
struct _LiftForm end
struct _ProjectionForm end
struct _NoLinearForm end
const _FixedProjection = Union{Perspective, Equidistant, Stereographic, Equisolid, Orthographic}
_linear_form(::Type{<:LiftLens}) = _LiftForm()
function _linear_form(::Type{L}) where {L <: Lens}
    all_terms = VgtkCore.lens_terms(zero(L))   # zero(L): an ArgumentError for a type without its arities
    first(all_terms) isa _FixedProjection || return _NoLinearForm()
    terms = Base.tail(all_terms)
    ok = all(t -> t isa Union{Radial{Even}, Tangential, ThinPrism}, terms) && count(t -> t isa Radial, terms) <= 1
    return ok ? _ProjectionForm() : _NoLinearForm()
end
_linear_form(::Type) = _NoLinearForm()

function _fit_camera(
        ::Type{L}, source::CameraModel, region; weight = ImageMeasure(), fixed::Tuple{Vararg{Symbol}} = (), device = default_device(),
        support = VgtkCore.valid_domain(source),
        free = RetiredKeyword(), fix = RetiredKeyword(), fixed_params = RetiredKeyword(), hold = RetiredKeyword(),   # refused, naming `fixed`
    ) where {L <: AbstractLensModel}
    _refuse_held_spellings(free, fix, fixed_params, hold)
    VgtkCore.check_region_support(support, region; who = "CameraRegression")   # Core's one guard: no fit over an extrapolated model
    return _fit_lens_linear(_checked_linear_form(L), _target_anchor(L), source, region, weight, fixed, device)
end
# A target LENS (a family with values): the `fixed` coefficients keep its values, the others are solved.
function _fit_camera(
        target::AbstractLensModel, source::CameraModel, region; weight = ImageMeasure(), fixed::Tuple{Vararg{Symbol}} = (), device = default_device(),
        support = VgtkCore.valid_domain(source),
        free = RetiredKeyword(), fix = RetiredKeyword(), fixed_params = RetiredKeyword(), hold = RetiredKeyword(),   # refused, naming `fixed`
    )
    _refuse_held_spellings(free, fix, fixed_params, hold)
    VgtkCore.check_region_support(support, region; who = "CameraRegression")   # Core's one guard
    return _fit_lens_linear(_checked_linear_form(typeof(target)), target, source, region, weight, fixed, device)
end
# A bounded source: the caller's region checked against the source's support (Core's guard, never clipped past it), then
# fitted over its part the camera images (`_imaged_part`, camera_regression_refine.jl: inside the support, so the model's check holds).
_fit_camera(target::Union{AbstractLensModel, Type{<:AbstractLensModel}}, source::BoundedCamera, region; support = VgtkCore.valid_domain(source), kwargs...) =
    _fit_camera(target, model(source), _bounded_part(source, region, support, "CameraRegression"); kwargs...)
_fit_camera(target::AbstractLensModel, source::NoncentralSplineModel, region; kwargs...) = _fit_camera(typeof(target), source, region; kwargs...)

function _checked_linear_form(::Type{L}) where {L}
    form = _linear_form(L)
    form isa _NoLinearForm && throw(
        ArgumentError(
            "CameraRegression of $L: the family has no linear form (a projection with a shape parameter, a Tilt or a FieldOfView term); " *
                "refine a guess, `solve(RefineProblem(CameraRegressionProblem(source, region), guess), LevenbergMarquardt())`, " *
                "the family's anchor (its zero lens at the source's K) for one"
        )
    )
    return form
end

# The one linear fit of the lens `target`'s family onto `source`: the coefficients and the focal rescale not `fixed`
# (Core's `free_parameter_names` on the camera of the source's K and `target`: names and group stems), the `fixed`
# ones at `target`'s values (its focal: the source's, `s = 1`). A gauge-K source's rays are sampled on `device`.
function _fit_lens_linear(form, target::AbstractLensModel, source::CameraModel, region, weight, fixed, device)
    L = typeof(target)
    role = VgtkCore.Cameras.IntrinsicsRole(lens(source))
    K0 = SMatrix{3, 3, Float64}(calibration_matrix(source))
    moving = VgtkCore.free_parameter_names(_anchor_camera(target, source), fixed)
    pr = _profile_samples(role, L, source, region, K0, weight, device)
    s, fitted = _linear_lens(form, target, pr.rA, pr.angles, pr.w, moving)
    record = (ReturnCode.Success, ClosedForm)
    if !(isfinite(s) && s > 0)                       # a degenerate solve: reported, never a throw
        s, fitted, record = NaN, target, (ReturnCode.Failure, NonFinite)
    end
    fit = (; s, a = 1.0, δ = zero(SVector{2, Float64}), R = nothing, lens = fitted)
    M = _offset_matrix(K0)
    # the round trip's error per sample, in pixels: the forward form, its radius capped inside the fitted lens's domain
    # (a lift's, and a forward lens's whose linear fit folds before the source's domain ends), on the host
    θcap = _domain_cap(L, fitted, VgtkCore.successful_retcode(record[1]), pr.θ_max)
    e = map((d, θ, y) -> K0[1, 1] * _pixel_offset(fit, M, d, θ, y, θcap), pr.rays, pr.angles, pr.points)
    return _lens_fit_result(role, fit, K0, M, pr, e, region, weight, record, 0)
end
# K₀₂ / fx₀: a normalized offset in pixels / fx₀ (CameraRegression's linear fit and the camera-regression refine share it).
_offset_matrix(K0) = SMatrix{2, 2, Float64}(1.0, 0.0, K0[1, 2] / K0[1, 1], K0[2, 2] / K0[1, 1])
# The radius cap of a round trip's errors inside a fitted lens's domain (`ok`: the fit produced a lens): its view-angle
# limit for a lift, and for a forward lens that folds before the source's domain ends (`θ_max`); a lens at the source's
# own fold, to its rounding (1e-6 rad), and a failed fit are not capped.
function _domain_cap(::Type{L}, fitted, ok::Bool, θ_max) where {L}
    θend = ok ? Float64(view_angle_limit(fitted)) - 1.0e-9 : Inf
    return L <: LiftLens || θend < θ_max - 1.0e-6 ? θend : Inf
end
_fit_camera(::Type{L}, source::NoncentralSplineModel, region; kwargs...) where {L <: AbstractLensModel} = throw(
    ArgumentError("CameraRegression of $L: a non-central source (NoncentralSplineModel) is not supported yet: a radially symmetric central camera fits a central source")
)

# The FitResult of a lens-family fit (CameraRegression's linear one, the camera-regression refine's): the camera — K₀ with its focal and
# skew scaled by `s`, `fy` by `s·a`, the principal point moved by K₀₂·δ (none for a physical K; the structural entries
# written exactly: K₀ · diag(s, s, 1) made 0·Inf = NaN in row 3 for a non-finite s, which the structure check refuses)
# — and its metadata from the round trip's errors `e` per sample (px): their weighted rms, maximum and edge-band
# maximum, their norms per sample (into `residuals`, one entry per sample: a refine cache's kept buffer, which the result
# aliases until the cache's next solve; a new vector by default).
function _lens_fit_result(role, fit, K0, M, pr, e, region, weight, (code, rule)::Tuple{ReturnCode.T, StopRule}, iters;
                          stationary::Union{Bool, Nothing} = nothing, residuals::Vector{Float64} = Vector{Float64}(undef, length(e)))
    s, a, δ = fit.s, fit.a, fit.δ
    m = K0[1, 1] * (M * δ)
    Kb = CameraCalibrationMat(SMatrix{3, 3, Float64}(K0[1, 1] * s, 0, 0, K0[1, 2] * s, K0[2, 2] * s * a, 0, K0[1, 3] + m[1], K0[2, 3] + m[2], 1); check = false)
    out = CameraModel(LogicalIntrinsics(Kb), fit.lens)
    w = pr.w
    rms_px = sqrt(sum(i -> w[i] * sum(abs2, e[i]), eachindex(e)) / max(sum(w), eps()))
    map!(norm, residuals, e)
    r_edge = pr.r_edge - _EDGE_BAND_PX / K0[1, 1]   # the edge band: the samples at a source radius r_edge − band or more
    edge_max = maximum(residuals[i] for i in eachindex(residuals, pr.rA) if pr.rA[i] >= r_edge)
    return FitResult(
        out, code, rule, SolveStats(; nsteps = iters), rms_px, length(pr.rays),
        CameraFitMetadata(
            region, weight, maximum(residuals), edge_max,
            stationary === nothing ? (; focal_scale = s, aspect = a, θ_max = float(pr.θ_max), pr.θ_source) :
                (; focal_scale = s, aspect = a, θ_max = float(pr.θ_max), pr.θ_source, stationary),
            _source_to_fitted(fit.R), _symmetry_residual(role, e, M, δ, pr.points, w), residuals,
        )
    )
end

# The power of a radial factor's i-th basis function: `Even` ρ²ⁱ, `Full` ρⁱ⁺¹.
_basis_degree(::Radial{Even}, i::Int) = 2i
_basis_degree(::Radial, i::Int) = i + 1

# The weighted linear least squares `min ‖diag(c)(A u − b)‖²` (`c` the rows' √ weights): the linear model's one solver (ReweightedLeastSquares on a LinearModel)
# (`_weighted_lstsq(A, y, w)`, the column-pivoted QR of √w·A on the rows of positive weight), its unknowns NaN when
# fewer such rows than columns remain (the fit then reports `(InternalLinearSolveFailed, NoRule)`).
function _row_weighted_lstsq(A, b, c)
    u = _weighted_lstsq(A, b, c .^ 2)
    return u === nothing ? fill(NaN, size(A, 2)) : u
end

# A LIFT `(x·N(ρ), D(ρ))` of the target-normalized point `x = y/s`: the ray is parallel to the sample's,
# `ρ·cos θ·N(ρ/s) = s·sin θ·D(ρ/s)` — linear in `s`, `cⱼ = dⱼ s^(1−deg ⱼ)` and `aᵢ = kᵢ s^(−deg ᵢ)`:
#   s·sin θ + Σⱼ cⱼ sin θ φⱼ(ρ) − Σᵢ aᵢ ρ cos θ φᵢ(ρ) = ρ cos θ.
# Its residual is |ray|·sin(θ_B − θ) with |ray| = ρN / sin θ_B, so a row weighted by sin θ is the angle residual times
# the radius (the camera-regression refine's lift residual) to first order where N ≈ 1 (exactly the division and Scaramuzza
# models, whose numerator is 1). The focal rescale and the lens.
function _linear_lens(::_LiftForm, a::LiftLens, ρ, θ, w, free)
    r = a.radial
    P, Q = length(r.k), length(r.d)
    kf = [i for i in 1:P if Symbol(:k, i) in free]
    df = [j for j in 1:Q if Symbol(:d, j) in free]
    if :f in free
        (length(kf) == P && length(df) == Q) || throw(
            ArgumentError(
                "CameraRegression: a lift's linear form rescales every coefficient with the focal; holding a coefficient " *
                    "with the focal free is no linear problem: hold the focal too (`:f` in `fixed`), or refine, `the camera-regression refine(guess, source, region; fixed)`"
            )
        )
        return _linear_lift_scaled(a, r, P, Q, ρ, θ, w)
    end
    # the focal held (s = 1): `ρ cos θ N(ρ) = sin θ D(ρ)`, the held coefficients at the target's values on the right
    n = length(kf) + length(df)
    n == 0 && return 1.0, a
    A = zeros(length(ρ), n)
    b = zeros(length(ρ))
    c = zeros(length(ρ))
    for i in eachindex(ρ)
        sθ, cθ = sincos(θ[i])
        for (col, k) in enumerate(kf)
            A[i, col] = ρ[i] * cθ * ρ[i]^_basis_degree(r, k)
        end
        for (col, j) in enumerate(df)
            A[i, length(kf) + col] = -sθ * ρ[i]^_basis_degree(r, j)
        end
        Nh = 1 + sum((r.k[k] * ρ[i]^_basis_degree(r, k) for k in 1:P if !(k in kf)); init = 0.0)
        Dh = 1 + sum((r.d[j] * ρ[i]^_basis_degree(r, j) for j in 1:Q if !(j in df)); init = 0.0)
        b[i] = sθ * Dh - ρ[i] * cθ * Nh
        c[i] = sqrt(w[i]) * sθ
    end
    u = _row_weighted_lstsq(A, b, c)
    all(isfinite, u) || return NaN, a
    k = ntuple(i -> (q = findfirst(==(i), kf); q === nothing ? Float64(r.k[i]) : u[q]), P)
    d = ntuple(j -> (q = findfirst(==(j), df); q === nothing ? Float64(r.d[j]) : u[length(kf) + q]), Q)
    return 1.0, _linear_with_coefficients(a, 1.0, k, d)
end
# Every coefficient and the focal free: one solve in `s`, `cⱼ` and `aᵢ` (above).
function _linear_lift_scaled(a, r, P, Q, ρ, θ, w)
    A = zeros(length(ρ), 1 + Q + P)
    b = zeros(length(ρ))
    c = zeros(length(ρ))
    for i in eachindex(ρ)
        sθ, cθ = sincos(θ[i])
        A[i, 1] = sθ
        for j in 1:Q
            A[i, 1 + j] = sθ * ρ[i]^_basis_degree(r, j)
        end
        for k in 1:P
            A[i, 1 + Q + k] = -ρ[i] * cθ * ρ[i]^_basis_degree(r, k)
        end
        b[i] = ρ[i] * cθ
        c[i] = sqrt(w[i]) * sθ
    end
    u = _row_weighted_lstsq(A, b, c)
    s = u[1]
    k = ntuple(i -> u[1 + Q + i] * s^_basis_degree(r, i), P)
    d = ntuple(j -> u[1 + j] * s^(_basis_degree(r, j) - 1), Q)
    return s, _linear_with_coefficients(a, s, k, d)
end

# A FIXED PROJECTION `g(θ)` with the radial factor `N(g)/D(g)` (none: N = D = 1) and its decentering deltas held at
# zero: the radius `ρ = s·g·N(g)/D(g)`, so `ρ·D(g) = s·g·N(g)` — linear in `s`, `bᵢ = s·kᵢ` and `dⱼ`:
#   s·g + Σᵢ bᵢ g·g²ⁱ − Σⱼ dⱼ ρ g²ʲ = ρ.
# Without a denominator its residual is the pixel error itself (exactly the integral's least squares at a physical
# K's samples); with one it is the pixel error times D, so the rows are divided by the denominator of a first solve
# (one reweighting, Steiglitz–McBride's; the second solve is the fit). The focal rescale and the lens.
function _linear_lens(::_ProjectionForm, a::Lens, ρ, θ, w, free)
    r = VgtkCore.bounding_radial(a)
    P, Q = r === nothing ? (0, 0) : (length(r.k), length(r.d))
    k̄ = r === nothing ? () : Tuple(Float64.(r.k))     # the target's values: the held coefficients keep them
    d̄ = r === nothing ? () : Tuple(Float64.(r.d))
    sfree = :f in free
    kf = [i for i in 1:P if Symbol(:k, i) in free]
    df = [j for j in 1:Q if Symbol(:d, j) in free]
    o = sfree ? 1 : 0
    n = o + length(kf) + length(df)
    n == 0 && return 1.0, a                             # everything held: the target itself, at the source's focal
    proj = Lens(a.projection)
    g = map(t -> Float64(projected_radius(proj, t)), θ)
    A = zeros(length(ρ), n)
    b = collect(Float64, ρ)
    for i in eachindex(ρ)
        # s's coefficient: g and the held numerator terms; the held denominator terms on the right
        gs = g[i] + sum((k̄[k] * g[i]^(2k + 1) for k in 1:P if !(k in kf)); init = 0.0)
        sfree ? (A[i, 1] = gs) : (b[i] -= gs)          # a held focal: s = 1
        for (col, k) in enumerate(kf)
            A[i, o + col] = g[i]^(2k + 1)
        end
        for (col, j) in enumerate(df)
            A[i, o + length(kf) + col] = -ρ[i] * g[i]^(2j)
        end
        b[i] += sum((d̄[j] * ρ[i] * g[i]^(2j) for j in 1:Q if !(j in df)); init = 0.0)
    end
    c = sqrt.(w)
    # the denominator at a solve's unknowns (the held terms at the target's values)
    den(x) = map(g) do gi
        1 + sum((j in df ? x[o + length(kf) + findfirst(==(j), df)] : d̄[j]) * gi^(2j) for j in 1:Q; init = 0.0)
    end
    u1 = _row_weighted_lstsq(A, b, c)
    D = Q > 0 ? den(u1) : g
    u = Q > 0 && all(x -> isfinite(x) && x > 0, D) ? _row_weighted_lstsq(A, b, c ./ D) : u1
    all(isfinite, u) || return NaN, a
    s = sfree ? u[1] : 1.0
    k = ntuple(i -> (q = findfirst(==(i), kf); q === nothing ? k̄[i] : u[o + q] / s), P)
    d = ntuple(j -> (q = findfirst(==(j), df); q === nothing ? d̄[j] : u[o + length(kf) + q]), Q)
    return s, _linear_with_coefficients(a, s, k, d)
end

# The target lens `a` with its radial factor's coefficients `k` (numerator) and `d` (denominator) by name, every other
# coefficient (the decentering deltas, which the radial relation does not see) at `a`'s own values (zero for a
# family's anchor).
function _linear_with_coefficients(a, s, k::Tuple, d::Tuple)
    (isfinite(s) && s > 0) || return a
    names = parameter_names(a)
    own = parameter_vector(a)
    θ = map(enumerate(names)) do (idx, n)
        str = String(n)
        m = match(r"^([kd])(\d+)$", str)
        m === nothing && return Float64(own[idx])
        i = parse(Int, m.captures[2])
        return m.captures[1] == "k" ? k[i] : d[i]
    end
    return with_parameters(a, SVector{length(θ), Float64}(θ))
end

# The samples of the regression, by the role of the source's K (Core's `IntrinsicsRole`): per sample its ray in the
# source's camera frame and that ray's view angle about ẑ, its pixel's point `y = K₀⁻¹u` of the source's normalized
# plane, its weight (the quadrature's × the density), and its normalized radius about the principal point `rA = |y|`
# (the edge band's); the fitted and the source's domains, whether the family or the region cut it, and the radius of
# the domain's edge.
#
# A PHYSICAL K (a parametric lens): its principal point and its ẑ are data, so the samples are the lens's own radial
# profile r(θ) — its radial part, decentering stripped — on the Clenshaw–Curtis nodes, the exact reduction of the
# image integral to θ, each at azimuth 0: the ray `(sin θ, 0, cos θ)` and the point `(r(θ), 0)`.
function _profile_samples(::VgtkCore.Cameras.FreeIntrinsics, ::Type{L}, source, region, K0, weight, _device) where {L}
    src = lens(source)
    # Core's `RadialSymmetry` trait says whether anything is non-radial;
    # `_decentering` measures how much (a symmetric ∘ composition is not measured)
    dec = _decentering(VgtkCore.Cameras.RadialSymmetry(src), src)
    dec > 1.0e-8 &&
        @warn "CameraRegression: the source $(nameof(typeof(src))) carries non-radial terms (decentering, norm $(round(dec; sigdigits = 3))) — no radially symmetric target can represent them; fitting the radial part only"
    srcr = radial_part(src)

    # The region's extent about the principal point, per azimuth of the
    # normalized plane: the radius at which each ray from the principal point
    # leaves it — Core's `farthest_radius` along the pixel direction A·d of the
    # unit normalized direction d (A = K₀'s 2 × 2 part), so it comes back in
    # normalized units, the same radius of the profile on every azimuth. Its
    # maximum bounds the domain; the fraction of azimuths still inside at a
    # radius is that radius's share of the image-area element.
    pp = SVector(K0[1, 3], K0[2, 3])
    A = SMatrix{2, 2, Float64}(K0[1, 1], K0[2, 1], K0[1, 2], K0[2, 2])
    exits = map(k -> VgtkCore.farthest_radius(region, pp, A * SVector(cospi(2 * (k - 0.5) / _REGION_AZIMUTHS), sinpi(2 * (k - 0.5) / _REGION_AZIMUTHS))),
                1:_REGION_AZIMUTHS)
    ρmax = maximum(exits)
    # the region's farthest radius has a view angle: a region past the source's fold (its profile's largest radius)
    # reaches past its valid domain and was refused at the fit's entry (Core's `check_region_support`); never clipped
    θ_region = Float64(view_angle(srcr, ρmax))
    isfinite(θ_region) || throw(VgtkCore.RegionBeyondSupport("CameraRegression", region, VgtkCore.valid_domain(source)))
    θ_source = min(Float64(view_angle_limit(srcr)), θ_region)
    θ_max = _family_domain(L, θ_source)

    θs, qs, rA, dens = _forward_samples(srcr, float(θ_max), _PROFILE_NODES, weight)
    w = qs .* (dens .* map(r -> _coverage(exits, r), rA))
    rays = map(θ -> SVector(sin(θ), 0.0, cos(θ)), θs)
    points = map(r -> SVector(r, 0.0), rA)
    return (; rays, angles = θs, points, w, rA, θ_max, θ_source, r_edge = rA[end])
end

# A GAUGE K (a SplineLens camera): its K is a choice of the normalized plane, so its lens has no radial profile of its
# own, and its principal point and ẑ are where its frame put them, not its optical axis. The samples are the camera's
# own rays on the image over the region (the spline targets' quadrature, the camera's batched `backproject`), each
# pixel one sample of equal weight — the same image integral, the `ImageMeasure()` density by construction (the pixels are
# uniform on the image) and the region's coverage exactly; the refine frees the principal point and the axis
# (camera_regression_refine.jl's `_regression_manifold`), the linear fit reads the radii about the source's principal point and the
# angles about its ẑ. The family's domain cap reads the view angle about the source's ẑ, the refine's start.
function _profile_samples(::VgtkCore.Cameras.GaugeIntrinsics, ::Type{L}, source, region, K0, weight, device) where {L}
    weight isa ImageMeasure || throw(
        ArgumentError("CameraRegression: a $(nameof(typeof(lens(source)))) source is sampled on the image, whose density is ImageMeasure(); got weight = $(repr(weight))")
    )
    q = _image_quadrature(source, region; device)   # the expensive step: every pixel back-projected, on `device`
    θ_all = map(r -> angle_between(r, SVector(0.0, 0.0, 1.0)), q.fit_rays)   # the ray's off-axis angle, the stack's one angle
    θ_source = maximum(θ_all)
    θ_max = _family_domain(L, θ_source)
    keep = findall(<=(θ_max), θ_all)
    points = _normalized_points(source.intrinsics, q.fit_px[keep])
    rA = map(norm, points)
    return (; rays = q.fit_rays[keep], angles = θ_all[keep], points, w = fill(1 / length(keep), length(keep)), rA, θ_max, θ_source, r_edge = maximum(rA))
end

# The rotation from the source's camera frame to the fitted camera's, frame-labelled (`ViewFrame{:source}` →
# `ViewFrame{:fitted}`): the fitted R, or exactly the identity where the axis is the source's (a physical K). One type.
_source_to_fitted(::Nothing) = _source_to_fitted(SMatrix{3, 3, Float64}(I))
_source_to_fitted(R::SMatrix{3, 3, Float64}) =
    VgtkCore.relabel(VgtkCore.ViewFrame{:source}, VgtkCore.ViewFrame{:fitted}, VgtkCore.RotationMap(RotMatrix{3, Float64}(R); check = false))

# The symmetry residual of a fit (px): the root mean square of the round trip's AZIMUTHAL component about the fitted
# principal point — the misfit no radially symmetric camera about the fitted axis represents (a radial misfit is the
# family's own). A physical K's samples are its radial profile, which has no azimuth: not measured, NaN.
# A sample's offset from the fitted principal point is `M * (points[i] - δ)`, in units of fx₀ (its direction is what is read);
# a physical K's residual reads none of them (NaN), so none is mapped.
_symmetry_residual(::VgtkCore.Cameras.FreeIntrinsics, e, M, δ, points, w) = NaN
function _symmetry_residual(::VgtkCore.Cameras.GaugeIntrinsics, e, M, δ, points, w)
    offsets = map(y -> M * (y - δ), points)   # each sample's offset from the fitted principal point (as mapped: its bits)
    a = map(eachindex(e)) do i
        v = offsets[i]
        n = norm(v)
        n > 0 ? (e[i][2] * v[1] - e[i][1] * v[2]) / n : 0.0          # e · (the azimuth's unit vector, v rotated by 90°)
    end
    return sqrt(sum(i -> w[i] * a[i]^2, eachindex(a)) / sum(w))
end

# `Division` alone names the family, not a degree: fit the one-coefficient model
# (the fit-then-refine recipe's forward too, camera_regression_refine.jl),
# as `Division(k)` constructs it. Any other type must carry its arities (`zero(L)`
# refuses one that does not).
_fit_camera(::Type{Division}, source::CameraModel, region; kwargs...) = _fit_camera(Division{1}, source, region; kwargs...)

# ------------------------------------------------------------------------------
# The radial profile's regression
# ------------------------------------------------------------------------------
#
# Every central radially symmetric lens is characterized by its radial
# projection function r(θ) (`projected_radius`), so any source that can
# EVALUATE r_A(θ) regresses onto any target whose parameters can be FIT. The
# objective is the continuous L² functional
#
#     min_{p,s} ∫₀^θmax w(θ) · (s·r_B(θ; p) − r_A(θ))² dθ
#
# by Clenshaw–Curtis quadrature on Chebyshev extrema nodes: the rows are
# e_i = √(q_i·w(θ_i))·Δr(θ_i) with q_i the CC weights, so Σe_i² IS the
# quadrature of the integral: the linear fit's rows and the refine's LM on e
# minimize the integral itself.
# The nodes cluster at both endpoints, where profiles diverge worst;
# Clenshaw–Curtis (not Gauss–Chebyshev, whose native weight is 1/√(1−x²))
# carries the weights of the plain dθ integral and is exponentially accurate
# on smooth profiles. The region enters as w's factor `_coverage` (above).
#
# NON-RADIAL TERMS: tangential/thin-prism decentering has no radial
# representation in any symmetric target. A SOURCE contributes its radial part
# (decentering stripped, warned when non-negligible); a forward TARGET's linear
# fit solves its radial factor's numerator and denominator with its decentering
# terms at zero, and its refine moves its projection's coefficients and that
# factor, its decentering held; a lift TARGET moves every coefficient.

# Clenshaw–Curtis on [0, b]: n+1 Chebyshev extrema nodes + weights for ∫₀ᵇ f dθ.
function _clenshaw_curtis(n::Int, b::Float64)
    θ = [b / 2 * (1 - cos(π * i / n)) for i in 0:n]
    q = Vector{Float64}(undef, n + 1)
    for i in 0:n
        s = 1.0
        for k in 1:fld(n, 2)
            bk = (2k == n) ? 1.0 : 2.0
            s -= bk * cos(2k * π * i / n) / (4k * k - 1)
        end
        q[i + 1] = ((i == 0 || i == n) ? 1.0 : 2.0) * s / n
    end
    q .*= b / 2
    return θ, q
end

# The size of what VGC's `radial_part` strips from a lens (its tangential,
# thin-prism and other non-radial terms): the magnitude of what Core's
# `RadialSymmetry` trait flags, read only for a lens it calls asymmetric (for a
# symmetric `∘` composition `radial_part` is the bare projection, so this
# would count its radial coefficients).
_decentering(::VgtkCore.Cameras.RadiallySymmetric, l::AbstractLensModel) = 0.0
_decentering(_, l::AbstractLensModel) = sqrt(max(sum(abs2, parameter_vector(l)) - sum(abs2, parameter_vector(radial_part(l))), 0.0))

# The target's anchor: its zero lens (the double sphere at ξ = α = ½, inside the logit's interval) — the start
# the fit-then-refine recipe refines from for a family with no linear form, and the lens the linear fit fills in.
_target_anchor(::Type{L}) where {L} = zero(L)
_target_anchor(::Type{L}) where {L <: Lens{<:DoubleSphere}} = (z = zero(L); Lens(DoubleSphere(0.5, 0.5), z.distortion))

# The fitted domain of the target family `L` on a source's domain [0, θ_source]: the source's, which must lie inside
# the family's own view-angle limit (`_family_limit`, Core's `view_angle_limit`). A region reaching past it is refused,
# never fitted over a clipped field: no family represents the source where it images nothing. The hard limit only, no
# margin (near a limit the fit is ill-conditioned: the caller's choice of region).
function _family_domain(::Type{L}, θ_source) where {L}
    limit = _family_limit(L)
    θ_source <= limit || throw(ViewAngleLimitError(L, Float64(θ_source), Float64(limit)))
    θ_source > 0.02 || throw(ArgumentError("CameraRegression: empty fit domain (θ_max = $θ_source)"))
    return θ_source
end
"""
    ViewAngleLimitError <: Exception

The refusal of a camera-from-camera regression ([`CameraRegression`](@ref), the regression's refine ([`CameraRegressionProblem`](@ref)),
the linear fit then its refine) whose region reaches past the target family's view-angle limit: the family cannot
represent the source there, and it is never fitted over a clipped field. Its fields carry the evidence, so a caller
can catch it and record the case (a fisheye × rational cell as not applicable, quoting the angle) without reading the
message:

- `family::Type`: the target lens family;
- `field_angle::Float64`: the region's largest view angle off the source's axis, in RADIANS (the source's own limit
  where the region reaches past the radii it images);
- `limit::Float64`: the family's view-angle limit, in RADIANS (Core's `view_angle_limit` of the family: the
  perspective plane's `π/2 − 10⁻³` for a gnomonic family, which applies its distortion on that plane).

`showerror` prints the refusal: for a gnomonic family, "this target applies its distortion on the perspective plane
(θ < 90°), but the region reaches <θ>°. Use a lift (division) model, or the same radial factor in an equidistant
frame"; for any other, its limit and the region's angle.

```julia
try
    _fit_camera(L, camera, region)
catch e
    e isa ViewAngleLimitError || rethrow()
    rad2deg(e.field_angle), rad2deg(e.limit)        # the measured field and the family's limit, degrees
end
```
"""
struct ViewAngleLimitError <: Exception
    family::Type
    field_angle::Float64
    limit::Float64
end
Base.showerror(io::IO, e::ViewAngleLimitError) = print(io, "ViewAngleLimitError: ", _beyond_family_message(e.family, e.field_angle, e.limit))
# The message: a gnomonic family applies its distortion on the perspective plane (x = X/Z), which ends at 90°; any other
# family at its own view-angle limit.
_beyond_family_message(::Type{L}, θ, limit) where {L <: Lens{Perspective}} =
    "$L: this target applies its distortion on the perspective plane (θ < 90°), but the region reaches " *
    "$(round(rad2deg(θ); digits = 1))°. Use a lift (division) model, or the same radial factor in an equidistant frame"
_beyond_family_message(::Type{L}, θ, limit) where {L} =
    "$L: the family images view angles up to its view-angle limit $(round(rad2deg(limit); digits = 1))°, but the region reaches " *
    "$(round(rad2deg(θ); digits = 1))°. Fit over a region inside it, or choose a family that images the field"

# The representable limit of a target FAMILY, before its parameters exist: a
# family whose domain its parameters do not move (the perspective plane, the
# fixed fisheye projections) answers VGC's own `view_angle_limit` (the one owner
# of the edge and its margin); every other family the sphere's.
_family_limit(::Type{<:Lens{F}}) where {F <: Union{Perspective, Equidistant, Stereographic, Equisolid, Orthographic}} =
    view_angle_limit(Lens(F()))
_family_limit(::Type) = view_angle_limit(Lens(Equidistant()))

# Clenshaw–Curtis nodes on [0, b] of the view angle, the source's radii there
# and the density w (`ImageMeasure()`: r·|dr/dθ|, the radius differentiated exactly,
# ForwardDiff through the source's `projected_radius`). The radii are the plain
# `projected_radius` — the regression's targets, bit for bit what a lens of the
# source's own family gives back — and the Dual evaluation runs for `ImageMeasure()`
# only, for its dr/dθ.
function _forward_samples(srcr, b::Float64, n::Int, weight::AbstractImageMeasure)
    ts, qs = _clenshaw_curtis(n, b)
    rA = map(t -> Float64(projected_radius(srcr, t)), ts)
    return ts, qs, rA, _sample_density(weight, srcr, rA, ts)
end
_forward_samples(_srcr, _b, _n, weight) = throw(ArgumentError(
    "CameraRegression: weight must be ImageMeasure(), SolidAngleMeasure() or UniformMeasure(), got $(repr(weight))"))
_sample_density(::UniformMeasure, _srcr, _rA, ts) = ones(length(ts))
_sample_density(::SolidAngleMeasure, _srcr, _rA, ts) = sin.(ts)
_sample_density(::ImageMeasure, srcr, rA, ts) = map((r, t) -> max(r * abs(last(_radius_with_jacobian(srcr, t))), 0.0), rA, ts)
# The source's radius r(θ) and dr/dθ, exact, from ONE forward-mode Dual
# evaluation of its `projected_radius` (the value part is the plain radius to
# its rounding: a lens's Dual path may differ from its plain one in the last
# bits, measured ≤ 2 ulp on the lens-family cases, so only dr/dθ is used).
function _radius_with_jacobian(srcr, θ::Float64)
    T = typeof(ForwardDiff.Tag(_radius_with_jacobian, Float64))
    r = projected_radius(srcr, ForwardDiff.Dual{T}(θ, 1.0))
    return Float64(ForwardDiff.value(r)), Float64(ForwardDiff.partials(r, 1))
end

# The fraction of the azimuths along which radius `ρ` still lies in the region (a
# relative slack of 1e-9 for the bisection's rounding at the outermost radius).
_coverage(exits, ρ) = count(e -> e >= ρ * (1 - 1.0e-9), exits) / length(exits)

# ==============================================================================
# The spline targets: a quadrature on the image, penalized linear least squares
# ==============================================================================

# The quadrature of the region: the pixel centres (COLMAP) in the region on a
# lattice of `stride` pixels (Core's `pixel_centers`) — the fit's points, and the
# held-out check's offset by half a stride — with the source's rays there (a
# point the source does not image is dropped) and the held-out points' edge band.
#
# `samples(source, pixels)` is the source's datum per pixel, NaN where it images
# none: its rays (`_source_rays`, the default, on the KernelAbstractions backend
# `device`) or its observation lines (`_source_lines`); the result's `fit_rays` and
# `held_rays` hold those data.
_image_quadrature(source, region; device = default_device()) = _image_quadrature(_rays_on(device), source, region)
function _image_quadrature(samples::F, source, region) where {F}
    box = Rect2(region)   # an ArgumentError for the whole plane: the region must be bounded
    lo, hi = minimum(box), maximum(box)
    extent = maximum(hi - lo)
    stride = max(2, 2 * round(Int, minimum(hi - lo) / 1000))
    W, H = ceil(Int, hi[1]), ceil(Int, hi[2])
    (W > 0 && H > 0) || throw(ArgumentError("CameraRegression: the region $box lies outside the image quadrant"))
    u0, v0 = max(1, floor(Int, lo[1]) + 1), max(1, floor(Int, lo[2]) + 1)
    lattice(off) = pixel_centers(region, (u0 + off):stride:W, (v0 + off):stride:H)
    function imaged(pixels)
        data = samples(source, pixels)
        keep = findall(_is_finite_sample, data)
        return pixels[keep], data[keep]
    end
    fit_px, fit_rays = imaged(lattice(0))
    held_px, held_rays = imaged(lattice(stride ÷ 2))
    (length(fit_px) >= 16 && !isempty(held_px)) ||
        throw(ArgumentError("CameraRegression: the source images too few points of the region ($(length(fit_px)))"))
    edge = map(p -> _in_edge_band(region, p), held_px)
    return (; region, stride, extent, fit_px, fit_rays, held_px, held_rays, edge)
end

# The source's rays at `pixels`: Core's batched `backproject` on the backend `device`
# (one kernel for any camera with a device form; the rays come back to the host as
# `SVector{3}`s), NaN where it images none.
_source_rays(source, pixels, device) = backproject(source, pixels; device)
# the samples of the quadrature on `device`: the rays, or the lines (below)
_rays_on(device) = (source, pixels) -> _source_rays(source, pixels, device)
_lines_on(device) = (source, pixels) -> _source_lines(source, pixels, device)

# The source's observation lines at `pixels`, `(origin, unit direction)`, NaN where
# it images none: a non-central model's `Ray3`s (plain metres), and for a central
# source its rays through the projection centre, the origin.
function _source_lines(source::NoncentralSplineModel, pixels, _)
    return map(pixels) do p
        r = backproject(source, p)                       # NaN where the source images nothing
        (SVector{3, Float64}(r.origin), SVector{3, Float64}(r.direction))
    end
end
_source_lines(source, pixels, device) = map(r -> (zero(SVector{3, Float64}), normalize(r)), _source_rays(source, pixels, device))

_is_finite_sample(r::StaticVector) = all(isfinite, r)
_is_finite_sample(l::Tuple) = all(_is_finite_sample, l)

# Whether a point lies within `_EDGE_BAND_PX` of the region's edge: a point at
# that distance on one of 16 directions leaves the region (a convex region's
# distance to its edge, to the 16-gon's chord).
_in_edge_band(region, p) = any(e -> Point2{Float64}((p + _EDGE_BAND_PX * e)...) ∉ region, _EDGE_DIRECTIONS)
const _EDGE_DIRECTIONS = ntuple(k -> SVector(cospi((k - 1) / 8), sinpi((k - 1) / 8)), 16)

# The normalized points `x = K⁻¹u` of the pixels `pixels`: Core's one pixel →
# normalized map (`normalized_point`, what a camera's `backproject` applies), so a
# pixel's lattice coordinate in the fit is the one the fitted camera evaluates.
_normalized_points(K, pixels::AbstractVector) = map(u -> SVector{2, Float64}(VgtkCore.normalized_point(K, SVector{2, Float64}(u))), pixels)

# One sample's design row: the 16 controls of its spline window and their
# weights, at their nodes' linear indices in a `ny`-row control matrix (column-major,
# the order `_penalized_solve` reads its solution back in), the window's columns
# outer, its rows inner: increasing, as a CSC column needs.
@inline function _design_row(window, ny::Int)
    ix, iy, wx, wy = window
    # control [iy - 3 + r, ix - 3 + c] (spline_window's layout) at linear index (column − 1)·ny + row
    idx = SVector{16, Int}(ntuple(k -> (ix - 3 + (k - 1) ÷ 4) * ny + iy - 3 + (k - 1) % 4 + 1, Val(16)))
    w = SVector{16, Float64}(ntuple(k -> wx[(k - 1) ÷ 4 + 1] * wy[(k - 1) % 4 + 1], Val(16)))
    return (idx, w)
end

# The design rows of the points `pts` on the `ny × nx` lattice over `area`.
_design_rows(area, (ny, nx), pts) = pointwise!(
    p -> _design_row(spline_window(area, (ny, nx), p), ny), Vector{Tuple{SVector{16, Int}, SVector{16, Float64}}}(undef, length(pts)), pts
)

# The right-hand side of a solve: one row per sample, one column per component.
_rhs_matrix(vs::AbstractVector{<:StaticVector{K}}) where {K} = [v[k] for v in vs, k in 1:K]

# The P-spline least squares of an `ny × nx` lattice: the controls minimizing
# ‖A c − B‖² + λ(‖Dₓ³c‖² + ‖Dᵧ³c‖²) for the design rows `rows` and the targets `B`
# (one column per component), λ = `_PSPLINE_BETA` · penalty_scale(tr AᵀA, nodes, m̄ of Δ³); the
# controls as an `ny × nx` matrix of `SVector{K}` (node `i` of the design rows' linear
# index, `_design_row`'s column-major order, holding row `i` of the solution) and λ.
function _penalized_solve(rows::AbstractVector, B::Matrix{Float64}, ny::Int, nx::Int, ::Val{K}) where {K}
    _check_lattice_size(ny, nx)
    N = length(rows)
    rowval = Vector{Int}(undef, 16N)
    nzval = Vector{Float64}(undef, 16N)
    for (i, (idx, w)) in enumerate(rows)
        rowval[(16i - 15):16i] .= idx
        nzval[(16i - 15):16i] .= w
    end
    all(i -> 1 <= i <= ny * nx, rowval) ||
        throw(ArgumentError("CameraRegression: a design row reads a control outside the $ny × $nx lattice"))   # the CSC constructor does not check
    At = SparseMatrixCSC(ny * nx, N, collect(1:16:(16N + 1)), rowval, nzval)
    AtA = At * transpose(At)
    D = difference_rows((ny, nx), 3)   # Core's Δ³ rows along both lattice axes
    λ = _PSPLINE_BETA * penalty_scale(sum(diag(AtA)), size(AtA, 1), _lattice_m̄(ny, nx, D))
    M = AtA + λ * (transpose(D) * D)
    AtB = Matrix(At * B)
    F = cholesky(Symmetric(M); check = false)
    X = issuccess(F) ? F \ AtB : lu(M) \ AtB   # a pivot lost to rounding: the sparse LU, never a dense copy
    controls = reshape([SVector{K, Float64}(ntuple(k -> X[i, k], Val(K))) for i in axes(X, 1)], ny, nx)
    return controls, λ
end

# The third-difference penalty and the cubic window need at least 4 nodes per axis
# (ChartSpline's own bound).
_check_lattice_size(ny::Integer, nx::Integer) = (ny >= 4 && nx >= 4) || throw(
    ArgumentError("CameraRegression: a uniform cubic lattice needs at least 4 × 4 nodes, got $ny × $nx")
)

# An error at the held-out points (pixels, or metres for a line offset): its
# maximum, rms and edge-band maximum, and the errors themselves.
function _held_out_errors(err::AbstractVector{Float64}, edge::AbstractVector{Bool})
    return (; max = maximum(err), rms = rms(err), max_edge = any(edge) ? maximum(err[edge]) : 0.0, values = err)
end

_check_tolerance(tolerance::Real) =
    tolerance > 0 || throw(ArgumentError("CameraRegression: tolerance must be positive, got $tolerance"))

# The spacing search's bracket: from 4 cells along the longer side (of the
# chart, or of the image) up to a cell of three quadrature strides (fewer
# points per cell leave it to the penalty).
_max_cells(extent::Real, stride::Integer) = max(1, floor(Int, extent / (3 * stride)))

# THE spacing search of the spline targets (the backward lattice and the forward
# spline): `fit(cells)` the fit with `cells` knot cells along the longer side,
# its held-out maximum `errors.max`. Doubling from 4 cells to the first count that
# meets `tolerance`, then bisection between it and the last that did not: the
# LARGEST spacing that meets it, `(Success, ToleranceMet)`; `(MaxIters, IterationCap)` with what the
# finest spacing reached when `cells_max` does not meet it (the termination record). Each fit is an outer
# iteration (the fit's inputs change, the estimator repeats); their count is the
# third value.
function _spacing_search(fit::F, tolerance::Real, cells_max::Int) where {F}
    meets(r) = r.errors.max <= tolerance
    outer_iterations = 1
    lower = 0
    cells = min(4, cells_max)
    best = fit(cells)
    while !meets(best)
        lower = cells
        cells == cells_max && return best, (ReturnCode.MaxIters, IterationCap), outer_iterations
        cells = min(2cells, cells_max)
        best = fit(cells)
        outer_iterations += 1
    end
    upper = cells
    while upper - lower > 1
        mid = (lower + upper) ÷ 2
        r = fit(mid)
        outer_iterations += 1
        if meets(r)
            upper, best = mid, r
        else
            lower = mid
        end
    end
    return best, (ReturnCode.Success, ToleranceMet), outer_iterations
end

# ------------------------------------------------------------------------------
# The backward lattice: a SplineLens camera's, or a NoncentralSplineModel's
# ------------------------------------------------------------------------------
#
# One body for both targets: the quadrature of the source's data, then (unless
# the lattice is given) the spacing search over Core's full-image lattice on the
# source's image (`spline_lattice`: the calibrated area is the image, K the
# source's own; the region restricts the quadrature only) — at each spacing the
# design rows on the normalized points x = K⁻¹u, ONE penalized solve, the model
# and the held-out errors. The target type selects the data (`_grid_samples`),
# the right-hand side, the model built from the controls and the errors.

# What every lattice of one fit shares: the source's image, its model, the
# lattice's K and normalized area (the same for every grid size: the image and
# K are), the quadrature and its normalized points, the right-hand side and its
# anchor, and the held-out check's source side (`_held_out`).
function _grid_data(::Type{G}, source::BoundedCamera, region, device) where {G}
    size = extent(source)   # Core's: the bound's whole-pixel image
    cam = model(source)
    q = _image_quadrature(_grid_samples(G, device), cam, region)
    rhs, anchor = _grid_rhs(G, q)
    base = spline_lattice(SplineLens, _lattice_source(cam), size; grid_size = (4, 4))
    K = base.intrinsics
    held = _held_out(G, cam, q, K, device)
    return (;
        size, cam, q, K, area = base.lens.backward.area, xs = _normalized_points(K, q.fit_px), held,
        B = _rhs_matrix(rhs), anchor, region, ncomp = Val(length(eltype(rhs))),
    )
end
# The camera whose layout (K, the image's lattice) a fit takes: a central camera
# as it is, a non-central model's central part (the same K).
_lattice_source(cam::CameraModel) = cam
_lattice_source(m::NoncentralSplineModel) = central_model(m)

# The P-spline solve on one lattice of `grid_size` (columns, rows) — the design
# rows, ONE penalized solve, the model and its held-out errors: the one
# implementation `PSpline` runs once and `CameraRegression`'s spacing search at
# every spacing it tries.
function _pspline_grid(::Type{G}, g, grid_size) where {G}
    gw, gh = Int.(Tuple(grid_size))
    rows = _design_rows(g.area, (gh, gw), g.xs)
    controls, λ = _penalized_solve(rows, g.B, gh, gw, g.ncomp)
    fitted = _grid_model(G, g, controls)
    errors, family = _grid_errors(fitted, g.held, g.anchor)
    return (; fitted, errors, family = (; family..., n_held_out_dropped = g.held.n_dropped), λ, grid_size = (gw, gh))
end
# The lattice the spacing search chose (or `grid_size`, when given: no search,
# the tolerance read off it): the solve, its termination record and its outer iterations.
function _backward_search(::Type{G}, g, grid_size, tolerance::Real) where {G}
    if grid_size !== nothing
        r = _pspline_grid(G, g, grid_size)
        return r, (r.errors.max <= tolerance ? (ReturnCode.Success, ToleranceMet) : (ReturnCode.MaxIters, IterationCap)), 0
    end
    W, H = Int(g.size.width), Int(g.size.height)
    return _spacing_search(cells -> _pspline_grid(G, g, _lattice_grid_size(W, H, cells)), tolerance, _max_cells(max(W, H), g.q.stride))
end

# (a lattice fit keeps the source's frame: the identity rotation; it measures no symmetry)
_grid_metadata(r, g, extra::NamedTuple) = CameraFitMetadata(
    g.region, ImageMeasure(), r.errors.max, r.errors.max_edge,
    (; λ = r.λ, grid_size = r.grid_size, stride = g.q.stride, extra..., r.family...), _source_to_fitted(nothing), NaN, r.errors.values
)

function _pspline_fit(
        ::Type{G}, source, region, grid_size::Tuple{Integer, Integer}; device = default_device(),
        support = source isa BoundedCamera ? VgtkCore.valid_domain(source) : nothing
    ) where {G <: Union{SplineLens, NoncentralSplineModel}}
    support === nothing || VgtkCore.check_region_support(support, region; who = "PSpline")   # Core's one guard (a bounded source)
    g = _grid_data(G, source, region, device)
    r = _pspline_grid(G, g, grid_size)
    return FitResult(r.fitted, ReturnCode.Success, ClosedForm, SolveStats(), r.errors.rms, length(g.q.fit_px), _grid_metadata(r, g, (;)))
end

# The mean positive eigenvalue of a full `ny × nx` lattice's Δ³ operator `D` (its DᵀD), once per
# lattice size: its rank is a sparse QR, and the spacing search fits the same sizes again.
const _LATTICE_M̄ = Dict{Tuple{Int, Int}, Float64}()
const _LATTICE_M̄_LOCK = ReentrantLock()
_lattice_m̄(ny::Integer, nx::Integer, D) = lock(() -> get!(() -> mean_positive_eigenvalue(D), _LATTICE_M̄, (Int(ny), Int(nx))), _LATTICE_M̄_LOCK)

# The spacing search's lattice (the backward's and the forward's): `cells` cells along
# the longer of the widths `(w₁, w₂)`, the spacing h = max(w) / cells, and Core's node
# counts at it (`default_spline_grid`: ⌈wᵢ / h⌉ + 3 per axis) — the spacing and the counts
# `(n₁, n₂)` along the two axes (x, y).
function _knot_counts(w1::Real, w2::Real, cells::Integer)
    h = max(w1, w2) / cells
    return h, VgtkCore.default_spline_grid(w1, w2; spacing = h)
end
# The image's lattice of `cells` cells along its longer side, as Core's
# `grid_size` (columns, rows).
_lattice_grid_size(W::Integer, H::Integer, cells::Integer) = last(_knot_counts(W, H, cells))

# The refusal of a source without an image (not a BoundedCamera) for a spline target's full-image lattice.
_no_image(source) = throw(
    ArgumentError(
        "CameraRegression of a spline target: a $(nameof(typeof(source))) source has no image for the lattice's full-image layout; " *
            "bound it by its sensor or extent, `BoundedCamera(model, sensor)`"
    )
)
_grid_data(::Type, source, region, device) = _no_image(source)   # any other source has no image for the lattice
# A function of the pixel has neither an image nor a K: its route is the SplineLens
# camera of the function (Core's source constructor, which gauges K), bounded.
_no_image(::Function) = throw(
    ArgumentError(
        "CameraRegression of a spline target: a function of the pixel has no image and no K; fit the SplineLens camera of it, " *
            "`CameraRegressionProblem(SplineLens, BoundedCamera(CameraModel(SplineLens, f, size; init = :quasi_interpolate), size), region)` solved by `CameraRegression(; tolerance)`"
    )
)

_grid_samples(::Type{SplineLens}, device) = _rays_on(device)
_grid_rhs(::Type{SplineLens}, q) = (q.fit_rays, nothing)
# The camera of the solved controls: Core's one SplineLens constructor, on the
# image's lattice with the lattice's K (the controls kept as solved).
_grid_model(::Type{SplineLens}, g, controls) = CameraModel(SplineLens, controls, g.size; intrinsics = g.K)
_held_out(::Type{SplineLens}, source, q, K, device) = _held_out(source, q, K, normalize.(q.held_rays), nothing, device)
_grid_errors(fitted::CameraModel, held, _) = (_held_out_errors(_direction_errors(fitted, held), held.edge), (;))

# ------------------------------------------------------------------------------
# NoncentralSplineModel
# ------------------------------------------------------------------------------
#
# The same design as the central lattice, on lines: Core's full-image lattice,
# the region restricting the quadrature only, ONE penalized solve for both
# splines (the unit directions and the points are columns of one right-hand side
# over one design). A line's point is not data — any point of the line is the
# same line — so the fit pins it: every quadrature line contributes its point
# closest to c*, the least-squares point nearest to all of them (Core's
# `NearestPoint`). The points then vary as little as the lines allow, and a
# central source's are c* itself. Anchoring on a plane instead (the pupil plane
# z = const) explodes for rays near and past 90°, where the plane meets the
# line far away or never.

# `CameraRegression` on a NoncentralSplineModel target: the direction and point splines on one lattice, one solve
function _fit_camera(
        ::Type{NoncentralSplineModel}, source, region;
        tolerance::Real, grid_size::Union{Nothing, Tuple{Integer, Integer}} = nothing, device = default_device(),
        support = source isa BoundedCamera ? VgtkCore.valid_domain(source) : nothing
    )
    _check_tolerance(tolerance)
    support === nothing || VgtkCore.check_region_support(support, region; who = "CameraRegression")   # Core's one guard (a bounded source)
    g = _grid_data(NoncentralSplineModel, source, region, device)
    r, code, n = _backward_search(NoncentralSplineModel, g, grid_size, tolerance)
    return FitResult(
        r.fitted, code..., SolveStats(), r.errors.rms, length(g.q.fit_px),
        _grid_metadata(r, g, (; tolerance = Float64(tolerance), outer_iterations = n))
    )
end

_grid_samples(::Type{NoncentralSplineModel}, device) = _lines_on(device)

# The right-hand side: the unit direction, and the line's point closest to c*
# relative to c* (the solve is translation-equivariant: a B-spline's weights sum
# to one and the third differences vanish on constants); c* the anchor.
function _grid_rhs(::Type{NoncentralSplineModel}, q)
    center = solve(EstimationProblem(VgtkCore.Point, [o => d for (o, d) in q.fit_rays]), NearestPoint()).u
    return [vcat(d, o + dot(center - o, d) * d - center) for (o, d) in q.fit_rays], center
end

# A control of the joint solve split into its direction and its absolute point.
_direction_control(x::SVector{6}) = SVector{3, Float64}(x[1], x[2], x[3])
_point_control(x::SVector{6}, center) = SVector{3, Float64}(x[4] + center[1], x[5] + center[2], x[6] + center[3])

_grid_model(::Type{NoncentralSplineModel}, g, controls) = NoncentralSplineModel(
    g.K, ChartSpline(g.area, _direction_control.(controls)), ChartSpline(g.area, _point_control.(controls, Ref(g.anchor)))
)
_held_out(::Type{NoncentralSplineModel}, source, q, K, device) = _held_out(source, q, K, last.(q.held_rays), first.(q.held_rays), device)
function _grid_errors(fitted::NoncentralSplineModel, held, center)
    e, offsets = _line_errors(fitted, held)
    return e, (; center, max_offset = offsets.max, rms_offset = offsets.rms, max_offset_edge = offsets.max_edge)
end

# The fitted direction and point splines at a normalized point, continued past
# their area as the fit's design is.
_fitted_direction(cam::CameraModel, x) = cam.lens.backward(x)
_fitted_direction(m::NoncentralSplineModel, x) = m.directions(x)

# The held-out DIRECTION error of a fitted lattice (either target) in pixels: at
# each held-out pixel the ANGLE between the fitted direction and the source's
# unit direction `d`, scaled to pixels by the lattice K's focal length (`f·angle`,
# `_focal_px`). Evaluated directly through the fitted spline at x = K⁻¹u
# (continued past the calibrated area as the fit's design is): no projection, no
# seed, so no solver tolerance floors it; and no pixel mapping through the
# source's back-projection Jacobian, whose pseudo-inverse blows up where the
# source's ray field degenerates (near a Schöps source's domain edge it reported
# 10⁵ px for a 17 px angle).
#
# Everything of the check but the fitted spline is the source's and is computed
# ONCE per fit (`_held_out`), not per spacing: the unit directions at the held-out
# pixels (only where the source images a finite ray: the quadrature drops the
# others), their normalized points and the edge band. Each spacing then
# evaluates the fitted direction per held-out pixel (`pointwise!`).
function _held_out(source, q, K, directions, origins, device)
    px = q.held_px
    return (;
        px, xs = _normalized_points(K, px), directions, origins, f = _focal_px(K),
        edge = q.edge, n_dropped = 0,
    )
end
_direction_errors(fitted, held) = pointwise!(
    (x, d) -> held.f * _direction_angle(fitted, x, d), Vector{Float64}(undef, length(held.px)), held.xs, held.directions
)
# The angle (radians) between the fitted direction at `x` and the unit direction `d`, `atan(‖f × d‖, f·d)` (exact at
# small and large angles alike).
@inline function _direction_angle(fitted, x, d)
    f = SVector{3, Float64}(_fitted_direction(fitted, x))
    return atan(norm(cross(f, d)), dot(f, d))
end
# The focal length (px) of a calibration `K`: the mean of its two axes' pixels per normalized unit.
function _focal_px(K)
    x0 = VgtkCore.normalized_point(K, SVector(0.0, 0.0))
    fx = 1 / (VgtkCore.normalized_point(K, SVector(1.0, 0.0)) - x0)[1]
    fy = 1 / (VgtkCore.normalized_point(K, SVector(0.0, 1.0)) - x0)[2]
    return (fx + fy) / 2
end

# The held-out errors of a fitted non-central model against the source's lines,
# over the kept held-out pixels: the direction error in pixels (above) and the
# LINE OFFSET `‖(I − ddᵀ)(o_fit − o_src)‖`, the distance from the source's
# point to the fitted line's point across the source's direction, in the
# source's length unit (plain metres), through the fitted point spline.
function _line_errors(fitted::NoncentralSplineModel, held)
    offset = pointwise!(
        (x, o, d) -> _line_offset(fitted, x, o, d), Vector{Float64}(undef, length(held.px)), held.xs, held.origins, held.directions
    )
    return _held_out_errors(_direction_errors(fitted, held), held.edge), _held_out_errors(offset, held.edge)
end
# One held-out line offset at the normalized point `x`: the fitted point's offset
# from the source's `o` across the source's unit direction `d`. The dot product is
# written out: StaticArrays' `dot` is an `@simd` reduction, which LLVM may
# reassociate differently where it inlines (a batch's closure against a scalar
# call), so the same offset would differ in its last bit by call site.
@inline function _line_offset(fitted::NoncentralSplineModel, x, o, d)
    Δ = SVector{3, Float64}(fitted.points(x)) - o
    return norm(Δ - (Δ[1] * d[1] + Δ[2] * d[2] + Δ[3] * d[3]) * d)
end

# ------------------------------------------------------------------------------
# SplineLens: the backward lattice and the forward spline of one camera
# ------------------------------------------------------------------------------

function _fit_camera(
        ::Type{SplineLens}, source::BoundedCamera, region;
        tolerance::Real, grid_size::Union{Nothing, Tuple{Integer, Integer}} = nothing, forward::Bool = true,
        lattice_spacing = nothing, device = default_device(), support = nothing
    )
    _check_tolerance(tolerance)
    # a SplineLens source: the exact resample (extend, subdivide, turn), never a least-squares refit. Its region may run
    # past its valid domain (the extension's job), but a `support` the caller states is checked: a re-gridded camera's
    # calibration's (its lattice wider than where it was calibrated) is never extended past
    if _is_spline_camera(model(source))
        grid_size === nothing || throw(ArgumentError(
            "CameraRegression of a SplineLens: a SplineLens source is resampled exactly — its lattice extended to the region and " *
                "subdivided by integers — so `grid_size` chooses no lattice: give the target cell size, `lattice_spacing` (px)"))
        support === nothing || VgtkCore.check_region_support(support, region; who = "CameraRegression")
        return _exact_resample(model(source), source, region; tolerance, lattice_spacing, forward, device)
    end
    lattice_spacing === nothing || !(model(source) isa CameraModel) || throw(ArgumentError(
        "CameraRegression of a SplineLens: `lattice_spacing` resamples a SplineLens source; a $(nameof(typeof(model(source)))) source's lattice is fitted (`grid_size`, or the spacing search to `tolerance`)"))
    VgtkCore.check_region_support(something(support, VgtkCore.valid_domain(source)), region; who = "CameraRegression")   # Core's one guard
    # the source on its optical axis (a physical K is its own axis), then the lattice of `grid_size` (or the spacing
    # search's) fitted to its rays
    gauge = _source_axis_gauge(model(source), source, region, grid_size, tolerance, device)
    back, code, family = _spline_backward(gauge.camera, VgtkCore.with_model(source, gauge.camera), region, grid_size, tolerance, device)
    code = worst_retcode(code, gauge.code)   # Core's record of several stages: the most severe, the axis's on a tie (as before 0.11.6)
    out, code, ff = _forward_stage(back.camera, code, region, tolerance, forward, device)
    return FitResult(
        out, code..., SolveStats(), back.errors.rms, back.n,
        CameraFitMetadata(
            region, ImageMeasure(), back.errors.max, back.errors.max_edge, (; family..., tolerance = Float64(tolerance), forward = ff),
            gauge.rotation, gauge.symmetry_residual, back.errors.values,
        )
    )
end

# The axis gauge of a central source; a source that bounds no central CameraModel is refused before any fit
# (`_spline_backward`'s fallback, which throws).
_source_axis_gauge(m::CameraModel, source, _region, _grid_size, _tolerance, device) =
    _axis_gauge(VgtkCore.Cameras.IntrinsicsRole(lens(m)), m, source, device)
_source_axis_gauge(m, source, region, grid_size, tolerance, device) = _spline_backward(m, source, region, grid_size, tolerance, device)

# The source of a SplineLens target in the frame its backward and forward are fitted in. A GAUGE-K source's ẑ is where
# its frame put it: the camera is turned so ẑ is its optical axis and its principal point that axis's pixel
# (`OpticalAxis`, Core's `axis_gauged`: exact, every ray turned by R, the forward dropped), the fit's rotation the
# optical axis's. A physical source takes its K and its ẑ, the axis already: the identity. The axis is fitted over the
# source's bound (its `imaged_region`), not the fit's region. The camera, the rotation, the symmetry residual and the
# optical axis fit's retcode.
_axis_gauge(::VgtkCore.Cameras.FreeIntrinsics, cam, source::BoundedCamera, _device) =
    (; camera = cam, rotation = _source_to_fitted(nothing), symmetry_residual = NaN, code = (ReturnCode.Success, NoRule))
function _axis_gauge(::VgtkCore.Cameras.GaugeIntrinsics, src, source::BoundedCamera, device)
    cam = _without_forward(src)   # camera_poses_spline.jl: the axis of the backward alone
    r = _optical_axis(VgtkCore.with_model(source, cam); device)
    K = calibration_matrix(r.u)
    R = r.metadata.rotation
    camera = VgtkCore.axis_gauged(cam, rotation(R), K)
    return (; camera, rotation = R, K, r.metadata.symmetry_residual, code = (r.retcode, r.stop_rule))
end

# The forward stage of a SplineLens target whose backward is `cam` (`forward = true`): the camera with its forward, the
# termination record with the forward's folded in (the most severe), and the forward's family record (`nothing` without).
function _forward_stage(cam, code, region, tolerance, forward, device)
    forward || return cam, code, nothing
    fwd = _forward_spline(cam, region, tolerance, device)
    ff = (; spacing = fwd.r.h, counts = fwd.r.counts, λ = fwd.r.λ, outer_iterations = fwd.n,
        max_px = fwd.r.errors.max, max_px_edge = fwd.r.errors.max_edge, rms = fwd.r.errors.rms)
    return _with_forward(cam, fwd.spline), worst_retcode(code, fwd.code), ff
end

# Any other source has no image for the lattice — a bare camera model as well (it
# is not the lens-family regression's: `SplineLens` names the spline target).
_fit_camera(::Type{SplineLens}, source, region; kwargs...) = _no_image(source)
_fit_camera(::Type{SplineLens}, source::CameraModel, region; kwargs...) = _no_image(source)
_fit_camera(::Type{SplineLens}, source::NoncentralSplineModel, region; kwargs...) = _no_image(source)

# The backward of the SplineLens target from a non-spline central source `src` on its axis (`source` its bound): the
# P-spline lattice fitted to its rays (`grid_size`, or the spacing search to `tolerance`). Its camera, its errors and
# point count, the termination record and the central fields of the family, with the share of the image the fit has no
# source ray in (`extrapolated_fraction`, below). A SplineLens source never comes here (`_exact_resample`).
_spline_backward(::CameraModel, source, region, grid_size, tolerance, device) = _lattice_backward(source, region, grid_size, tolerance, device)
function _lattice_backward(source, region, grid_size, tolerance, device)
    g = _grid_data(SplineLens, source, region, device)
    r, code, n = _backward_search(SplineLens, g, grid_size, tolerance)
    family = (; λ = r.λ, grid_size = r.grid_size, stride = g.q.stride, outer_iterations = n, r.family..., extrapolated_fraction = _extrapolated_fraction(g.q, g.size))
    return (; camera = r.fitted, r.errors, n = length(g.q.fit_px)), code, family
end
_spline_backward(src, source, region, grid_size, tolerance, device) = throw(
    ArgumentError("CameraRegression of a SplineLens: the source must bound a central CameraModel, got a $(nameof(typeof(src))) (a non-central model fits `NoncentralSplineModel`)")
)

# The share of the image's area — the full-image lattice's — where the fit has no source ray: outside the region, or
# inside it where the source images none (each fitted quadrature pixel stands for `stride²` of area), so the penalty
# alone holds the lattice there. Only the quadrature pixels inside the image count (a region's box may run past its
# right or bottom edge).
_extrapolated_fraction(q, image_size) =
    clamp(1 - count(p -> p[1] <= image_size.width && p[2] <= image_size.height, q.fit_px) * q.stride^2 / VgtkCore.area(image_size), 0.0, 1.0)

# The SplineLens camera `cam` with the forward spline `forward`: its K, backward and presence kept.
_with_forward(cam, forward) = CameraModel(cam.intrinsics, SplineLens(cam.lens.backward; forward, present = cam.lens.present))

function _forward_spline_fit(camera::BoundedCamera{<:CameraModel{<:VgtkCore.AbstractIntrinsics, <:SplineLens}};
                            tolerance::Real, region = VgtkCore.imaged_region(camera), device = default_device())
    _check_tolerance(tolerance)
    cam = model(camera)
    fwd = _forward_spline(_without_forward(cam), region, tolerance, device)
    e = fwd.r.errors
    md = (; spacing = fwd.r.h, counts = fwd.r.counts, λ = fwd.r.λ, outer_iterations = fwd.n, max_px = e.max, max_px_edge = e.max_edge)
    return FitResult(VgtkCore.with_model(camera, _with_forward(cam, fwd.spline)), fwd.code..., SolveStats(; nsteps = fwd.n), e.rms, length(fwd.r.errors.values), md)
end
_forward_spline_fit(camera; kwargs...) = throw(ArgumentError(
    "ForwardSpline: a SplineLens camera (a BoundedCamera of a CameraModel with a SplineLens) is given its forward spline, got a $(nameof(typeof(camera)))" *
        (camera isa BoundedCamera ? _bounded_what(model(camera)) : "")))
# What a bounded camera bounds, for a refusal: a CameraModel's lens, or the model itself (a NoncentralSplineModel has no lens).
_bounded_what(m::CameraModel) = " of a $(nameof(typeof(lens(m)))) lens"
_bounded_what(m) = " of a $(nameof(typeof(m)))"

# The forward spline of the camera `cam` (its backward) over `region`: a
# ChartSpline{2} from the equidistant chart about ẑ (the chart the
# lens projects through) to the normalized point x, fitted to the camera's own
# rays at the quadrature's pixels by linear least squares with the P-spline
# penalty, its knot spacing by the spacing search to `tolerance` in pixels (the
# held-out round trip `‖K·forward(chart(ray)) − u‖`).
function _forward_spline(cam, region, tolerance, device)
    q = _chart_quadrature(cam, region, device)
    r, code, n = _spacing_search(cells -> _forward_fit(q, cells), tolerance, _max_cells(q.extent, q.stride))
    return (; spline = r.spline, r, code, n)
end

# The quadrature in the chart: the equidistant direction chart about ẑ, the chart points of the fit's and the held-out rays, the chart's
# bounding rectangle, the fit points' normalized points (the right-hand side)
# and the camera's x ↦ u.
function _chart_quadrature(cam, region, device)
    q = _image_quadrature(cam, region; device)
    chart = VgtkCore.forward_chart(SplineLens)   # THE chart `project` evaluates the forward on (Core's one derivation)
    fit_charts = pointwise!(chart, similar(q.fit_rays, SVector{2, Float64}), q.fit_rays)
    held_charts = pointwise!(chart, similar(q.held_rays, SVector{2, Float64}), q.held_rays)
    lo, hi = zip(extrema(c -> c[1], fit_charts), extrema(c -> c[2], fit_charts))
    margin = 1.0e-6
    area = Rect2(lo[1] - margin, lo[2] - margin, hi[1] - lo[1] + 2margin, hi[2] - lo[2] + 2margin)
    pixel = VgtkCore.calibration_stage(cam.intrinsics)   # Core's x ↦ K x, the affine the camera's `project` applies
    return (; q..., chart, fit_charts, held_charts, area, pixel, rhs = _rhs_matrix(_normalized_points(cam.intrinsics, q.fit_px)))
end

# The forward fit at `cells` knot spacings along the chart's longer side: the
# spacing h, the counts nᵢ = ⌈extentᵢ / h⌉ + 3, the spline, λ, the held-out
# errors in pixels.
function _forward_fit(q, cells::Int)
    w = SVector{2, Float64}(maximum(q.area) - minimum(q.area))
    h, (nx, ny) = _knot_counts(w[1], w[2], cells)
    controls, λ = _penalized_solve(_design_rows(q.area, (ny, nx), q.fit_charts), q.rhs, ny, nx, Val(2))
    spline = ChartSpline(q.area, controls)
    err = map((c, u) -> norm(q.pixel(spline(c)) - u), q.held_charts, q.held_px)
    return (; spline, h, λ, counts = (nx, ny), errors = _held_out_errors(err, q.edge))
end


# ------------------------------------------------------------------------------
# The exact resample of a SplineLens source (Core's lattice operations)
# ------------------------------------------------------------------------------

_is_spline_camera(m) = m isa CameraModel && lens(m) isa SplineLens

# `CameraRegressionProblem(SplineLens, spline source, region; lattice_spacing)`: the source's lattice EXTENDED on its own spacing to
# every node whose support meets `region` (Core's `extend_lattice`: the present nodes bit for bit, the new ones by its
# bending-energy continuation, marked), SUBDIVIDED exactly by the integers giving the cell closest to `lattice_spacing`
# (Core's `subdivide_lattice`, the marks carried), then TURNED onto the source's optical axis (`OpticalAxis` of the
# source over its own bound; Core's exact `axis_gauged`), and the forward fitted as for any source. The backward is the
# source's function to rounding inside its domain; the held-out error (f·angle) against the turned source's rays where
# the source images one states it. The turned lattice's valid domain holds the region, its edges the extended
# lattice's, or the region's by Core's own `⊆`, rounded outward at most (`_exact_valid_domain`). Core's fold report is recorded, never acted on (the caller's policy).
function _exact_resample(m::CameraModel, source::BoundedCamera, region; tolerance, lattice_spacing, forward, device)
    src = _without_forward(m)
    # the factors from the source's spacing, which the extension keeps (validated before any lattice work)
    factors = lattice_spacing === nothing ? (1, 1) : _resample_factors(VgtkCore.lattice_spacing(src), lattice_spacing)
    ext = VgtkCore.extend_lattice(src, region)
    sub = VgtkCore.subdivide_lattice(ext.camera, factors; extrapolated = ext.extrapolated)   # (1, 1): the same lattice
    # the optical axis of the SOURCE over its own bound (never the extrapolated band; refused when it does not
    # converge), the resampled lattice turned by the same rotation and K
    axis = _axis_gauge(VgtkCore.Cameras.GaugeIntrinsics(), m, source, device)
    turned = axis.camera
    cam = _exact_valid_domain(VgtkCore.axis_gauged(sub.camera, rotation(axis.rotation), axis.K), ext.camera, region)
    # the fidelity: the held-out f·angle against the turned source's rays, where the source images one
    q = _image_quadrature(turned, region; device)
    held = _held_out(SplineLens, turned, q, cam.intrinsics, device)
    errors = _held_out_errors(_direction_errors(cam, held), held.edge)
    # the share of the requested region the source images no ray in: the region's quadrature through the resampled
    # camera (defined there) against the source's
    all_px = _image_quadrature(cam, region; device)
    fraction = clamp(1 - length(q.fit_px) / length(all_px.fit_px), 0.0, 1.0)
    out, code, ff = _forward_stage(cam, axis.code, region, tolerance, forward, device)
    family = (; λ = nothing, grid_size = VgtkCore.grid_size(cam), subdivision = factors,
              lattice_spacing = Tuple(Float64.(VgtkCore.lattice_spacing(cam))), extension_offset = ext.offset,
              extrapolated = sub.extrapolated, extrapolated_fraction = fraction, folds = ext.folds,
              stride = q.stride, outer_iterations = 0, n_held_out_dropped = 0, tolerance = Float64(tolerance), forward = ff)
    return FitResult(out, code..., SolveStats(), errors.rms, length(q.fit_px),
                     CameraFitMetadata(region, ImageMeasure(), errors.max, errors.max_edge, family, axis.rotation, axis.symmetry_residual, errors.values))
end

# The turned resample `cam` with its backward area re-anchored so that its `valid_domain` holds the extended lattice's
# (`before`; a subdivision keeps its area) and, by Core's own `⊆`, the region wherever the region lies within the
# extension's rounding tolerance of the lattice's edge (no ring is added there; `win` is far wider than that 1e-9 of a
# cell and far narrower than a cell). Core maps the normalized area through K′, which rounds, so the area is searched
# per axis: each edge the innermost that K′'s map reaches with both held (exact wherever a float lands on the target),
# and of the area values giving that edge the outermost, so that a pixel on the edge back-projects. Under a presence
# mask a low edge reads the width too, so the axes are searched again until both hold. The controls, K′ and the mask
# are kept.
function _exact_valid_domain(cam, before, region)
    l = lens(cam)
    rebuilt(o, w) = CameraModel(cam.intrinsics, SplineLens(ChartSpline(Rect2{Float64}(o, w), l.backward.controls); present = l.present))
    old, box = VgtkCore.valid_domain(before), Rect2{Float64}(Rect2(region))
    win = 1.0e-6 .* SVector{2, Float64}(Float64.(VgtkCore.lattice_spacing(before)))
    lo, hi = SVector{2, Float64}(minimum(old)), SVector{2, Float64}(maximum(old))
    near = (lo .- win .<= SVector{2, Float64}(minimum(box))) .& (SVector{2, Float64}(maximum(box)) .<= hi .+ win)
    a = l.backward.area
    o, w = SVector{2, Float64}(minimum(a)), SVector{2, Float64}(maximum(a) - minimum(a))   # the search's start
    for _ in 1:4
        for i in 1:2
            o, w = _anchor_axis(rebuilt, region, o, w, i, lo[i], hi[i], near[i])
        end
        d = VgtkCore.valid_domain(rebuilt(o, w))
        all(i -> _low_holds(d, region, i, lo[i], near[i]) && _high_holds(d, region, i, hi[i], near[i]), 1:2) && break
    end
    return rebuilt(o, w)
end
# Axis `i` of the area `(o, w)`: the low edge of its domain the largest that holds, the high edge the smallest, each by
# the outermost area value giving it.
function _anchor_axis(rebuilt, region, o, w, i, lo, hi, near)
    dom(o, w) = VgtkCore.valid_domain(rebuilt(o, w))
    at(v, t) = Base.setindex(v, t, i)
    x = _extreme_float(t -> _low_holds(dom(at(o, t), w), region, i, lo, near), o[i], -1)
    e = minimum(dom(at(o, x), w))[i]
    o′ = at(o, _extreme_float(t -> minimum(dom(at(o, t), w))[i] >= e, x, 1))
    y = _extreme_float(t -> t > 0 && _high_holds(dom(o′, at(w, t)), region, i, hi, near), w[i], 1)
    f = maximum(dom(o′, at(w, y)))[i]
    return o′, at(w, _extreme_float(t -> t > 0 && maximum(dom(o′, at(w, t)))[i] <= f, y, -1))
end
# Whether axis `i` of the domain `d` holds the edge `lo` (`hi`) and, where `near`, the region by Core's `⊆`: against `d`'s
# low edge alone, and against `d`'s axis `i` itself (its maximum as `d`'s), the other axis unbounded.
_low_holds(d, region, i, lo, near) = minimum(d)[i] <= lo && (!near || region ⊆ _axis_rect(i, minimum(d)[i], 2 * _UNBOUNDED))
_high_holds(d, region, i, hi, near) = maximum(d)[i] >= hi && (!near || region ⊆ _axis_rect(i, d.origin[i], d.widths[i]))
const _UNBOUNDED = 2.0^40   # px: beyond any image
_axis_rect(i, origin, width) = Rect2{Float64}(
    Base.setindex(SVector(-_UNBOUNDED, -_UNBOUNDED), origin, i), Base.setindex(SVector(2 * _UNBOUNDED, 2 * _UNBOUNDED), width, i))
# The extreme float at which the monotone predicate `ok` holds, near `x`: the largest when `ok` holds below its boundary
# (`dir = -1`), the smallest when above (`dir = 1`). A bracket grown by doubling, then bisection to adjacent floats, so
# a run of floats with one image (an edge at K′'s principal point) costs no more than any other.
function _extreme_float(ok, x, dir)
    δ = 8 * eps(abs(x)) + 8 * eps()
    for _ in 1:64
        good, bad = x + dir * δ, x - dir * δ
        if ok(good) && !ok(bad)
            while true
                m = good / 2 + bad / 2
                (m == good || m == bad) && return good
                ok(m) ? (good = m) : (bad = m)
            end
        end
        δ *= 2
    end
    throw(ArgumentError("CameraRegression: no area edge brackets the target domain edge (an exact resample's valid domain)"))
end

# The subdivision factors `(m_x, m_y)` whose cells come closest to the target spacing `s` (px: a number, or `(s_x, s_y)`;
# a pixel quantity accepted, a length refused) from the lattice's spacing `h`: per axis the integers m ≥ 1 next to
# `h / s` whose relative cell error |h/m − s| / s is within 0.05 of the axis's best, and among those pairs the one
# whose cell aspect is nearest the target's (square cells for one number).
function _resample_factors(h, s)
    sx, sy = s isa Union{Tuple, AbstractVector} ? (s[1], s[2]) : (s, s)
    sx, sy = Float64(VgtkCore.strip_or_bare(VgtkCore.px, sx)), Float64(VgtkCore.strip_or_bare(VgtkCore.px, sy))
    hx, hy = Float64(h[1]), Float64(h[2])
    (sx > 0 && sy > 0 && isfinite(sx) && isfinite(sy) && hx / sx < 2^20 && hy / sy < 2^20) ||
        throw(ArgumentError("CameraRegression: `lattice_spacing` must be positive, finite and at most 2^20 times finer than the source's cell, got $s"))
    cand(hh, ss) = (m0 = max(1, round(Int, hh / ss)); unique(filter(>=(1), (m0 - 1):(m0 + 1))))
    rel(hh, ss, m) = abs(hh / m - ss) / ss
    bx = minimum(m -> rel(hx, sx, m), cand(hx, sx)); by = minimum(m -> rel(hy, sy, m), cand(hy, sy))
    pairs = [(mx, my) for mx in cand(hx, sx) for my in cand(hy, sy) if rel(hx, sx, mx) <= bx + 0.05 && rel(hy, sy, my) <= by + 0.05]
    return argmin(p -> (abs(log((hx / p[1]) / (hy / p[2])) - log(sx / sy)), rel(hx, sx, p[1]) + rel(hy, sy, p[2])), pairs)
end
