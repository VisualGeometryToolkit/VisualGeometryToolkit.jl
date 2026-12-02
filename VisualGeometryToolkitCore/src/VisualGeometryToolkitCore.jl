"""
    VisualGeometryToolkitCore

Geometry, camera models and the robust-estimation core of the visual-geometry
stack. VisualGeometryToolkitFeatures, VisualGeometryToolkitIO, VisualGeometryToolkitEstimation and
BlobBoards build on it.

# Submodules
- `Primitives`: conics and feature frames (`Ellipse`, `Circle`, `Disc`,
  `OrientedDisc`, `EllipticFrame`, `AffineFrame`), hyperplanes (`Line2D`,
  `Plane3D`), 3-D conics (`Ellipse3D`, `Circle3D`) and `Paraboloid3D`.
- `Cameras`: sensors (`CMOS_SENSORS`), intrinsics, lens models (`Lens`,
  `LiftLens`, `Lens(Perspective())`, `KannalaBrandt`, `Division`, …), `PosedCamera`, `CameraModel`,
  `Rig`, projection, calibration fits and P3P.
- `Synthetic`: ground-truth generators and metrics for benchmarking estimators.

# Key types in the parent module
- Transform maps carry the class: `EuclideanMap ⊂ SimilarityMap ⊂` CoordinateTransformations'
  affines `⊂ HomographyMap`; the algebraic matrices are `HomographyMat`, `FundMat`,
  `EssentialMat`, `CameraCalibrationMat` (five parameters) and the symmetric conics.
- Frame-tagged maps: `EuclideanMap`, `SimilarityMap` and `HomographyMap` carry `Src`/`Dst` tags from
  the open `Frame` hierarchy (`ViewFrame`, `PixelFrame`, `GnomonicFrame`, …);
  composition and `inv` are frame-checked.
- Minimal solvers (`homography_4pt`, `p3p`, the 5-point essential and the
  fundamental-matrix solvers) and the manifolds their models are refined on.
- The robust-loss family (`AbstractLossShape`, `deploy`), the block-coordinate-descent/LO interface
  shared with VisualGeometryToolkitEstimation, and `FitResult`, the one fit return type.
- Numerics: the B-spline kernels, the thin-plate spline (`ThinPlateSplineSystem`,
  `tps_coefficients`, `tps_evaluate`, `tps_gradient`), public, not exported.
- Units: FlexUnits as shipped, plus the registered `px`, `pd`, `dpi` and `pt` (`mm`, `px`, `dpi`, `Size2`).
- The sensor image: `RawMosaic` (a decoded Bayer RAW, an `AbstractMatrix` of its photosites that knows
  its colour phase and frame), its channel-first photosite view (a method of ImageCore's `channelview`), and `LinearRaw`, its exact
  linear values on the 2×2 cells, with the exact maps onto the sensor (`raw_frame_map`,
  `bayer_plane_map`). Decoding a file is VisualGeometryToolkitFeatures' (LibRaw).

Plotting loads as a package extension with any Makie backend.

See `ARCHITECTURE.md` (module graph, include order, extension points) and
`LOSSES.md` (the robust-loss family) at the repository root.
"""
module VisualGeometryToolkitCore

# Geometry and coordinate systems
using GeometryBasics:
    GeometryBasics, Vec, Vec2, Vec3, HyperRectangle, Point2f,
    Rect2, radius
import GeometryBasics: Point, Point2, Point3, Rect, Circle
using StaticArrays:
    StaticArrays, @SMatrix, FieldVector, SVector, SMatrix, MVector, MMatrix, SOneTo, StaticArray, StaticVector, StaticMatrix, similar_type
using Statistics: Statistics
using Distributions: Distributions
import FillArrays   # an L2 result's lazy unit weights (robust/weights.jl, `unit_weights`)
using LinearAlgebra: LinearAlgebra, Diagonal, UniformScaling, Symmetric, Adjoint, Transpose,
    cholesky, lu, issuccess, cross, dot, norm, det, I, eigen
using CoordinateTransformations:
    CoordinateTransformations,
    PerspectiveMap,
    AffineMap,
    LinearMap,
    Translation,
    transform_deriv,
    transform_deriv_params
using Rotations: Rotations, RotMatrix, RotationVec, Rotation, QuatRotation, Angle2d
using LogExpFunctions: xlogx, logit, log1pexp   # the Welsch conjugate's w·log(w); the mixture's log-odds and softplus
using SpecialFunctions: loggamma, logbeta, digamma, trigamma   # the Student-t normaliser and the ν M-step (robust/mixture.jl); the sweep's log Γ and Beta label-prior tables (robust/partition_sweep.jl)
using QuadGK: quadgk, gauss   # a loss shape's truncated normaliser (robust/normalizer.jl)
using Random: Random
using SHA: sha256   # stable_seed's fixed hash, sha256_hex (base/utils.jl)
using SparseArrays: sparse, SparseMatrixCSC   # a lattice's difference rows (numerics/bspline_energy.jl); penalized least squares (numerics/penalized_least_squares.jl)
import ForwardDiff   # the transfer form's mixed derivative ∂G_x/∂θ (geometry/forms.jl)
import Krylov       # the penalized least squares' CGLS (numerics/penalized_least_squares.jl)
import NLLSsolver   # the stack's Levenberg–Marquardt: the chart LM's driver, the variable and robustifier protocols (robust/lm_core.jl)


# Units and physical quantities — FlexUnits, with the stack's registry (see base/units.jl)
import FlexUnits
using FlexUnits: Quantity, Units, ustrip, uconvert, dimension, ubase,
    DimensionError, ConversionError

# Data structures
# JSON3/StructTypes serialization moved to VisualGeometryToolkitFeatures

# Functional updates
using Accessors: Accessors
using Adapt: Adapt   # a warp's device form (BoundedMap's adapt_structure, geometry/transforms/bounded_map.jl)
using GPUArrays: GPUArrays   # an eager release of a device buffer (`free_device_buffers!`, base/device.jl): GPUArrays owns `unsafe_free!`; `@allowscalar`: linear_quantum's one photosite read of a device view

# Colors (still needed for image types, independent of plotting)
using Colors: Colors, Gray
using FixedPointNumbers: FixedPointNumbers, N0f8, N0f16
using ImageCore: channelview   # a mosaic's channel-first photosites are a method of ImageCore's channelview (raw/raw_mosaic.jl)

# Scale space and image processing functionality
using IntervalSets: IntervalSets, ClosedInterval
using StructArrays: StructArrays

# =============================================================================
# EXPORTS - Organized by category
# =============================================================================

# -----------------------------------------------------------------------------
# 1. GEOMETRIC PRIMITIVES - Points, shapes, and coordinate types
# -----------------------------------------------------------------------------
export Point2, Point3, Point2f, Vec2, Vec3, Rect, Rect2, HyperRectangle
export Circle, Ellipse, AbstractConic3D, Ellipse3D, Circle3D
public RegionIntersection, WholePlane, PolygonRegion   # `a ∩ b` of two 2-D regions, held lazily, the identity of ∩, a star polygon (primitives/regions.jl)
export boundary_point, boundary_points
export centroid, area
public signed_area   # the signed shoelace area of a closed ring of 2-D points (primitives/operators.jl)
export shape_matrix, characteristic_scale
export iou, overlap_area, coverage, best_iou_match
public iou_below   # a proof that IoU(e₁, e₂) < t without the exact intersection (bounds from areas and the circumscribed discs)
public overlap_method, geom_rank

# Feature frames (transformation-based geometric primitives)
export FeatureFrame, PointFrame, Disc, OrientedDisc, EllipticFrame, AffineFrame
export Paraboloid3D, coeffs
export is_valid_shape
public DEFAULT_MAX_ASPECT_RATIO   # the default `is_valid_shape` bound, reached qualified
public is_positive_definite       # the 2×2 positive-definiteness test (Sylvester), reached qualified
public gpu_tier, gpu_problem, require_gpu   # the one GPU test-tier decision of every stack suite (quality/gpu_tier.jl)
public frame_dof                  # a frame's degrees of freedom, its uncertain form's covariance size (FeatureFrame interface)
export is_peak
export boundary, region, scale, shape_factor
export bbox

# Compute backend dispatch tags (shared across the package family)
export ClosedInterval  # Re-export from IntervalSets
export default_device, reset_default_device!   # the ONE KA backend resolver (base/device.jl)
public device_free_bytes, reclaim_device!, device_names, free_device_buffers!   # the accelerator's memory and devices, the extension's queries (base/device.jl)
public device_resident_threads   # how many threads of a kernel its device holds at once, register-aware (base/device.jl)
public kernel_float, dual_chunk   # the per-backend choices of one kernel: its float type, its ForwardDiff chunk (base/device.jl)
export ka_upload, on_device   # the ONE upload to a device, beside the resolver: a `T` copy there; the array itself when it is there (base/device.jl)
public device_zeros   # a zero array on a backend (base/device.jl; KernelAbstractions' `zeros` is not public)

# Uncertainty types and accessors
export Uncertain, PrecMat, CovMat
export FullPrecMat, FullCovMat, DiagonalPrecMat, DiagonalCovMat, IsotropicPrecMat, IsotropicCovMat   # the forms by the matrix they hold: SMatrix, SDiagonal, ScaledIdentity (base/types.jl)
export ScaledIdentity                    # the static N×N matrix λ·I, stored as λ (base/types.jl)
export geom, prec   # `cov` is reachable via `Statistics.cov` (extended for Uncertain)
export exact        # a zero-covariance observation (the observation-noise rule)
public pair_covariance, noise_columns   # a correspondence's 4×4 covariance; Uncertain endpoints → Σ₁/Σ₂ columns

# Hyperplanes (lines in 2D, planes in 3D)
export Hyperplane, Line2D, Plane3D
export normal, offset, distance, signed_distance, closest_point, project, side   # a hyperplane's distance is signed: `signed_distance`
export slope, intercept, clip_to_rect
# Batched SoA ray-plane intersection (0.14; hoisted from RayTracedCalibration):
# broadcasted hit points + ray parameters of SoA ray bundles against a Plane3D.
public ray_plane_intersection
# The surface a ray meets (geometry/primitives/surfaces.jl): one protocol,
# isbits and allocation-free. The verbs are generic words, so they stay public
# (qualified access), as `model` does.
export Quad, MappedSurface   # MappedSurface: the surface of a chart map (geometry/cameras/mapped_surface.jl)
public intersection, intersection_at, chart, bounds, surface, surface_point

# -----------------------------------------------------------------------------
# 2. TRANSFORMS - Maps for transforming geometry
# -----------------------------------------------------------------------------
# Primary API: Maps operate on primitives (a conic maps to a conic; see HomographyMap)
export AbstractMatrixMap         # parent for matrix-backed Maps (BoundedMap is a sibling)
export HomographyMap, EuclideanMap, CameraPose, CameraExtrinsics
export SimilarityMap             # x ↦ s·R·x + t: the similarity class (circles stay circles), exact under ∘ and inv
public PlainEuclideanMap, UnitfulEuclideanMap   # the inner loop's map and the physical one
public rotation, translation   # EuclideanMap/SimilarityMap accessors (x ↦ R·x + t); qualified or imported by name
# Coordinate-frame tags (EuclideanMap Src/Dst parameters) + label escape hatches
export Frame, UnlabeledFrame, WorldFrame, CameraFrame, TargetPlaneFrame, PixelFrame
# View-identity tags (0.8): Symbol-parametric instance identity — ViewFrame{:left}
# is a different frame than ViewFrame{:right}; ImageFrame{id} is view id's 2D
# image frame (origin-convention conversion happens BEFORE the lift).
# GnomonicFrame{id} (0.9) is view id's CALIBRATED frame (x̂ = π(K⁻¹ũ)) — the
# frame on which EssentialMat-backed forms are honest; ImageFrame stays pixel.
# EquidistantFrame{id}/DistortedFrame{id} (0.10) complete the imaging
# vocabulary: the equidistant ray frame on S² (the omni models' defining
# frame) and the post-lens pre-K frame (see the table at DistortedFrame).
# The reserved symbol :_ is the anonymous view id (chain junctions check by
# frame KIND).
export ViewFrame, ImageFrame, TargetFrame, BodyFrame, GnomonicFrame
# NormalizedImageFrame{id}: view id's image frame centred and divided by the
# half-diagonal (sensor-independent pixel constants); its map is the factory
# FramedAffine(ImageFrame{id} or PixelFrame{O}, NormalizedImageFrame{id}, sz).
export NormalizedImageFrame
public RetinalFrame, EquidistantFrame, DistortedFrame
# The remaining retinal frames (0.13): the classical fisheye-projection
# family complete — stereographic (conformal, θ ∈ [0, π)), equisolid
# (equal-area, the whole sphere), orthographic (sine-law, θ ∈ [0, π/2]
# ONLY — the frame folds at the equator).
public StereographicFrame, EquisolidFrame, OrthographicFrame
# FrameDependence (0.14): what pins a frame tag down — the retina's
# geometry alone (every RetinalFrame kind, ImageFrame, NormalizedImageFrame,
# PixelFrame, TargetPlaneFrame) or a model's continuous parameters (DistortedFrame). The
# trait carries the commensurability rule; frame_transition and the sphere
# sections dispatch on it.
public FrameDependence, GeometryDefined, ModelDefined, frame_dependence
export unlabel, relabel
public map_frames   # the (Src, Dst) frame types of a labeled map, the labels relabel sets
export BoundedMap                # Map decorator pairing inner Map with output Rect
# Image-warp adapter — wraps a math-space Transformation into a fused
# BoundedMap callable from Julia (row, col) indices.  VGC math is COLMAP
# throughout; image_warp bakes the fixed COLMAP↔Julia bridges via
# composition and `fuse` flattens matrix-representable runs.
export image_warp, fuse
public is_projective
export FramedImage        # canvas + its pixel-frame window (warp-layer return currency)
# The KernelAbstractions resampler: one bilinear kernel, every backend
# (CPU and CUDA share the implementation; backend from the output array).
export image_warp!, image_warp_batch_to!
export image_sample!      # the same bilinear tap at scattered points (one kernel, every backend)
export canonical_map, logpolar_map, logpolar_to_cartesian
public LogPolarToCartesian, CartesianToLogPolar   # the log-polar map and its inverse (inv), with their transform_deriv
export dilate, intersects
# Pointwise maps over arrays: one KernelAbstractions kernel on every backend, the CPU's included.
export pointwise!
public pointwise_kernel   # the one launch pointwise! makes, unlaunched: (kernel, args, ndrange), for device_resident_threads
public OnBackend   # the stack's one kernel-launch policy: a kernel instantiated on a given backend value (its compiler options kept), its workgroup per backend
# Iterative Cox–de Boor B-spline kernels (0.14; hoisted from
# RayTracedCalibration): broadcast-fused basis/surface/4D evaluation with
# derivative surfaces; the rrules live in the ChainRulesCore extension.
public gauss_hermite_prob, hammersley, square_rule, unit_disc_rule   # quadrature rules (N(0, 1), the square, the unit disc), low-discrepancy points
public bspline_basis   # the scalar Cox–de Boor basis (isbits, any eltype, kernel-safe; on the CPU BSplineKit's)
public cubic_lattice_basis, bending_gram, bending_rows, bending_stencils, natural_extrapolation   # the bending energy and the natural boundary condition (BSplineKit)
public difference_stencil   # a lattice's forward-difference coefficients (a P-spline penalty, BoundaryRule's Δ³ extrapolation)
public difference_rows      # the sparse Δᵒʳᵈᵉʳ rows of a (masked) 2-D lattice along chosen axes: the P-spline penalty's operator
public CSRMatrix, PenalizedOperator   # the stack's one device least-squares solve: on sparse operators, or on an applied normal operator (numerics/penalized_least_squares.jl)
public gradient_pairs, mean_positive_eigenvalue, penalty_scale, row_stencils   # the penalty weight's normalization (m̄, its unit) and an operator's rows as residual blocks (numerics/penalized_least_squares.jl)
public clamped_knots        # the clamped uniform knot vector bspline_basis takes (BSplineKit's, static)
public bspline_basis_iterative, evaluate_bspline_surface, bspline_surface_partial
public evaluate_bspline_4d, bspline_4d_partial, contract_basis_4d_weighted
# Thin-plate spline (hoisted from RadiometricCamera, arithmetic unchanged): the
# host-side solver object and the isbits, allocation-free evaluator and gradient.
public ThinPlateSplineSystem, tps_radial_basis, grid_nodes, tps_coefficients, tps_pure_bending
public tps_evaluate, tps_gradient, nodal_weights, bending_energy, bending_factor

# Coordinate conversions
export to_homogeneous, to_affine, to_euclidean, affine_part
public saturation_bounds
export FitResult, BundleMetadata, SolveStats   # the solution of every estimation problem (read by field: r.u, r.retcode, r.stats.nsteps, …) and its work counters
export rms, weights, dof   # the rms computation; the cross-type contract quantities a result answers through its metadata
public map_estimate   # a result with its estimate mapped, the rest as it was
# The estimation interface (base/solve_interface.jl): SciML's problem + algorithm, CommonSolve's verbs.
export AbstractEstimationProblem, EstimationProblem, RefineProblem, MinimalProblem, NullParameters
export AbstractEstimationAlgorithm, ClassDefault
export solve, init, solve!   # CommonSolve's solve/init/solve! (Core owns their methods on its problems)
public reinit!               # a cache's reinit!: public, not exported (SciMLBase exports its own)
public EstimationCache   # what init returns: the algorithm's cache with its problem and algorithm
export EstimatorKind, MinimalKind, ClosedFormKind, FitKind, FindKind, RefineKind   # the kinds of estimation algorithm
public __solve, __init   # the extension points: a package adds methods for its own algorithm types
public estimator_kind, default_algorithm, supports_solve_rng   # the contract generics of an algorithm and a problem type
public needs_initial_model, decides_inliers   # the kind's readings
public check_kind, with_problem, closed_form_result   # the kind law; the front end's record of problem and algorithm; a closed form's result
public homogeneous_w, maps_within


# -----------------------------------------------------------------------------
# 3. CAMERAS - Camera models, sensors, and projection
# -----------------------------------------------------------------------------
export AbstractCamera, PosedCamera, BoundedCamera, CameraModel, Sensor, sensor, CMOS_SENSORS, Board, Canvas, CanvasTexture
export lens_coverage, with_lens_coverage   # where light reaches a bounded camera's sensor (its image circle, or the whole sensor)
public is_posed   # whether a camera or target carries a pose (the rig members' one placement trait)
export extent
public BoundsTrait, HasBounds, NoBounds, bounds_trait
export LogicalIntrinsics, ProjectiveIntrinsics, AbstractIntrinsics, principal_point
export Division, KannalaBrandt, Scaramuzza, AbstractLensModel, Lens, LiftLens
export AbstractProjection, Perspective, Equidistant, Stereographic, Equisolid, Orthographic
export DoubleSphere, Unified, ExtendedUnified
export Equirectangular   # the latitude/longitude projection of directions (not a lens)
export Cylindrical, CylindricalEqualArea, Mercator   # the rest of the cylindrical family (rows tan φ, sin φ, asinh(tan φ))
export Backprojection    # a back-projection as a Transformation: inv(projection), a camera model's pixel → ray map
public AbstractPanoramaProjection   # their supertype (a Transformation whose inv is its Backprojection)
export AbstractDistortionTerm, Radial, Tangential, ThinPrism, Tilt, FieldOfView, Additive
public Even, Full, isdelta, projection_frame
export radial, parameters, lens_record, lens_from_record
public lens_label   # a lens's display name by the tag rule (a named family, or its record's leaf tags)
export LensSpec
export CameraModelSpec
public SplineLensSpec, intrinsics_kind   # what a calibration is for: the intrinsics kind and a lens or spline-lens spec
public free_names   # a LensSpec's free coefficients (not exported: a calibrator may define its own)
export division_bounded, undistorted_rect, valid_rect, horizon_radius, fov_radius
export radial_homography   # a target homography seen through a projective division camera (camera_models.jl)
public DEFAULT_MAX_FOV
export Zhang, RadialCamera5pt, RadialCamera  # calibration.jl
public radial_camera_5pt   # the positional minimal kernel under RadialCamera5pt (public, not exported)
public radial_rows   # RadialCamera's rows accessor
# The double-sphere model (0.14): central scalar lens, closed-form inverse,
# served in the framed chain by the fused model-carrying projection (its
# ξ-parameterized defining frame family is ModelDefined — no frame split).
public FramedLensProjection
export imaging_transform, pinhole, undistort_normalized, InverseLens, transform_deriv, transform_deriv_params
public project_with_jacobians
public reprojection_error   # project(camera, pose(X)) − u (cameras/camera_models.jl)
export has_distortion
public monotone_radius
public bounding_radial   # the radial factor that bounds what a lens images (a composition's first radial stage)
public lens_terms        # a lens's terms in parameter order (its projection, then its distortion's)
public radial_distance   # |(p₁, p₂)|: a point's or ray's distance from the optical axis, Dual-safe on it
export distort_normalized
export view_angle, projected_radius
public radial_ratio
# Framed imaging chain (0.10): the typed composite {ViewFrame{id} →
# ImageFrame{id}} with every junction checked (imaging_chain), its stage
# family, and the defining-frame trait. imaging_transform is the frame-free
# affine_part(K) ∘ lens.
# Public, not exported (2026-09-15 audit): the framed imaging chain and sphere
# maps have no consumer outside this package's tests.
public FramedStage, FramedProjection, FramedPerspective, FramedEquidistantProjection
public FramedDistort, FramedUndistort, FramedAffine, FramedChain
public imaging_chain, distort_stage, undistort_stage, calibration_stage
public similarity_scale   # a framed similarity's length ratio: pixel thresholds through the NormalizedImageFrame map
export distortion_frame
# The remaining retinal-frame projections + frame transitions (0.13).
public FramedStereographicProjection, FramedEquisolidProjection
public FramedOrthographicProjection
public FrameTransition, frame_transition
# Sphere self-map (0.11): ray_map(lens) is the lens's ray re-orientation
# D: S² → S² in no 2D frame — framed {ViewFrame{id} → ViewFrame{id}}, with
# an honest inv (the undistort conjugation).
public RayMap, InverseRayMap, ray_map
# A lens over a batch of points: pointwise! of the per-point maps.
export project!, backproject!, distort_normalized!, undistort_normalized!
export undistort, undistort!, distortion_map
export CameraCalibrationMat
export project, backproject, unproject, transfer
public bearing_correspondences   # pixel pairs → bearing correspondences carrying their pixel Jacobians (M₁, M₂)
public backproject_with_jacobian   # the bearing and its 3×2 pixel Jacobian (a parametric or spline camera, a non-central spline model): the M columns of a bearing problem
public normalized_point   # a pixel's normalized image point K⁻¹𝐩: the pixel-frame half of backproject, where a spline lattice is read
export focal_length, metric_focal_length, calibration_matrix  # Unit accessors; `metric_focal_length(camera)` a bounded camera's focal length as a length; `focal_length(sensor, θ)` the focal a field of view implies
export angle_of_view, field_of_view   # the angle of view a bounded camera images (focal_length's inverse), and the size it spans at a distance
export intrinsics, lens, model  # Camera component accessors
export aspect_ratio
# `depth_transfer` (0.8): the renamed unit-depth transfer closure formerly
# exported as `epipolar_map`; that name now refers ONLY to the EpipolarForm
# action (section 8 below). `view_frames`/`image_frames` expose the rig's
# minted per-view ViewFrame/ImageFrame tags.
export lookat, lookat_pose, pose, extrinsics, is_in_front, StereoRig, depth_transfer
export Rig, PosedTarget, source, destination, target_frames  # one Rig for sensors and targets: (model, pose) members; the frame is the gauge
export sensor_rig, target_rig             # the two halves of a rig carrying both
export AbstractTarget, PointTarget, PlanarTarget, resolve, is_resolved   # the target as a model (targets.jl)
public AprilGrid, point_index   # Kalibr's AprilGrid layout: PlanarTarget(grid) its tag corners, point_index(grid, tag, corner) their order
public SchoepsPattern            # Schöps et al.'s tagged star pattern: PlanarTarget(pattern) its star features in Schöps' feature order
public AbstractTargetLayout, layout, TARGET_LAYOUT_TAGS   # a target's parametric design (AprilGrid, SchoepsPattern), the layout a PlanarTarget records, the layouts' tags
export TargetCalibration, Rigid, ThinPlateSpline, HeightField   # a planar target's calibration kinds (with the affine factors and their ∘)
export Aspect, Skew, Scale        # the affine print error's gauge-free Iwasawa factors: Aspect ∘ Skew (Scale ∘ with a ruler, EuclideanMap ∘ Scale ∘ with a known pose)
export calibration, is_planar
public placement        # a planar target's placement, a SimilarityMap{3} (not exported: a common word)
public is_affine   # a calibration's in-plane part is an affine of the design (the surface chart's)
public TARGET_CALIBRATION_ORDER, planar_kind, members   # a calibration composition's canonical order, a kind's planar type, its members outer first
public is_pure_bending   # the thin-plate kinds' rule: nodal values with no affine term in their interpolant
public iwasawa_parameters, iwasawa_parameters_with_jacobian   # an affine A = s·R·D·U as (ϑ, log s, a₁, u₁₂), and its Jacobian
export regularizer   # the calibratable-target protocol
public design, reference, board, canvas   # a planar target's design, its reference, its board and its canvas (not exported: common words)
public PlanarCalibration   # the planar kinds as one type
public TargetManifold                     # a calibratable target's Manifold (minimal_manifold(target))
export Trajectory, TargetPoses, TargetHomographies   # per-frame values of a capture (captures.jl)
export TargetObservations, FrameStamps   # per frame, per target, index => detection; a capture's per-frame stamps (captures.jl)
export DeviceIdentity, ExposureSettings, LensSettings, FrameSettings, CaptureSettings   # a capture's camera settings per frame, its hardware's identity (captures.jl)
public is_constant   # every frame of a CaptureSettings exposed alike (not exported: a common word)
export convert_frame   # the one way to change the pixel frame of pixel data
export rectify             # stereo rectification (rig types + fused warp)
export view_angle_limit  # the honest θ-domain of a lens
export valid_domain      # where the lens MODEL is valid (its view-angle limit's image), not where light falls
export image_circle      # the lens coverage of the sensor, from a datasheet through the pitch
export imaged_region     # Rect(extent) ∩ the camera's lens coverage ∩ its valid domain: what a bounded camera images
public check_region_support, RegionBeyondSupport   # THE refusal of a fit over a region beyond the source's calibrated support
public farthest_radius   # how far a region reaches from a centre: an imaged region's radius, clipped by the sensor (image_circle.jl)
export view_overlap      # the solid angle every pair of a rotating camera's frames share, and its fraction of each footprint (cameras/view_overlap.jl)
export RotationMap, OrientedCamera   # a rotation-only pose, and a camera posed by one (transforms/rotation_map.jl, cameras/cameras.jl)
export pixel_mask        # the pixels whose centres lie in a region (COLMAP centres, Julia's array layout)
export pixel_centers     # the centres of a sub-lattice of pixels that lie in a region (pixel_mask's conversion)
export free_nodes, node_mask   # which of a model's parameters a camera can see (cameras/support.jl)
public SupportTrait, GlobalSupport, LocalSupport, support_trait, nodes, support, node_position, cubic_bspline_footprint
public BoundaryRule, extend_controls, boundary_rule_jacobian   # the dependent nodes of a lattice outside an imaged region
export AbstractBlur, GaussianBlur   # one blur of an imaging model (a camera's in-focus blur, a print's), the density N(0, Σ) by its covariance (cameras/blur.jl)
public convolve                     # two Gaussian blurs in sequence (through a linear map of its plane: `propagate`)
public radius   # GeometryBasics' `radius`, Core's methods on it included (a Circle3D's)
public radial_part      # a lens's radially symmetric part (shared with VisualGeometryToolkitEstimation's CameraRegression)
export parameter_vector, parameter_names, parameter_bounds, with_parameters  # the lens parameter chart
public free_parameter_names   # parameter_names less the gauge (skew) and a `fixed` list of names and groups
public convert_eltype                     # a camera, lens or intrinsics rebuilt in another float type
public parameter_offsets   # a model's chart coordinates on a ParameterManifold (a downstream model's local_coordinates)
public ParameterManifold, LensManifold    # a parametric model's Manifold, inside its parameter_bounds (minimal_manifold(lens or camera)); restrict it to the free coefficients
public parameter_box                      # a ParameterManifold's solver search box (`box` keyword), within parameter_bounds
public coordinate_scale                   # a ParameterManifold's coordinate scales (`scale` keyword)
export Ray3   # a non-central pixel's observation line (NoncentralSplineModel's backprojection)
public present_nodes, window, lattice_spacing   # the nodes a spline model holds; the camera of a block of its controls; its cell size in px
public directions, grid_size, window_offset, spline_weights   # its control grid and (gx, gy); a window's corner in its model's grid; a point's window weights and their partials
export default_spline_grid  # the reference's control grid of an area
public direction_tangents   # a direction's tangent basis: the chart a direction control moves in
public ControlPatchManifold   # a block of a spline lattice's controls as a Manifold: the per-tile refinement's variable
public spline_window, spline_value, quasi_interpolant   # the uniform cubic lattice for any control type; the 4th-order quasi-interpolant
export LevenbergMarquardt, StaticLevenbergMarquardt   # the one host LM (NLLSsolver) and the one device-side (KernelAbstractions-lawful) LM at static N (robust/lm_core.jl)
public static_lm_termination   # the device LM's termination record
public triangulate_bearings   # the Triangulation kernel, inner-loop machinery (inlined in a caller's loop)
export RefineMetadata   # the LevenbergMarquardt refine's metadata (robust/refine.jl)
public read_context   # THE reading of a solve's keyed context `p` (any order; one ArgumentError naming missing and unknown keys)
public s2   # the residual variance a fit recorded (read by this function only)
public AbstractFitMetadata   # the metadata root whose weights are its producer's (one weight_kind)
public model_chart, chart_rows, chart_model, chart_size, chart_workspace, guess_model, solution_model, default_optimization_strategy, refit_chart, refit_rows   # the chart contract of the LevenbergMarquardt refine (contract generics)
public bundle_loss, recorded_scale, scale_record   # a refine's robust loss from its strategy and scale input; the scale it records, and the whole record (scale, source, width)
public AbstractBlockProblem, with_robustifier, default_stops   # the block contract of a bundle refine, its stops of record
public default_damping   # the damping a LevenbergMarquardt backend runs by default (a backend contract generic: PoseLib states its own)
public lm_backend_refine   # a solver backend's LevenbergMarquardt refine of raw data (a backend contract generic: PoseLib implements it)
public normalized_loss_weight, loss_weights, weighted_support, weighted_support_rms   # the loss weight ρ′(s)/ρ′(0); a refine's weights; THE support and rms of a weighted result
public cubic_bspline_weight_derivatives   # their first and second derivatives in the local coordinate (kernel-lawful)
public cubic_bspline_prefilter_taps   # the cubic B-spline interpolation prefilter, truncated: a local filter a kernel applies
public spline_window_sums   # the one 4 × 4 cubic B-spline window sweep: the value, its partials and second partials (kernel-lawful)
public cubic_bspline_weights   # a uniform cubic B-spline span's four weights at its local coordinate (kernel-lawful)
public with_present, with_directions, with_points, central_model   # a spline model with one part replaced; a non-central model's central part
public axis_gauged                      # a SplineLens camera (and its poses) in the frame turned so ẑ is its optical axis
public extend_lattice, subdivide_lattice, folded_pixels   # a SplineLens lattice extended on its own spacing (extrapolated nodes marked); subdivided exactly by integers; where its backward map folds
public primal_float, primal_value   # the float type, and the plain number, under every ForwardDiff Dual layer (base/duals.jl)
export SplineLens, NoncentralSplineModel   # the central grid camera as a lens of a CameraModel (cameras/spline_lens.jl); the non-central grid on its directions (cameras/noncentral_spline_model.jl)
public spline_lattice   # a SplineLens camera's layout from a camera (its lattice and K), without sampling it
export ChartSpline   # a uniform cubic B-spline on a 2-D chart (a SplineLens's backward and forward maps)
public pixel_center        # the COLMAP centre (col − ½, row − ½) of an image array index, in T (kernel-lawful)
public equidistant_chart   # the equidistant direction chart about an axis: Lens(Equidistant()) ∘ LinearMap(R), R's rows (e₁, e₂, axis)
public forward_chart   # the chart of every SplineLens forward spline: equidistant_chart(ẑ)
public has_spline_gauge   # whether a SplineLens pixel lattice gives its own K (its gauge pixel's window complete)
public has_present_window   # whether a SplineLens window (spline_window's (ix, iy)) holds present nodes only
export with_model          # same camera/rig, new model (validated rebuild)
# `ids(rig)` (0.9): the rig's view-identity symbols, READ FROM the labeled
# extrinsics' frame parameters (single source of truth — no stored duplicate).
# `essential_form(rig)`/`EpipolarForm(rig)` mint the labeled epipolar forms.
export view_frames, image_frames, ids, essential_form
export validate_gt_inliers, validate_gt_metric
export p3p, sample_p3p, RotationVec
export PerspectiveMap # Perspective division P^n → R^(n-1)
# Re-export CoordinateTransformations callable-transform types (VGC extends
# their constructors with VGC-primitive overloads in transforms/coord_maps.jl
# and primitives/feature_frames.jl).
export AffineMap, Translation

# -----------------------------------------------------------------------------
# 3b. THE SENSOR IMAGE - a Bayer RAW mosaic, its photosite views and linear values (raw/)
# -----------------------------------------------------------------------------
# Moved from VisualGeometryToolkitFeatures in 0.9.2 (Features 0.8.0 keeps the LibRaw decoder and the
# display demosaic, and does not re-export these names: Core alone exports them).
export RawMosaic, LinearRaw     # the decoded mosaic (an AbstractMatrix{UInt16}); its linear values on the 2×2 cells
public green_plane, poisson_slope # a LinearRaw's green cells (the cell grid's plane), a view (an uncertain image's: values and variances)
export BayerCellFrame, raw_frame_map, bayer_plane_map, green_cell_sites   # a plane's frame, the image's and each plane's exact map onto the raw, a green cell's footprint
export raw_coordinates          # THE accessor of an image's sensor-pixel coordinates (raw_frame_map applied)
export channelview              # ImageCore's (re-exported, the same binding): its RawMosaic method is the photosites channel-first, 4 × H/2 × W/2, a view
export photositeview            # the inverse view: 2×2 cells channel-first → the photosite matrix
public bayer_channels           # each channel's colour (the one phase rule)
export linearview, saturationview   # the mosaic's linear values and its saturation flags on the raw grid, lazily (both compose with channelview)
public LinearRawView, SaturationView, PhotositeColors   # the lazy views' types (photosite_colors returns the last)
public raw_provenance           # decoder, mode, LibRaw version and frame map, as plain data
public cfa_string, photosite_colors   # the pattern as letters; each photosite's colour index (the pattern tiled)
# The sensor model (raw/sensor_model.jl; spec 2026-11-13, rulings D1–D13): a body's characterisation, per ISO a component
# per slot; a frame's model, resolved from it; absence is a type
export SensorCharacterization, SensorModel, sensor_model   # ONE body's per-ISO components (host); ONE frame's black, noise and defects; THE resolver (a lookup)
export FileBlack, ChannelBlack, Dark               # the black slot: the RAW's own; per channel; a master dark (its channel black + per-photosite offset and variance)
export NoNoise, ReadNoise, PoissonGaussian, RelativeNoise   # the noise slot: none; σ_r alone; the gain and σ_r; (σ_rel·x)²
export NoDefects, DefectList                       # the defect slot: none; photosites with their onset exposures
public BlackComponent, NoiseComponent, DefectComponent, SensorEntry   # the slots' supertypes; a characterisation entry
public SensorSource, ModelReason, Matched, NoCharacterization, UnmatchedISO, OtherBody, DarkOutOfBand   # a component's source (an enum module); why a frame got its model
public content_digest                              # a SensorModel's identity: sha256_hex(canonical_json(its tree))
public component_sources                           # a SensorModel's provenance: each slot's SensorSource (nothing when absent), its reason, the override
public linear_quantum                              # one RAW code in a linear view's units, per photosite: 1/(white − black[c])
public value_variance                              # the noise law's variance of a linear value at a photosite (a censored one's at the white level)
public Darks, defect_mask                          # the black slot's Darks: one Dark per exposure band (0.10.3); the defect slot as a mask over the visible raw
export PhotonTransfer, MasterDark, defect_onsets   # the estimators (raw/sensor_estimators.jl): a FitResult of a measured PoissonGaussian (one frame, scheduled for removal: an estimated one); a Dark and ReadNoise; masks into a DefectList
export DarksAndFlats                               # the builder (raw/sensor_estimators.jl): dark bursts and a photon-transfer series into ONE body's characterisation at one ISO, by the three estimators above
public PhotonTransferMetadata                      # the photon-transfer series' FitResult metadata: the range fitted, the intercept, the μ² test
public NoiseEstimateFailed                         # the estimators' failure

# -----------------------------------------------------------------------------
# 4. COMPOSITION & INTERFACE - Abstract types for feature packages
# -----------------------------------------------------------------------------
# Core composition primitive (defined in base/types.jl)
export Attributed
public weight_of, value_of         # a datum's weight (1.0 without one) and its wrapped value
export AbstractDetection           # = Attributed{<:Union{FeatureFrame, Uncertain{<:FeatureFrame}}}
export feature_frame               # Interface function stub: a detection's feature frame
public BoundedRange                # Validated range type
export Correspondence, correspondences, ScoredCorrespondence
# Columnar correspondence collection + access protocol + lazy lifts (#21).
# NOTE: `Correspondences` (collection of pair-correspondences) is distinct from
# VGF's `CorrespondenceSet` (ONE n-tuple of mutually corresponding elements).
export Correspondences, PointSet, sources, targets, hasattr, withattrs
public block_order, split_blocks   # grouped data: the sorted-key block order (key sets checked); a block-ordered vector back per group
export points
public planar_lift, MappedColumn
public lift   # not exported: Makie exports its own `lift`

# -----------------------------------------------------------------------------
# 5. UNITS AND UTILITIES
# -----------------------------------------------------------------------------
# Unit constants of the stack's registry, StackUnits: exact rational scales (base/units.jl).
export px, dpi, pt, mm, cm, μm, m, inch, ft
public StackUnits     # the registry (FlexUnits' RegistryTools): uparse, qparse, @u_str, @ud_str over exact scales
public BaseQuantity   # FlexUnits' concrete stored form of a base quantity (base/units.jl)
public base_quantity  # the one conversion a constructor applies to a quantity it stores
export ustrip, uconvert, dimension, DimensionError, ConversionError
export @ud_str, uparse, qparse
export parse_unit, unit_string, strip_or_bare
public strip_pixels, strip_point, attach_point, attach_length   # a pixel-sized argument as a plain number; a point's and a length's unit moves (what a carrier's ustrip / with_unit are built from)
public has_units, with_unit, strip_meters   # plain or unitful; with_unit is ustrip's inverse on the stack's carriers, strip_meters the boundary's strip
export Size2
public ParametricFieldVector   # a FieldVector whose one parameter is its eltype: an eltype change keeps its type (base/size2.jl)
export Gray, N0f8, N0f16  # Image types
public filter_kwargs, validate_dir
public stable_seed   # the seed of every random stream, keyed by name (base/utils.jl)
public canonical_json   # the canonical JSON of a lowered tree (sorted keys, shortest round-trip numbers): what a content identity hashes
public sha256_hex    # lower-case hex SHA-256 of a string's bytes, a byte vector or a stream (a file: `open(sha256_hex, path)`)
public RetiredKeyword, refuse_retired_keyword   # the one refusal of a retired keyword (base/utils.jl)
public require_extension   # the one check for a package extension a call needs: its message, or the MethodError (base/utils.jl)
public @fieldwise   # field-wise ==, isequal and hash of a plain value type, together (base/utils.jl)
public opencv_lens   # OpenCV's distortion vector as its lens (cameras/lenses.jl; VisualGeometryToolkitIO's opencv_coefficients is its inverse)
public resize_buffers!   # every buffer of a workspace resized to n (base/utils.jl)
public checked_float   # a configuration value's held number, checked once (base/utils.jl)
# FileCache moved to VisualGeometryToolkitFeatures

# Serialization traits (DimTrait, canon_value, etc.) moved to VisualGeometryToolkitFeatures

# -----------------------------------------------------------------------------
# 6. ADVANCED/INTERNAL - Matrix types, traits
# -----------------------------------------------------------------------------
# Matrix types (for low-level operations)
# AbstractHomConicMat, HomEllipseMat, HomCircleMat, Conic are in base/types.jl
# (symmetric by storage, class-checked); the transform class is the MAP's type
# (EuclideanMap ⊂ SimilarityMap ⊂ AffineMap ⊂ HomographyMap), not a matrix's
public AbstractHomConicMat
export HomographyMat
export HomEllipseMat, HomCircleMat, Conic
export AbstractFundMat, FundMat, EssentialMat, FixedModels

# Primitive traits (behavioral dispatch)
public HasBoundaryTrait, HasBoundary, NoBoundary, has_boundary
public OverlapMethod, AnalyticOverlap, BoundarySampled

# Conic traits
export ConicTrait,
    CircleTrait, EllipseTrait, ParabolaTrait, HyperbolaTrait, DegenerateTrait
public FrameScaleTrait, PointShape, IsotropicScale, ShapeFactorScale, frame_scale

# Solver backend trait (select implementation: NativeSolver, PoseLibSolver)
export AbstractSolverBackend, NativeSolver, PoseLibSolver
export classify_conic
export is_ellipse, gradient
export canonical_basis

# -----------------------------------------------------------------------------
# 7. ROBUST ESTIMATION - Loss functions and scale estimators
# -----------------------------------------------------------------------------
# Abstract types and interfaces
# Robust-estimation interfaces (robust/estimation.jl)
public scale_s2   # the squared scale ŝ² of a ConsensusSet, DeployedLoss or FixedS2
export Irls, Triggs   # the core optimization strategies (robust/strategies.jl)
export AbstractScoring, AbstractOptimizationStrategy, RefitFamily, FixedScale,
    AbstractWeightPolicy, update_weights!, update_nuisance!, FrozenNuisance
# The interface machinery behind them: public, reached qualified or imported by
# name. ConsensusSet is read through its accessors (inlier_count, scale_s2, consensus_score,
# is_fresh/check_fresh), never by field name.
public ConsensusSet, consensus_score, is_fresh, check_fresh, NativeRefit, ExternalRefit, optimization_path, OptimizationPath, LossFamily,
    path_suffix, path_marker, ScaleInterface, ConsensusAnchored, FollowsScorer, SelfScaling, NoScale,
    UnspecifiedScale, scale_interface, lo_label,
    lo_marker, loss_family, NormalizedWeightPolicy, inlier_weight, robust_weight, is_inlier,
    inlier_mask
# -----------------------------------------------------------------------------
# K+ CONTRACTS (robust/problem.jl, scale.jl, mixture.jl, posterior.jl,
# normalizer.jl, scoring_contract.jl, baseline_scorers.jl, lo_contract.jl):
# public, reached qualified or imported by name.
# -----------------------------------------------------------------------------
# The constraint-problem protocol.
# (`mahalanobis_distance` and `whitened_residuals!` are exported/public below,
# with their model-level methods.)
public AbstractConstraintProblem, data_size, codimension, minimal_sample_size, mahalanobis_distances!,
    residual_context, whitened_residual, observation_covariance, solver_covariance, provides_solver_covariance,
    refine!, refit_workspace
# The robust-statistics toolkit.
export ScaleMAP, SquaredScale   # the inverse-gamma MAP of a squared scale, and its model tag (robust/scale.jl)
export ConsensusScale   # the Student-t scale ŝ² of a consensus set under a scorer (robust/scoring_contract.jl)
public IGPrior, JeffreysPrior, seed_posterior!, reset_posterior!, partition_rss, weighted_rss,
    weighted_sq, square_distances!, StudentTMixture, inlier_posterior, posterior_weight,
    posterior_weight_derivative, mixture_nll, nu_point_terms, next_nu_from_sums,
    PosteriorWeightState, sq_distances, s_hat_sq, student_t_dof, inlier_prior,
    Estimated, FixedS2, FixedPrior, FixedNu, ConsensusDof, update_scale!, update_nu!,
    update_inlier_prior!,
    GauInlier, truncated_log_normalizer
# The scoring contract and the baseline scorers.
public scoring_workspace, score!, inlier_count, consensus_order, decision_boundary,
    has_decision_boundary, is_predictive, scored_model, scale_prior, outlier_halfwidth,
    score_bound, check_workspace, consensus_set, inlier_probabilities!,
    score_model!, consensus_mask!, ScoreBuffers, residuals, scores, consensus_mask,
    with_width, AbstractThresholdScoring, RansacScoring, MsacScoring, @threshold_scoring_constructors, ThresholdScoringWorkspace, residual_quality,
    SCORING_TAGS
# The Student-t + uniform marginal scorer and its partition sweep (robust/partition_sweep.jl,
# robust/student_t_uniform_scoring.jl; moved from RANSACScoringDoneRight, 2026-11-11). The
# estimated-support hooks (`estimates_outlier_support`, `outlier_context!`, `outlier_cost`,
# `scored_outlier_halfwidth`) are what another package's outlier model implements.
public StudentTUniformScoring, Predictive, AbstractLabelPrior, FlatLabelPrior, ProfiledLabelPrior, BetaLabelPrior,
    LABEL_PRIOR_TAGS, label_prior_table, AbstractOutlierModel, FixedHalfwidth, outlier_model, label_prior,
    estimates_outlier_support, outlier_context!, outlier_cost, scored_outlier_halfwidth, suffix_sums!,
    ScoringWorkspace, default_scoring_workspace, sweep!, sweep_order, penalties, sort_key,
    lg_table, log_gamma_table, partition_score, prefix_sweep, ig_sweep_kernel!, RadixPermBuffers, radix_key, radix_sortperm!,
    score_sq_residuals!
# The local-optimization contract.
public lo_workspace, locally_optimize!, lo_estimate, LoInfo, lo_width, loss_at,
    width_scale_interface, width_s2, check_composition, width_value,
    external_refit!, external_workspace, prepare_external!, with_stops
# Selection over a benchmark pool record (robust/pool_selection.jl).
public best_pool_model!, selection_staging, stage_selection, select_on_grid!
public has_residual_quality, support_sq_loss_width, sorted_squared_residuals, exact_pm_score_kernel!, argmax_models_kernel!   # the exact grid selection (robust/pool_grid_kernels.jl)
# The contract conformance helpers (ext/VisualGeometryToolkitCoreTestExt with Test).
public test_scoring_contract, test_local_optimization_contract, test_constraint_problem, test_manifold_contract, test_termination_record, check_algorithm_traits
# The MAP inlier rule on a posterior membership weight (posterior > ½), the one
# definition every posterior decision in the stack calls.
export is_map_inlier

# Unified robust-loss family (robust/losses.jl, see LOSSES.md): shape tags,
# traits, and the verbs that read a loss's own width. `decision_width` is the
# one "where the decision flips" conversion (methods per owner).
export AbstractLossShape, GaussianShape, WelschShape, GemanMcclureShape,
    CauchyShape, SmoothTLSShape, TLSShape, HuberShape, liftable, bounded,
    lift_wmax, lift_rho, lift_conjugate, lift_weight, lift_zblock, lift_cost,
    decision_width
# A shape's loss family and display short-name (robust/losses.jl).
public loss_family, loss_label
# The width quantities as dispatch tags, their persisted names, and the scale
# multiple → native width map (robust/width_axes.jl); RANSACScoringDoneRight
# adds the OutlierHalfwidth method of `to_native`. Public, not exported.
public WidthAxis, EfficiencyConstant, LossWidth, OutlierHalfwidth, width_axis, width_axis_name, to_native,
    native_map, outlier_halfwidth_to_loss_width, loss_width_to_outlier_halfwidth
# The chart-rows contract (robust/rows.jl): what a lifted local optimizer reads
# of a chart problem — its provider's whitened rows, Jacobian and per-point
# norms — and the one task-local reuse policy every per-call scratch workspace
# draws from. The lifts themselves are LocalOptimizationDoneRight's.
public RowsWorkspace, rows_workspace, task_buffers, point_norms!,
    rows_provider, lift_init, lift_refresh!, lift_jacobian!, lift_retract, lift_model,
    lift_valid, lift_rows, lift_residuals, lift_size
# M-estimator width interface: subtype AbstractMEstimator, define
# `efficiency_constant(::Type{MyShape})`, inherit the rest. `loss_width` and
# `sq_loss_width` stay UNEXPORTED (public, robust/losses.jl) — they are also the
# natural keyword and variable names at every call site; call them qualified.
export AbstractMEstimator, efficiency_constant
public refit_width   # the refine contract's loss width from `scale` xor `width` (robust/lo_contract.jl)
public codimension_factor
# The robust stages' scale hand-off (base/scale_source.jl): each robust result records ONE
# scale and its ScaleSource; `scale_input` parses a stage's `scale`/`width` keywords.
public ScaleSource, ScaleGiven, ScaleUpstream, ScaleEstimated, ScaleNone, noise_scale, scale_source,
    ScaleInput, scale_input
# The termination record of every fit (base/return_code.jl): the verdict, a `ReturnCode.T` (SciMLBase's
# names and success rule, matched without the dependency), and the rule that fired, a `StopRule`.
export successful_retcode   # the success test of a result or a return code (SciMLBase's)
public ReturnCode, StopRule, NoRule, ClosedForm, CostDecrease, IncrementSize, RejectionCap,
    ParameterChange, NoImprovement, ExactFit, ToleranceMet, LadderConverged, LeftBasin, ShapeGate, IterationCap, TimeCap,
    NonFinite, Callback, TrialBudget, AdaptiveCount, SeedKept, found_model, worst_retcode
# Per-datum weights and their kind (robust/weights.jl): `weights(result)` is a plain vector; its
# meaning, and inlier_mask(result)'s cut, is the producer type's WeightKind trait.
# The core optimization strategies and the registry machinery every package registers its strategies with
# (robust/strategies.jl).
public LOSS_TAGS, STRATEGY_TAGS, strategy_loss, lo_loss, fixed_width, lo_width_value, lo_admits_shape,
    lo_tag, lo_defaults, lo_parametric, lo_admits, lo_key, lo_field, lo_field_from_toml, lo_absent, lo_validate,
    lo_construct, lo_efficiency_constant_shape, lo_has_default, lo_takes_width, @lo_registry
public WeightKind, BinaryWeights, PosteriorWeights, IrlsWeights, weight_kind, unit_weights
export MedianNormScale, NoiseScale   # the robust noise scale σ of residual vectors, median(‖r‖) / √quantile(Chisq(d), 0.5), centred on the model, and its model tag
# A DEPLOYED loss carries the width it runs at as `efficiency_constant` (the multiple
# of the noise scale) and `s2` (noise VARIANCE, always supplied by the caller);
# `AnyLoss` is either a deployed loss or an annealed one, and is what the
# width-reading verbs above dispatch on.
export deploy, DeployedLoss, loss_shape, rescale, retune
public AnyLoss, target_loss
# GNC graduation: the loss IS the homotopy's target, and a point along the
# path is `anneal(loss, μ)` — the target wearing its position, as an
# `Attributed`, because μ is not one quantity across the families.
export gnc_surrogate
public anneal, AnnealedLoss, GncSurrogate, MuScaled, WidthAnnealed, ConvexityAnnealed,
    BandAnnealed, NoSurrogate
# GNC surrogate facet, dispatched on `gnc_surrogate`: the Black–Rangarajan band
# weight (the one surrogate with no counterpart in the shape math — GM/Welsch
# are `lift_weight` at the annealed scale μ·c̄², and every target loss is the
# shape's own ρ) and the engine vocabulary (the family's μ-schedule is
# LocalOptimizationDoneRight's, with the GNC lift).
export gnc_tls_weight
export gnc_weight, gnc_target, gnc_mu0
public gnc_entry_mu0, gnc_mu_cap
# Barron α-family loss (facet B; the smooth-and-lift α-dial)
export BarronShape
# The model manifolds (the contract in base/manifold.jl, the instances in
# geometry/manifolds/): local parameterizations + the first-order covariance
# change between charts (`transform_covariance`; the ambient space is the
# chart `EuclideanManifold(ch)`). The `model` accessor stays unexported
# (qualified access) — the name is too generic for the export surface. The three
# covariance verbs: `propagate` (through a map), `transform_covariance` (between
# charts), `implicit_covariance` (of an estimate).
export Manifold, EssentialManifold5, FundMatManifold7, HomographyManifold8, RigidManifold6,
    transform_covariance
public tangent_size, EssentialManifold6, SubsetManifold, LinearSubspaceManifold, restrict, retract, recenter,
    recenter_pose, retract_jacobian, action_jacobian, pose_action_jacobian, retract_directions, s2_tangent_basis, s2_tangent_basis_matrix,
    SL3_BASIS
public anchor_svd   # FundMatManifold7's anchor (U, σ, V)
public tangent_part   # a manifold's coordinates in a stacked tangent vector (product parts; NLLSsolver variables, robust/lm_core.jl)
public RotationChart, SO3Manifold   # the 3-dof rotation chart of the rigid family (minimal_manifold of a rotation)
public LeftRigidManifold6   # the left-perturbation pose chart constraint_with_jacobians(pose, …) differentiates
public RigidExpManifold6    # the decoupled pose chart: exp on R from the left, t free (hand-eye)
public RigidChart, RotationParam, MRPParam, ExpParam, TranslationCoupling, FreeT, CarriedT   # the rigid chart family the three pose charts alias
public EssentialManifold, EssentialTranslation, S2TangentT, RenormalizedT   # the essential chart family EssentialManifold5/6 alias
public zero_tangent   # a chart's anchor coordinates, v = 0, in its float type
public ambient_coordinates   # a model's ambient coordinates, which a manifold's default retract_jacobian differentiates
public SphereManifold       # S^{N−1}: a model up to scale and sign (minimal_manifold(::RadialCamera))
public EuclideanManifold, ProductManifold   # a plain vector; a model of independent parts (minimal_manifold(::RadialHomography))
public Line2DManifold       # a 2D line: normal angle ⊕ offset (minimal_manifold(::Line2D))
public CircleManifold       # a 2D circle: centre ⊕ log radius (minimal_manifold(::Circle))
public EllipseManifold      # a 2D ellipse: centre ⊕ log shape (minimal_manifold(::Ellipse))
# Implicit-function solver covariance in the manifold coordinates
# (geometry/manifolds/covariance.jl): ONE function, `implicit_covariance` — the
# square solve Σ̃_v = J·Σ̃_x·Jᵀ, J = −(∂_v g)⁻¹·∂_x g, and the whitened-constraint
# sandwich of an overdetermined one; from a chart or from blocks — plus the
# inverse retraction used by the MC calibration harness.
export implicit_covariance, minimal_manifold
public local_coordinates, constraint_dim
public manifold_constraints, constraint_jacobians   # the stacked constraints of a sample and their Jacobians, at any chart coordinates
# Image-domain confidence regions (geometry/confidence_regions.jl):
# confidence ellipses and Hartley-Zisserman epipolar-line bands (a transferred
# point's model covariance: `propagate(transform_deriv_params(H, u), Σθ)`).
export confidence_ellipse, LineConfidenceBand,
    epipolar_band, band_boundary, in_band
public band_conic
# Generic block-coordinate-descent loop (robust/block_coordinate_descent.jl,
# hoisted from VisualGeometryToolkitEstimation): the model/nuisance/weights loop + its
# extension verbs.
export AbstractBlockCoordinateMethod
public init_state!, update_model!, update_residuals!, post_iteration!,
    stopping_criterion, block_coordinate_result
# The loop in Manopt.jl's names (public, never exported: a future `using Manopt`
# must not clash): the stopping criteria and the recorder. The solver steps (`initialize_solver!`, `step_solver!`,
# `stop_solver!`) are Core-internal drivers (CORE_INTERNAL_DRIVERS).
public StoppingCriterion, stop_reason, StopAfterIteration, StopWhenSolveFailed, StopNever, StopWhenAny, StopWhenIncrementLess,
    Recorded, current_cost, current_s2
# Best-tracking of an instance that claims descent (robust/block_coordinate_descent.jl):
# the best iterate is `Attributed(θ, (; cost))`.
public keep_best
# The chart LM (robust/lm_core.jl): NLLSsolver on the row protocol below;
# its kernel and workspace are internal (a refine reaches them through `solve`/`init` on a `RefineProblem`).
# The chart-LM protocol a caller's linearization state implements (robust/lm_core.jl).
public residual_rows!, residual_jacobian_rows!, residual_cost!, residual_normal_equations!, is_stationary, loss_robustifier
public reduce_normal_equations, reduce_cost   # a device state's two reductions from its per-work-item partial sums
# The LM's stop settings (their one owner), its multi-block problem and the device LM's stop settings; whether the
# loaded NLLSsolver has the still-unreleased Schur system (robust/lm_core.jl).
public LmStops, StaticLmStops, LmDamping, MarquardtDamping, LevenbergDamping, has_nlls_schur
public Eliminable   # an NLLSsolver variable the Schur system may eliminate (a bundle's structure points)
public finite_cost   # a block's cost as its LM reads it
# The stack's naming checker (ext/VisualGeometryToolkitCoreTestExt; loads with Test): every stack package's
# quality test runs it on itself; reached qualified.
public check_naming, NamingViolation, naming_scope
# The stack's one RAW path (the same extension): a decoding library or a CFA interpolation outside
# VisualGeometryToolkitFeatures' raw module is a finding.
public check_raw_decoding, RawDecodingViolation
public check_duplication, DuplicationViolation
# No call splats a collection whose length is data (the same extension; DUPLICATION.toml's [[splat]] exceptions).
public check_splat, SplatViolation
# The stack's shared test helpers (ext/VisualGeometryToolkitCoreTestExt with Test;
# test_quality_gates in ext/VisualGeometryToolkitCoreQualityExt with Test, Aqua,
# ExplicitImports and JET): every stack package's tests call them qualified.
public rows_cost, check_rows_jacobian, test_naming, test_duplication, test_splat, test_docs, thrown_message, warm_allocated, sum_first_components, test_quality_gates, sensor_fixture,
    test_recorded, RECORDED_NESTED_STATES   # a Recorded block-coordinate run is the bare run
# The README's examples, run as a reader runs them (the same extension): every stack package's readme test.
public ReadmeExample, readme_examples, page_examples, install_lines, install_table, install_packages, loaded_packages, readme_environment, run_readme_child,
    test_readme_row, test_readme_example, julia_blocks
public sqrt_weights   # its √weight buffer

# -----------------------------------------------------------------------------
# 8. PROJECTIVE SOLVERS - Homography and fundamental matrix
# -----------------------------------------------------------------------------
# Solver layer (#21): the normalizations (strategies and CorrespondenceNormalization), the
# minimal-solver protocol, registry.
# `solve(MinimalProblem(M, cs, idx), solver)` (FixedModels) is THE minimal protocol; the one-step
# solvers are closed-form algorithms (`solve(EstimationProblem(HomographyMat, cs), DLT())`, geometry/solvers/closed_forms.jl).
public CorrespondenceNormalization, source_map, destination_map   # a correspondence set's normalization as a value (models move by ∘ with its sides)
export HartleyNormalization, DiagonalNormalization   # normalization strategies, applied as AffineMap(strategy, points)
export MinimalSolver, model_type
public sample_size
public max_solutions
export Homography4pt, Homography5ptRadial, Fundamental7pt, Essential5pt, P3P
export Rotation2pt   # the 2-point rotation of bearing pairs (Kabsch on the minimal sample)
export Circle3pt    # the circle through three points (the circumcircle)
export Ellipse5pt   # the ellipse through five points (the conic, when it is an ellipse)
# Public, not exported (2026-09-15 audit): the solver registry is consumed only by tests.
public minimal_solvers, minimal_solver, induced_models

# The closed-form algorithms (geometry/solvers/closed_forms.jl): one deterministic step each
export DLT, Kabsch, ChordalMean, SpectralAveraging, AbsoluteRotations, TotalLeastSquares, DirectEllipse, NearestPoint, Triangulation

# Homography solvers
export homography_dlt!   # the DLT's inner-loop form on a caller's buffer and normalization
public homography_4pt   # positional minimal kernel under Homography4pt (public, not exported)
export RadialHomography, AbstractRadialModel
public homography_5pt_radial   # positional minimal kernel under Homography5ptRadial
public homography, division_coeff, division_coeffs   # RadialHomography accessors (plane part H, the lens coefficient k of N = 1, all N coefficients)
# `center` and `direction` are the radial family's accessors (radial_models.jl,
# cameras/calibration.jl). PUBLIC, not exported: both names are far too generic
# for a foundational geometry package to inject into every `using` — the same
# collision class that made a downstream alias named `Detection` unloadable
# against VisualGeometryToolkitFeatures' blob `Detection`.
public center, direction
export radial_transfer
public radial_outline, radial_in_front, OUT_OF_FIELD_RESIDUAL   # the division model's image outline; its front-hemisphere extent test; the one out-of-field residual
# `project`/`backproject` gain RadialHomography methods (the division model
# as an uncalibrated projection/back-projection model) — exported with the
# camera verbs above.
public sign_normalize, unit_normalize
export transfer_ellipse
public plane_map   # a posed camera's z = 0 plane → image map, distortion_map ∘ the pinhole twin's plane homography (cameras/cameras.jl)
export constraint_with_jacobians
public test_model, test_cheirality, test_conditioning
public cheiral_pose_fast   # the 4-way cheirality vote over motion(E), on bearings
public dlt_conditioning, test_dlt_conditioning   # the DLT DESIGN matrix: its null-space gap, and the gate over it
public test_sample, test_consensus, assert_unit_bearings

# Fundamental matrix solvers
export fundamental_dlt!   # the DLT's inner-loop form on a caller's buffer and normalization
public fundamental_7pt   # positional minimal kernel under Fundamental7pt
public ellipse_log_shape, ellipse_from_log_shape   # the ellipse log-shape chart (cx, cy, S₁₁, S₁₂, S₂₂)
public tls_line_statistics        # TotalLeastSquares' line, weighted residual sum and (φ, d) information
export sampson_distance, sampson_residual, mahalanobis_distance   # geometric (Sampson) and noise-whitened distances
public sampson_residual_with_normal   # the Sampson residual and its normal basis: what `whiten` takes
public constraint   # g alone: the `<f>` of `constraint_with_jacobians` (algebraic, not a distance)
public constraint_rounding_scale   # a model's rounding scales at an observation: what the Sampson degeneracy rule reads
public sampson_residual_with_jacobian, observation_gradient_jacobian   # the Sampson residual's exact model Jacobian and the model protocol it reads
public sampson_residuals!, whitened_residuals!, sampson_jacobian_rows!, whitened_jacobian_rows!   # over an observation set (columns: noise, keywords; unweighted): one KA kernel each
public weighted_whitened_residuals!, weighted_whitened_jacobian_rows!   # the whitened rows times the set's sqrt_weights: a weighted fit's (the chart LM's) rows
public constraint_keywords   # the attribute columns a model's constraint takes as keywords (M₁, M₂ on bearings)
public sampson_distances!   # the n × M matrix of sampson_distance, models by elements (a pool's residuals)
public TransferForm   # the homography's transfer constraint
public radial_transfer_rows!, radial_transfer_jacobian_rows!   # the division-model transfer LM rows
# Slot-labeled epipolar forms (0.8, geometry/forms.jl): the forms layer.
# `EpipolarForm` labels the two argument SLOTS of the bilinear form
# x₂ᵀMx₁ = 0 (FundMat/EssentialMat stay frame-free algebra); `epipolar_map` is
# the honest point → line correlation (NO inv — rank 2), whose frame change is
# `∘` with collineations (M ↦ H₂⁻ᵀMH₁⁻¹); `epipoles` exposes the kernels.
export EpipolarForm, EpipolarMap, epipolar_map, epipoles
public compose_jacobian   # ∂vec(outer ∘ m ∘ inner)/∂vec(m): pulls a composed constraint's G_θ back to the model
# `motion(::EssentialMat)` extracts (R, t) cheirality candidates via native
# SVD (in this package).  `motion(::HomographyMat)` extracts (R, t, n)
# Malis–Vargas candidates and is provided by the PoseLib.jl extension.
# Type alone disambiguates which algorithm runs.
export motion
# `essential_from_fundamental` is removed — use the typed
# `EssentialMat(F::FundMat, K1, K2)` constructor instead (defined in
# geometry/solvers/fundmat.jl).  The reverse direction is `FundMat(E, K1, K2)`.
export translation_angle, angle_between, skew   # angle_between(u, v): the well-conditioned atan(‖u × v‖, u · v)
export exp_so3, log_so3, left_jacobian, exp_se3, log_se3
public reproject_so3   # a drifted rotation matrix back on SO(3), by its unit quaternion (the charts' one re-anchoring)
public SO3        # group tag: the type-argument slot of left_jacobian(SO3, ω)
export mirror   # SO(3) projection is Rotations.nearest_rotation

# PoseLib-only solvers (no native VGC implementation)
public essential_8pt   # the 8-point kernel under DLT(PoseLibSolver()) on an essential matrix
public essential_5pt   # positional minimal kernel under Essential5pt

# NOTE: the heteroscedastic line fit, LineFitResult moved to VisualGeometryToolkitEstimation

# SVD workspace for zero-alloc null-space computation (used by solvers)
public SvdWorkspace, svd_nullvec!

# Covariance propagation: propagate(J, Σ) = J * Σ * J'
export propagate, whiten
public whitening_factor   # L⁻¹ of the propagated constraint covariance, frozen once

# -----------------------------------------------------------------------------
# 9. STACK QUALITY CONTRACTS - tag registries, package boundaries
# -----------------------------------------------------------------------------
# The helpers the stack's estimator and scorer packages build on (the chart LM's
# workspace and solves, the product chart's parts, the rotation algorithms'
# stationarity conditions, the radial-coefficient law, the PnP pixel whitening,
# the covariance block rows, the radial-H centred ray, the correspondence
# attribute columns, the weights checks and the whitened constraint rows):
# public, unexported — reached qualified or by explicit import.
public manifold_parts,
    kabsch_stationarity, chordal_mean_stationarity, rescale_radial_coeff, pnp_pixel_whitening,
    block_rows, radial_ray, attrs_of, attribute_column, cd_pair, sigma_max, check_weights,
    weights_column, sq_norm, whitened_constraint_rows, zero_sample!, sample_point_held
# The one TOML tag → type map and its spelling rule (quality/tag_registry.jl),
# the dependency allow-list, the private-name scan and the extension points
# (quality/stack_contracts.jl). Reached qualified; the quality gates
# (ext/VisualGeometryToolkitCoreQualityExt) run them over every stack package.
public snake_case, TagRegistry, tag_of, expected_tag, tag_rule_violations, SCALE_INTERFACE_TAGS, TARGET_CALIBRATION_TAGS, PLANAR_MAP_TAGS, calibration_tag, length_mask,
    tag_family, tag_paths, retired_tags, tag_registries,
    tag_table_violations, config_tag_violations
public stack_dependencies, paper_projects, stack_dependency_violations, private_name_violations, project_owner,
    CONTRACT_GENERICS, contract_generic_violations, CORE_INTERNAL_DRIVERS, SOLVER_HOOKS
# What the agent instruction files may not carry (quality/agent_docs.jl).
public AGENT_DOC_FORBIDDEN, agent_doc_violations
# The one copy of the stack conventions (quality/conventions.jl).
public conventions_dir, convention_files
# The git hooks every stack repository runs (githooks/, quality/sync_manifest.jl):
# re-resolve the untracked Manifest when git moves a Project.toml.
public sync_manifest, install_githooks, githooks_dir
# The CI of a stack repository (quality/stack_ci.jl): one implementation, called by every workspace's CI.
public stack_ci, workspace_packages, workspace_settings, affected_packages, registration_violations,
    workspace_agent_doc_violations, source_downstream, codecov_config, docs_inventory, docs_local, docs_linkcheck_ignore

# =============================================================================
# INCLUDE ORDER - Dependency-aware loading
# =============================================================================
#
# The include order is carefully managed due to circular dependencies between
# transforms, primitives, and detection types. This documentation explains
# WHY the order matters.
#
# DEPENDENCY GRAPH (arrows show "depends on"):
#
#   base/units.jl          (no dependencies)
#        ↓
#   base/types.jl          (loads interface.jl, defines conic matrices)
#        ↓                  Provides: AbstractDetection, HomEllipseMat, HomCircleMat
#   base/utils.jl          (utilities, uses types)
#        ↓
#        ↓                  Pure math, no VGC deps
#   transforms/matrices.jl  (transform matrix hierarchy: composition promotion)
#        ↓
#   transforms/euclidean_map.jl  (EuclideanMap for camera poses)
#        ↓
#   primitives/primitives.jl  (submodule: Ellipse, Circle, Disc, etc.)
#        ↓                     Uses: HomEllipseMat, HomCircleMat from types.jl
#   transforms/conversions.jl  (coordinate conversions)
#   transforms/coord_maps.jl   (coordinate mappings)
#   transforms/region_maps.jl  (canonical and log-polar maps)
#   transforms/homography_map.jl   (projective transforms)
#        ↓                     All use: Ellipse, Circle from Primitives
#   geometry/solvers/solvers.jl        (P3P and geometric solvers)
#   geometry/solvers/homography_solvers.jl  (homography solvers, public API)
#   geometry/solvers/fundmat.jl             (F-matrix solvers, public API)
#        ↓
#   cameras/cameras.jl         (submodule: camera models, projection)
#        ↓                     Uses: Primitives

#                              Uses: Cameras, Primitives
#
# CRITICAL DEPENDENCIES:
# 1. types.jl MUST define HomEllipseMat/HomCircleMat BEFORE Primitives
#    (Primitives extends these with Ellipse constructors)
# 2. Primitives MUST be loaded BEFORE coord_maps.jl, region_maps.jl
#    (those files use Ellipse type from Primitives)
#
# =============================================================================

# Base types and utilities

# Shared machinery for the package family (unexported — import by name):
public present_kwargs, check_keys, required_key, is_finite_real, toml_skip_fields, toml_key, toml_value,
    toml_field, toml_table, allowed_keys, read_table, convert_field, toml_default, write_toml,
    toml_field_name, parse_defaults, toml_unbounded, unbounded_from_toml
public CONFIG_VERSION_KEY, CONFIG_VERSIONS_KEY, ConfigMigration, ConfigVersions, current_config_version, migrate_config, CONFIG_VERSIONS   # the versioned configuration converter (base/config_toml.jl), Core's own
public install_artifact, huggingface_token, is_published_url   # the one install of a published artifact (base/artifacts.jl)
public ArtifactStore, artifact_store, with_artifact_store, set_site_artifact_store!, store_file, download_verified,
    store_name_clashes, migrate_artifacts, install_built_artifact   # the artifact store: its resolution, the one wrapper of Pkg's override, a single file, a built tree, depot → store
public lgamma_lanczos, digamma_stirling, trigamma_stirling, normcdf_as, lu_solve!, tree_sum!,
    bilinear_sample_clamped, bilinear_sample, bilinear_weights, is_inside_texel_centers
public draw_ellipse!, draw_projected_ellipse!, draw_polyline!
# Reached by qualified access or explicit import from the family's packages
# (VisualGeometryToolkitEstimation, VisualGeometryToolkitEval, RANSACScoringDoneRight, BlobBoards,
# VisualGeometryToolkitIO, PoseLib, VisualGeometryToolkitFeatures):
public Cameras, Primitives, Synthetic, Pools, SpatialQueries, reference_frame, is_valid_solution,
    poly!, thin_ratio, is_orientation_preserving,
    rect_corners, is_convex_quad   # the extent checks' corner order and winding test

include("base/units.jl")    # the stack's unit registry (exact scales) and constants px, mm, dpi, … - no dependencies
using .StackUnits: @ud_str, uparse, qparse
include("base/size2.jl")    # Size2
include("base/feature_coords.jl")   # _strip_coords: the feature-coordinate compute boundary
include("base/frames.jl")   # Frame{N} tag hierarchy — BEFORE types.jl (CovMat/PrecMat frame params)
include("base/image_frames.jl")   # 2-D image frames (retinal/pixel/target-plane/distorted) — AFTER frames, BEFORE types.jl
include("base/types.jl")    # Loads interface.jl, defines AbstractDetection, conic matrices
include("base/correspondence_set.jl") # Correspondences columnar container + sources/targets protocol + lift
include("base/coordinates.jl")    # to_affine / to_euclidean — used by Primitives + transforms
include("base/return_code.jl")    # ReturnCode (SciMLBase's names), StopRule, worst_retcode — the termination record (before FitResult, whose core holds it)
include("base/fit_result.jl")     # FitResult, SolveStats — the solution of every estimation problem
include("base/termination_accessors.jl")  # successful_retcode/found_model on a FitResult (uses FitResult)
include("base/solve_interface.jl") # the estimation interface: problems, algorithms, kinds, the front end solve/init → __solve/__init (CommonSolve; the SciML mapping)
include("base/scale_source.jl")   # ScaleSource, noise_scale/scale_source, scale_input — the robust stages' scale hand-off (uses FitResult)
include("base/bundle_metadata.jl")  # BundleMetadata: a bundle refinement's metadata, its scale record (uses ScaleSource)
include("base/utils.jl")    # Geometry utilities - uses types
include("base/canonical.jl")   # canonical_json: the canonical JSON every content identity is the sha256_hex of
include("base/config_toml.jl")  # TOML config skeleton shared by every package with a configuration of record
# THE defaults of record of this package (configs/default.toml): the strategies' tables and the LM's stop settings ([lm])
const _CORE_DEFAULTS = parse_defaults(normpath(joinpath(@__DIR__, "..", "configs", "default.toml")); versions = CONFIG_VERSIONS)
include("base/artifacts.jl")    # the artifact store and install_artifact, the one artifact install (uses config_toml.jl's TOML, utils.jl's sha256_hex)
include("quality/tag_registry.jl")  # TagRegistry: the one tag → type map (before the kinds that register tags: the target calibrations)
include("base/device.jl")   # default_device — the family's one KA backend resolver (CUDA ext registers)
include("base/duals.jl")    # ForwardDiff value helpers: primal_value (every layer), _outer_value / _with_value (one layer)
include("base/fused_products.jl")   # _fma_dot, _fma_mul, _fma_tmul: product-sums as explicit fma chains (one rounding order in every compiled copy)
include("base/svd_workspace.jl")  # SvdWorkspace + svd_nullvec! (used by solvers + RVG)
include("base/propagate.jl")     # propagate(J, Σ) = J * Σ * J' with specializations
include("base/observation_noise.jl")  # exact, pair_covariance, noise_columns: the observation-noise rule
include("base/sampson.jl")       # the Sampson residual (geometry) and `whiten` (noise): two layers over constraint_with_jacobians
include("base/manifold.jl")      # the Manifold CONTRACT (retraction + covariance transport); instances in geometry/manifolds/
# FileCache moved to VisualGeometryToolkitFeatures

# Robust estimation core: losses, the shared RANSAC/LO interfaces, the generic
# block-coordinate-descent loop, the chart-rows contract and the chart LM (NLLSsolver).
# NOTE: No dependencies on other VisualGeometryToolkitCore modules.
# The RANSAC engine and the model problems live in VisualGeometryToolkitEstimation.jl.
include("robust/losses.jl")       # unified robust-loss family + GR-lift facet (LOSSES.md)
include("robust/width_axes.jl")   # WidthAxis tags + to_native(::LossWidth) (uses TLSShape, decision_width)
include("robust/estimation.jl")   # shared RANSAC/LO interface hierarchy (types + contracts only)
include("robust/block_coordinate_descent.jl") # generic loop (BlockCoordinateDescent + extension verbs; hoisted from RVG)
include("robust/rows.jl")         # the chart-rows contract + RowsWorkspace + task_buffers
include("robust/lm_core.jl")      # the chart LM: NLLSsolver on the row protocol (_ManifoldLmWorkspace)
# The contracts the RANSAC framework composes through (K+): the constraint-problem
# protocol, the robust-statistics toolkit (scale, the Student-t + uniform mixture,
# the posterior-weight state), the scoring contract with the baseline scorers,
# and the local-optimization contract.
include("robust/problem.jl")          # AbstractConstraintProblem + data_size/codimension/mahalanobis_distances!/refine!
include("robust/scale.jl")            # IGPrior, ScaleMAP, a partition's Student-t, partition_rss, weighted_rss
include("robust/mixture.jl")          # StudentTMixture, the E-step, the ν update, GauInlier/decision_boundary
include("robust/posterior.jl")        # PosteriorWeightState, the nuisance policies
include("robust/normalizer.jl")       # truncated_log_normalizer
include("robust/scoring_contract.jl") # score!/inlier_count/consensus_order, ScoreBuffers, score_model!
include("robust/baseline_scorers.jl") # RansacScoring, MsacScoring + their contract glue
include("robust/partition_sweep.jl")  # label priors, FixedHalfwidth, ScoringWorkspace, partition_score, ig_sweep_kernel!, sweep! (needs scale.jl, the KA imports of base/device.jl)
include("robust/student_t_uniform_scoring.jl") # StudentTUniformScoring + its scoring contract; SCORING_TAGS (needs baseline_scorers.jl, partition_sweep.jl)
include("robust/weights.jl")           # WeightKind traits, weight_kind, inlier_mask(result) (needs fit_result.jl and the scorer types)
include("robust/lo_contract.jl")      # lo_workspace/locally_optimize!/lo_estimate, loss_at
include("robust/strategies.jl")       # Irls{K}, Triggs{K}, LOSS_TAGS, the strategy registry machinery, STRATEGY_TAGS (needs lo_contract.jl, the loss shapes, TagRegistry)
include("robust/refine.jl")           # the LevenbergMarquardt refine: the chart contract, _chart_refit/_triggs_refit, RefineMetadata, AbstractFitMetadata, bundle_loss (needs strategies.jl, lm_core.jl, problem.jl)

# Geometry Transforms (partial - matrices and rigid transforms only)
# NOTE: coord_maps, region_maps, homography_map come AFTER Primitives
include("geometry/transforms/matrices.jl")      # HomographyMat (dense algebra) + AbstractMatrixMap
include("geometry/transforms/euclidean_map.jl") # EuclideanMap (rigid transforms for camera poses)
include("geometry/transforms/similarity_map.jl") # SimilarityMap (x ↦ s·R·x + t); uses EuclideanMap's rotation checks
include("geometry/transforms/rotation_map.jl")  # RotationMap: a frame-tagged rotation about the origin, no translation (an OrientedCamera's pose)
include("geometry/transforms/lie.jl")           # SO(3)/SE(3) exp/log + left Jacobian (AD-safe exp side)
include("geometry/transforms/rotation_fits.jl") # Kabsch/Wahba, chordal mean, SO(3) projection

# Primitives submodule - geometric primitives (Ellipse, Circle, Disc, etc.)
# NOTE: Uses HomEllipseMat/HomCircleMat from base/types.jl
include("geometry/primitives/primitives.jl")
using .Primitives  # Import all exported symbols into parent namespace
using .Primitives: rect_corners, _rect_edge_samples, _snap_outward   # the one corner order and per-edge rect walk (primitives/rectangles.jl)
using .Primitives: is_positive_definite   # public here (feature_frames.jl)
using .Primitives: iou_below   # public here (operators.jl): a proven IoU < t
using .Primitives: frame_dof, _point_frame_hint   # the FeatureFrame interface (feature_frames.jl): public, and the absent verbs' hint
using .Primitives: signed_area   # public here (operators.jl): the shoelace area of a closed ring of points

# Geometry Transforms (remaining - these use Ellipse from Primitives)
include("geometry/transforms/conversions.jl")      # Coordinate system conversions
include("geometry/transforms/ct_contravariant.jl") # CT types callable on Circle, Ellipse, Line2D
include("geometry/transforms/coord_maps.jl")       # Coordinate mappings (Circle→Ellipse)
include("geometry/transforms/region_maps.jl")      # Canonical and log-polar maps
include("geometry/transforms/homography_map.jl")  # HomographyMap (point/line/conic transforms)
include("geometry/transforms/propagate_framed.jl") # checked frame-labeled propagate over framed maps (0.9)
include("geometry/transforms/bounded_map.jl")     # BoundedMap (output extent decorator)

# PerspectiveMap (from CoordinateTransformations) is NOT invertible - dimension reduction

include("geometry/solvers/solvers.jl")                     # Forward declarations for PoseLib-only solvers
include("geometry/solvers/p3p_native.jl")                  # Native P3P (PoseLib p3p.cc port, NativeSolver backend)
include("geometry/solvers/essential_5pt_native.jl")        # Native 5-pt essential (PoseLib relpose_5pt.cc port)
include("geometry/solvers/homography_solvers.jl")         # Homography solvers (public API)
include("geometry/solvers/fundmat.jl")                     # F-matrix solvers (public API)
include("geometry/solvers/total_least_squares.jl")             # the total-least-squares line kernel (Line2D, Uncertain) under TotalLeastSquares
include("geometry/solvers/point_from_lines.jl")             # the least-squares point nearest to N lines, the kernel under NearestPoint
include("geometry/solvers/algebraic_ellipse.jl")             # the ellipse-specific algebraic fit, the kernel under DirectEllipse; the log-shape chart
include("geometry/radial_models.jl")                # AbstractRadialModel — the plane→pencil family (see the header for the layering)
include("geometry/solvers/homography_5pt_radial.jl")       # 5-pt one-sided radial homography (HomLib Wadenbäck 3DV'26 port)
include("geometry/forms.jl")                       # slot-labeled epipolar forms (EpipolarForm + actions)
# The concrete model manifolds, one family per file (the contract is base/manifold.jl).
include("geometry/manifolds/subset.jl")      # SubsetManifold — restrict(): free/fixed as a manifold operation (contract-generic; BEFORE the instances, which extend it)
include("geometry/manifolds/essential.jl")   # EssentialManifold5/6 — the production lift + eval charts
include("geometry/manifolds/fundmat.jl")     # FundMatManifold7 — Bartoli–Sturm orthonormal representation
include("geometry/manifolds/homography.jl")  # HomographyManifold8 + the sl(3) basis
include("geometry/manifolds/rigid.jl")       # RigidManifold6 — the rigid-pose retraction (needs EuclideanMap; extends SubsetManifold)
include("geometry/manifolds/sphere.jl")      # SphereManifold — S^{N−1}, the chart of a model known up to scale (RadialCamera's rows)
include("geometry/manifolds/product.jl")     # EuclideanManifold, ProductManifold — a model of independent parts (sl(3) ⊕ k)
include("geometry/manifolds/line.jl")        # Line2DManifold — a 2D line's normal angle and offset
include("geometry/manifolds/circle.jl")      # CircleManifold — a 2D circle's centre and log radius; the point-on-circle constraint
include("geometry/manifolds/ellipse.jl")     # EllipseManifold — a 2D ellipse's centre and log shape; the point-on-ellipse constraint
include("geometry/manifolds/covariance.jl")  # implicit-function solver covariance in the manifold coordinates
include("geometry/confidence_regions.jl")          # image-domain confidence regions (confidence ellipses, epipolar bands)
include("geometry/model_validity.jl")              # test_sample/test_model/test_consensus per model class
include("geometry/solvers/solver_layer.jl")                # CorrespondenceNormalization + the MinimalSolver protocol + registry (#21)
include("geometry/solvers/circle_3pt.jl")                  # Circle3pt: the circle through three points
include("geometry/solvers/ellipse_5pt.jl")                 # Ellipse5pt: the ellipse through five points
include("geometry/solvers/closed_forms.jl")   # the closed-form algorithms (DLT, Kabsch, ChordalMean, SpectralAveraging, TotalLeastSquares, DirectEllipse, NearestPoint, Triangulation) over the kernels above

# Core warping API - builders returning BoundedMap with image-side conventions baked in
include("geometry/transforms/warp.jl")
# The same bilinear tap at scattered points (image_sample!). Uses warp.jl's _bilinear_sample.
include("geometry/transforms/image_sample.jl")
# Pointwise maps over arrays (one broadcast driver; the host threading policy).
include("geometry/transforms/pointwise.jl")
# Iterative Cox–de Boor B-spline kernels (0.14; hoisted from
# RayTracedCalibration). Uses the KernelAbstractions imports of warp.jl;
# rrules attach in the ChainRulesCore extension.
include("numerics/bspline.jl")
include("numerics/bspline_energy.jl")   # the bending energy and the natural boundary condition of a B-spline (BSplineKit)
include("numerics/penalized_least_squares.jl")   # the stack's one penalized least squares: m̄, the weight's unit, row stencils, CGLS
include("numerics/special.jl")    # device-safe lgamma/digamma/trigamma (adaptation kernels)
include("numerics/quadrature.jl") # Gauss–Hermite (probabilists') and Hammersley points
include("numerics/small_lu.jl")   # in-register partial-pivot LU for fixed-size systems
include("numerics/ka_reduce.jl")  # KernelAbstractions workgroup tree reduction
include("numerics/thin_plate_spline.jl")   # thin-plate spline: host-side solver, isbits allocation-free evaluator
include("numerics/minimize.jl")   # the one grid-and-Brent 1-D minimizer
include("geometry/primitives/surfaces.jl")   # the surface protocol and Quad (MappedSurface: geometry/cameras/mapped_surface.jl)
include("base/raster.jl")         # array plotting without Makie (masks, debug frames)
include("geometry/primitives/bbox.jl")   # shape → SpatialIndexing.Rect (needs frames + dilate)
# Allocation-free R-tree queries (intersection, nearest neighbour) and the
# in-place bulk load, on SpatialIndexing's trees. Not `using`'d: reached as `VisualGeometryToolkitCore.SpatialQueries`.
include("geometry/spatial_queries.jl")

# Cameras submodule - camera models, sensors, projection
include("geometry/cameras/cameras.jl")
using .Cameras  # Import all exported symbols into parent namespace
# Internal camera helper (hoisted from VisualGeometryToolkitEstimation p3p.jl): the PnP
# lift's frozen pixel whitening. RVG imports it by name and adds the
# problem-level method.
import .Cameras: pnp_pixel_whitening

# The sensor image (moved from VisualGeometryToolkitFeatures, 0.9.2): after Cameras, whose
# `pixel_center` is the one index → COLMAP conversion the photosite offsets read.
include("raw/raw_mosaic.jl")   # RawMosaic, the one phase rule, BayerCellFrame, channelview(::RawMosaic)/photositeview, bayer_plane_map(m, k)
include("raw/sensor_model.jl") # the sensor model: its components, SensorCharacterization, SensorModel, sensor_model, content_digest (before LinearRaw, which reads a model)
include("raw/sensor_estimators.jl") # PhotonTransfer, MasterDark, defect_onsets: a characterisation's components from frames (offline)
include("raw/linear_raw.jl")   # LinearRaw: the one linearisation over the mosaic's photosites in one KA kernel; the cell images' maps

# Synthetic data generation — depends on fundmat.jl, homography_solvers.jl
include("synthetic/synthetic.jl")

# The benchmark pool record (PoolPair) and the raw-pair interface (StereoRawPair).
# NOTE: AFTER Cameras (FramedAffine, similarity_scale, StereoRig) and the solver
# layer (CorrespondenceNormalization, DiagonalNormalization). Not `using`'d here: its
# accessor names (num_points, gt_pose, …) stay out of every `using VisualGeometryToolkitCore`.
include("pools/pools.jl")
include("robust/pool_grid_kernels.jl") # the exact selection kernels of a residual-quality family (KernelAbstractions, every backend)
include("robust/pool_selection.jl")   # best_pool_model!, select_on_grid! over a pool record (needs Pools)

# Visualization stubs for GLMakie extension (LSP indexing support)
include("visualization_stubs.jl")

# The stack's naming checker: its result type and entry points (the linter is
# the Test extension, ext/VisualGeometryToolkitCoreTestExt).
include("quality/naming.jl")
include("quality/raw_decoding.jl")   # check_raw_decoding: the one RAW path (entry point; the scan is the Test extension)
include("quality/duplication.jl")    # check_duplication: one implementation per concept (entry point; the scan is the Test extension)
include("quality/splat.jl")          # check_splat: no splat of a data-length collection (entry point; the scan is the Test extension)
include("quality/test_helpers.jl")   # the rows checks, the quality gates (entry points)
include("quality/contract_helpers.jl")   # the contract conformance helpers (entry points)
# The stack's quality contracts: the tag registry's scans (the registry itself
# is included with the base layer, before the kinds that register tags); the
# package boundaries (dependency allow-list, private names, CONTRACT_GENERICS —
# last, as it lists functions from every section above).

"""
    SCALE_INTERFACE_TAGS

The scale-interface labels as TOML tags (a `TagRegistry` of
[`ScaleInterface`](@ref) values' types): `"consensus_anchored"`,
`"fixed_scale"`, `"follows_scorer"`, `"self_scaling"`, `"no_scale"`,
`"unspecified_scale"` — `snake_case` of the type's name. `"fixed"` and
`"partition_anchored"` are retired. A config that names an interface (an
ablation's delivered interface) reads it here.
"""
const SCALE_INTERFACE_TAGS = TagRegistry(:scale_interface, "",
    "consensus_anchored" => ConsensusAnchored, "fixed_scale" => FixedScale, "follows_scorer" => FollowsScorer,
    "self_scaling" => SelfScaling, "no_scale" => NoScale, "unspecified_scale" => UnspecifiedScale;
    retired = ("fixed" => "fixed_scale", "partition_anchored" => "consensus_anchored"),
    paths = [r"^(.*\.)?scale_interface$"])
include("quality/stack_contracts.jl")
include("quality/agent_docs.jl")
include("quality/conventions.jl")
include("quality/sync_manifest.jl")   # sync_manifest, install_githooks: the git hooks' Julia side (dependency-free; the hooks include it by path)
include("quality/stack_ci.jl")        # stack_ci and its parts: the CI every stack workspace calls (loadable by path: standard libraries only)
include("quality/gpu_tier.jl")        # gpu_tier, gpu_problem, require_gpu: the one GPU test-tier decision (hoisted from RadiometricCamera)

# The precompile workload: the camera models' native code, cached in the package image
using PrecompileTools: @setup_workload, @compile_workload
public MOVED_NAMES   # the names that moved to another package, refused here by name (the duplication check reads it)
include("retired.jl")   # the names that moved to VisualRadiometryToolkitCore (0.12.0), each refused by name
include("precompile.jl")

# The FeatureFrame interface's absent verbs (a PointFrame has no scale or shape): a pointed MethodError hint.
function __init__()
    Base.Experimental.register_error_hint(_point_frame_hint, MethodError)
    return nothing
end

end # module VisualGeometryToolkitCore
