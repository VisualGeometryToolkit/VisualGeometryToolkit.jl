# =============================================================================
# Third-party calibration exports — OpenCV (read and written) and MATLAB (load-only)
# =============================================================================
#
# A capture's baselines arrive as `calibration_opencv_<model>.json` and
# `calibration_matlab_<model>.json`: the exporter's intrinsics and distortion in
# its own vocabulary, one reprojection statistic, and one `{rvec, tvec}` target
# pose per image (`null` where its solver gave up). Two things a third-party
# file does not declare are the reader's arguments — statements about the FILE,
# never guesses and never labels on in-memory data:
#
#   file_frame    the pixel frame of `cx, cy`. OpenCV's is `PixelFrame{:opencv}`
#                 (top-left pixel centre at (0, 0)), MATLAB's documented one
#                 `PixelFrame{:julia}` (centre at (1, 1)) — the defaults, by the
#                 user's rule; a fitted principal point cannot tell the two
#                 apart (the fits of one capture differ by under a pixel).
#   file_unit     the length unit of `tvec`: the pattern's world unit, which
#                 OpenCV and MATLAB both inherit from whoever typed the object
#                 points. In one capture the OpenCV export is in metres and the
#                 MATLAB export in millimetres — a factor of a thousand that
#                 looks plausible either way in a hand-eye.
#
# The OpenCV shape as THIS package writes it (`save_opencv_calibration`) does
# declare both, as does a third-party `tvec_unit`, and the reader holds the
# caller to them: the caller still states them, a file that declares something else is
# refused — as `load(ColmapModel, dir; contract)` refuses a contract its
# `vgio_units.json` sidecar contradicts — and a file that declares nothing (a
# third-party export) is read exactly as the caller says.
#
# Everything returned is in the stack's conventions: the camera in the COLMAP
# pixel frame, the poses `target → camera` with lengths in metres. The lens formulas
# agree on both sides — an OpenCV file's coefficients are OpenCV's distortion
# vector (`opencv_lens`, conventions.jl); MATLAB's radial/tangential model is
# OpenCV's polynomial term for term, so `opencv_lens([r1, r2, t1, t2, r3])` IS
# the MATLAB camera; MATLAB's fisheye is Scaramuzza's polynomial lift, VGC's
# `Scaramuzza` once its focal (`a0`), stretch matrix and distortion centre are
# moved into `K`.

"""
    ExternalCalibration{C <: CameraModel}

One third-party calibration file as read by [`load_opencv_calibration`](@ref)
or [`load_matlab_calibration`](@ref): `source` (`:opencv` or `:matlab`),
`camera` (a VGC `CameraModel`, in the canonical frame by construction),
`poses` (one VGC `EuclideanMap` labeled `TargetFrame{target} → CameraFrame`,
its translation lengths in metres, per image; `nothing` where the file has `null`), the file's `reprojection_error` in pixels together with the
statistic it is (`error_statistic`: `:rms` for OpenCV, `:mean` for MATLAB),
`path`, and `images`: the image name of every pose when the file names them —
this package's writer does — or `nothing` for a third-party export, whose
positional join with the images is then the caller's.

A FOREIGN-FORMAT ADAPTER — the in-memory image of a third-party file, which
VGIo reads and does not own — so it keeps its own type; everything it holds
is a VGC value.
"""
struct ExternalCalibration{C <: CameraModel}
    source::Symbol
    camera::C
    poses::Vector{Union{Nothing, EuclideanMap{3}}}
    reprojection_error::Float64
    error_statistic::Symbol
    path::String
    images::Union{Nothing, Vector{String}}
end

# A calibration whose file names no images (every third-party export).
ExternalCalibration(source, camera, poses, reprojection_error, error_statistic, path) =
    ExternalCalibration(source, camera, poses, reprojection_error, error_statistic, path, nothing)

const _CAMERA_OPTICAL = frame_name(CameraFrame)          # "camera"

# A required key: Core's `required_key`, the file named as the export it must be.
_need(d, key::Symbol, path, what) = VgtkCore.required_key(d, key, "$(path) (a $(what) calibration export)")

# fx, fy, cx, cy → a camera in the COLMAP pixel frame, through `CameraModel`'s own
# origin shift (the one place the half pixel is applied).
function _external_camera(d, lens, pixel_frame::Symbol, path, what)
    fx = Float64(_need(d, :fx, path, what)::Real)
    fy = Float64(_need(d, :fy, path, what)::Real)
    cx = Float64(_need(d, :cx, path, what)::Real)
    cy = Float64(_need(d, :cy, path, what)::Real)
    K = CameraCalibrationMat(SMatrix{3, 3, Float64}(fx, 0, 0, 0, fy, 0, cx, cy, 1))
    return CameraModel(K; lens, pixel_frame)
end

# `{rvec, tvec}` per image → `target → camera`, lengths in metres (`tvec`
# read in `unit` through `read_length`'s shift; a non-finite one refused by
# name); a `null`
# stays `nothing` so the caller's positional join over the images holds.
# `twist` re-expresses the poses in a camera frame rotated about the optical
# axis (the MATLAB fisheye's stretch matrix, below); the identity otherwise.
function _external_poses(
        entries, unit::Units, target::AbstractString, path;
        twist::RotMatrix{3, Float64} = one(RotMatrix{3, Float64}),
    )
    dimension(unit) == dimension(m) || throw(
        ArgumentError("$(path): `unit` must be the length unit of `tvec` (mm, m, …), got $(unit)")
    )
    return Union{Nothing, EuclideanMap{3}}[
        p === nothing ? nothing : _external_pose(p, unit, target, twist, path, i) for (i, p) in enumerate(entries)
    ]
end
function _external_pose(p, unit::Units, target::AbstractString, twist::RotMatrix{3, Float64}, path, i)
    r = SVector{3, Float64}(Float64.(collect(p.rvec)))
    t = SVector{3, Float64}([_read_power(x::Real, unit, 1) for x in p.tvec])   # plain metres
    (all(isfinite, r) && all(isfinite, t)) ||
        throw(ArgumentError("$(path): poses[$(i)]: `rvec` and `tvec` must be finite numbers"))
    # OpenCV's rvec is a Rodrigues (rotation-vector) parameterization, which is
    # `Rotations.RotationVec` exactly; MATLAB's export uses the same vector.
    R = RotMatrix{3, Float64}(RotationVec(r[1], r[2], r[3]))
    return relabel(TargetFrame{Symbol(target)}, CameraFrame, EuclideanMap(twist * R, map(_meter_quantity, twist * t)))
end

# S = U·Q — an RQ factorization of a 2×2 stretch matrix: `U` upper triangular
# with a positive diagonal, `Q` the rotation by `φ` (returned). Closed form:
# the second row of U·Q is u₂₂·(sin φ, cos φ).
function _rq2(S::SMatrix{2, 2, Float64, 4})
    φ = atan(S[2, 1], S[2, 2])
    c, s = cos(φ), sin(φ)
    u11 = S[1, 1] * c - S[1, 2] * s
    u12 = S[1, 1] * s + S[1, 2] * c
    u22 = hypot(S[2, 1], S[2, 2])
    u11 > 0 || throw(ArgumentError("stretch matrix $(S) is not a positive stretch of the sensor plane"))
    return SMatrix{2, 2, Float64, 4}(u11, 0.0, u12, u22), φ
end

"""
    save_opencv_calibration([to_frame = PixelFrame{:opencv},] path, camera, poses; rms, to_unit, images)
    save_opencv_calibration([to_frame = PixelFrame{:opencv},] path, cal::ExternalCalibration; to_unit, images = cal.images)

Write an OpenCV-shaped calibration export — THE INVERSE of
[`load_opencv_calibration`](@ref), and the only writer for that shape, so the
two cannot drift (its camera fields are [`save_opencv_camera`](@ref)'s, written
by the same code): `fx, fy, cx, cy`, the twelve distortion coefficients by name
(`k1`–`k6`, `p1`, `p2`, `s1`–`s4`, each written even when zero, which is what
makes a default, rational or thin-prism fit one file shape), `rms` in pixels,
one `{rvec, tvec}` per image — `null` for an image with no pose — and
`images`, the name of each pose's image, REQUIRED: a positional join with an
image list kept elsewhere is exactly the out-of-band knowledge a file must
not need.

The shape is a THIRD-PARTY one, so its conventions are its consumer's, and the
two arguments are CONVERSION TARGETS applied to data whose own conventions its
types fix — the camera's K is canonical by VGC's construction, the poses'
translations are lengths — never labels for it:

  `to_frame`  the pixel frame `cx, cy` are written in; OpenCV's own,
              `PixelFrame{:opencv}`, by default. A type, it leads.
  `to_unit`   the length unit `tvec` is written in ([`write_length`](@ref):
              a pose 1.39719 m from the target is `tvec` 1.39719 in `m`,
              1397.19 in `mm`). A plain translation is an `ArgumentError`.

Both are also written into the file, under `pixel_frame` and `unit`, and the
reader refuses a caller who states different ones.

`camera` must carry a lens OpenCV's distortion model computes
([`opencv_coefficients`](@ref)); the file names the coefficients of the
shortest OpenCV vector holding it. A `K` with nonzero skew is refused: the
shape has no field for it.
"""
save_opencv_calibration(path::AbstractString, args...; kwargs...) =
    save_opencv_calibration(PixelFrame{:opencv}, path, args...; kwargs...)

function save_opencv_calibration(
        to_frame::Type{<:PixelFrame}, path::AbstractString, camera::CameraModel, poses::AbstractVector;
        rms::Real, to_unit::Units, images::AbstractVector{<:AbstractString},
    )
    unit = to_unit
    dimension(unit) == dimension(m) || throw(
        ArgumentError("save_opencv_calibration: `to_unit` must be a length (mm, m, …), got $(unit)")
    )
    (length(images) == length(poses) && all(!isempty, images)) || throw(
        ArgumentError(
            "save_opencv_calibration: `images` names the image of every pose — $(length(poses)) poses, " *
                "$(length(images)) names$(any(isempty, images) ? ", some empty" : "")"
        )
    )
    record = (
        rms = Float64(rms),
        poses = [p === nothing ? nothing : _opencv_pose(p, unit) for p in poses],
        images = String.(images),
    )
    _write_json(path, _opencv_body(to_frame, camera; record, declared = (unit = string(unit),)))
    return path
end

function save_opencv_calibration(
        to_frame::Type{<:PixelFrame}, path::AbstractString, cal::ExternalCalibration;
        to_unit::Units, images = cal.images,
    )
    images === nothing && throw(
        ArgumentError("save_opencv_calibration: $(cal.path) names no images — supply `images`, the image of every pose")
    )
    return save_opencv_calibration(to_frame, path, cal.camera, cal.poses; rms = cal.reprojection_error, to_unit, images)
end

"""
    save_opencv_camera([to_frame = PixelFrame{:opencv},] path, camera::CameraModel) -> path

Write a camera alone in the OpenCV shape: `fx, fy, cx, cy`, the distortion
coefficients by name, and `pixel_frame` — the camera fields of
[`save_opencv_calibration`](@ref)'s file, written by the same code, with no
`rms`, `poses`, `images` or `unit`: a camera that was not fitted to images here
has no honest value for any of them. [`load_opencv_camera`](@ref) is the
inverse.

`to_frame` is the pixel frame `cx, cy` are written in, OpenCV's own by default,
and is declared in the file under `pixel_frame`. The same cameras are refused as
by [`opencv_parameters`](@ref): a skewed `K`, or a lens OpenCV's distortion
model does not compute. The shape has no image size, so a `BoundedCamera`'s
extent is not written; give it the camera's model.
"""
save_opencv_camera(path::AbstractString, camera::CameraModel) = save_opencv_camera(PixelFrame{:opencv}, path, camera)
function save_opencv_camera(to_frame::Type{<:PixelFrame}, path::AbstractString, camera::CameraModel)
    _write_json(path, _opencv_body(to_frame, camera))
    return path
end

# The OpenCV shape, in the one key order every file of it is written in: the
# camera's `fx, fy, cx, cy`; a calibration's `record` (`rms`, `poses`,
# `images`); the distortion coefficients by name (the shortest OpenCV vector
# holding the lens); a calibration's `declared` unit; the pixel frame of
# `cx, cy`. The camera part is `opencv_parameters`' (the one skew and lens
# refusal, the one pixel-frame change of a K), so a camera-only file and a
# calibration hold the same camera fields by construction.
function _opencv_body(to_frame::Type{<:PixelFrame}, camera::CameraModel; record::NamedTuple = (;), declared::NamedTuple = (;))
    (; K, dist) = opencv_parameters(to_frame, camera)
    return (
        fx = Float64(K[1, 1]), fy = Float64(K[2, 2]), cx = Float64(K[1, 3]), cy = Float64(K[2, 3]),
        record...,
        NamedTuple{_OPENCV_KEYS[1:length(dist)]}(Tuple(dist))...,
        declared...,
        pixel_frame = String(pixel_origin(to_frame)),
    )
end

# The unit's NAME, for the file, is FlexUnits' printing `string(u)`: a
# registered unit's symbol, the word a consumer hands back to the reader; a
# unit the registry has no symbol for still prints as FlexUnits shows it,
# something a human can read, rather than refusing the export.

# The caller's `unit` and `pixel_frame` against what the file DECLARES, where
# it declares them (`save_opencv_calibration` writes both; third-party exports
# write neither). Compared by the name the writer spells them with, so a file
# this package wrote agrees with exactly the caller that would write it again.
# `unit` is `nothing` for a camera alone (`load_opencv_camera`), whose file has no
# lengths and so no unit key to check (it would be an unknown key there).
function _check_declared(d, unit::Union{Nothing, Units}, pixel_frame::Symbol, path)
    # `unit` is this package's writer's key; `tvec_unit` a third-party exporter's
    (haskey(d, :pixel_frame) && haskey(d, _LEGACY_FRAME_KEY)) && throw(
        ArgumentError("$(path): the file declares its pixel frame twice, under `pixel_frame` and the legacy `$(_LEGACY_FRAME_KEY)`")
    )
    units = unit === nothing ? () : ((:unit, string(unit)), (:tvec_unit, string(unit)))
    for (key, expected) in (units..., (:pixel_frame, String(pixel_frame)), (_LEGACY_FRAME_KEY, String(pixel_frame)))
        haskey(d, key) || continue
        declared = d[key]
        declared isa AbstractString || throw(
            ArgumentError("$(path): `$(key)` must be a name, got $(repr(declared))")
        )
        declared == expected || throw(
            ArgumentError(
                "$(path): the file declares `$(key)` = $(repr(String(declared))) but the caller " *
                    "expects $(repr(expected)) — refusing to read it in the caller's convention"
            )
        )
    end
    return nothing
end

# The legacy key declaring the pixel frame `cx, cy` are in, which files written before
# 0.9 hold instead of `pixel_frame`: read (never both), never written, the files on
# disk never rewritten.
const _LEGACY_FRAME_KEY = Symbol("image_origin")

# OpenCV's distortion vector, entry by entry, as this shape names it.
const _OPENCV_KEYS = (:k1, :k2, :p1, :p2, :k3, :k4, :k5, :k6, :s1, :s2, :s3, :s4, :tilt_x, :tilt_y)
# A camera's keys (`save_opencv_camera`'s file), and a calibration's: the camera's and its record's.
const _OPENCV_CAMERA_KEYS = (:fx, :fy, :cx, :cy, :pixel_frame, _LEGACY_FRAME_KEY, _OPENCV_KEYS...)
const _OPENCV_FILE_KEYS = (_OPENCV_CAMERA_KEYS..., :rms, :poses, :images, :unit, :tvec_unit)

# The camera a file states, in the COLMAP pixel frame: its declarations held to
# the caller's, every key one of `allowed`, the distortion vector by name. The
# one camera read of both OpenCV readers.
function _opencv_file_camera(d, unit::Union{Nothing, Units}, pixel_frame::Symbol, path, what, allowed)
    _check_declared(d, unit, pixel_frame, path)
    lens = opencv_lens(_opencv_file_vector(d, path, what, allowed))
    return _external_camera(d, lens, pixel_frame, path, what)
end

# The distortion vector a file states: the shortest OpenCV vector holding every
# coefficient the file names (k1, k2, p1, p2 required), the others zero.
function _opencv_file_vector(d, path, what, allowed)
    for k in keys(d)
        Symbol(k) in allowed || throw(
            ArgumentError("$(path): unknown key `$(k)` in an $(what) calibration — refusing to read the camera without it")
        )
    end
    for k in (:k1, :k2, :p1, :p2)
        _need(d, k, path, what)
    end
    named(ks) = any(k -> haskey(d, k), ks)
    n = named((:tilt_x, :tilt_y)) ? 14 : named((:s1, :s2, :s3, :s4)) ? 12 : named((:k4, :k5, :k6)) ? 8 : haskey(d, :k3) ? 5 : 4
    return Float64[haskey(d, k) ? Float64(d[k]::Real) : 0.0 for k in _OPENCV_KEYS[1:n]]
end

# A pose the reader will read back: OpenCV's Rodrigues vector and a
# translation in the file's unit. `_external_pose` is the inverse.
function _opencv_pose(p::EuclideanMap, unit::Units)
    r = RotationVec(RotMatrix{3, Float64}(p.R))
    tvec = _lengths_json(p.t, unit, "save_opencv_calibration: a pose's translation")
    all(isfinite, tvec) || throw(ArgumentError("save_opencv_calibration: a pose's `tvec` is not finite"))
    return (rvec = [r.sx, r.sy, r.sz], tvec = tvec)
end

"""
    load_opencv_calibration([file_frame = PixelFrame{:opencv},] path; file_unit, target = "calibration_target")
        -> ExternalCalibration

Read an OpenCV calibration export: `fx, fy, cx, cy`; the distortion vector by
name — `k1`, `k2`, `p1`, `p2` required, `k3`–`k6`, `s1`–`s4` and the tilt
`tilt_x`, `tilt_y` (OpenCV's τx, τy) as the file names them — read as the lens computing OpenCV's
model for the shortest distortion vector holding every named coefficient
(VisualGeometryToolkitCore's `opencv_lens`, re-exported here), the unnamed ones zero; an unknown key is refused,
never ignored (a dropped tilt would be a different camera); `rms`
in pixels; `poses`, one `{rvec, tvec}` per image (`null` allowed); and
`images`, the name of each pose's image, when the file names them (this
package's writer does; a third-party export does not, and its join with the
images is positional and the caller's).

The two arguments are statements about the FILE — what a third-party export
does not declare — never labels on data: `file_unit` is the length unit of
`tvec` (the object points' unit, `m` or `mm`), and `file_frame` the pixel
frame of `cx, cy`, OpenCV's own `PixelFrame{:opencv}` by default (a type, it
leads). The camera returned is in VGC's canonical frame by construction and
the poses' translations lengths (metres), so nothing downstream restates either. `target`
names the pattern in the pose records (`target → camera`).

Most third-party exports declare neither and are read as stated; some declare
`tvec_unit`. A file written by [`save_opencv_calibration`](@ref) declares both
(`unit`, `pixel_frame`; a file written before 0.9 declares its pixel frame
under the legacy key of earlier releases, read the same way, never both), and a declaration that differs from the caller's is
an `ArgumentError`, never a silent rescale: a metre file read as millimetres
puts every target a thousand times too near.
"""
load_opencv_calibration(path::AbstractString; kwargs...) = load_opencv_calibration(PixelFrame{:opencv}, path; kwargs...)

function load_opencv_calibration(
        file_frame::Type{<:PixelFrame}, path::AbstractString; file_unit::Units,
        target::AbstractString = "calibration_target",
    )
    unit, pixel_frame = file_unit, pixel_origin(file_frame)
    d = _read_json(path)::AbstractDict   # a JSON object
    what = "OpenCV"
    camera = _opencv_file_camera(d, unit, pixel_frame, path, what, _OPENCV_FILE_KEYS)
    poses = _external_poses(_need(d, :poses, path, what)::Vector{Any}, unit, target, path)
    images = haskey(d, :images) ? String[n::String for n in d.images::Vector{Any}] : nothing
    (images === nothing || length(images) == length(poses)) || throw(
        ArgumentError("$(path): $(length(images)) image names for $(length(poses)) poses")
    )
    return ExternalCalibration(
        :opencv, camera, poses, Float64(_need(d, :rms, path, what)::Real), :rms, String(path), images
    )
end

"""
    load_opencv_camera([file_frame = PixelFrame{:opencv},] path) -> CameraModel

Read a camera alone in the OpenCV shape — the file [`save_opencv_camera`](@ref)
writes: `fx, fy, cx, cy` and the distortion coefficients by name, read exactly
as [`load_opencv_calibration`](@ref) reads them (the same code), into a camera
in VGC's canonical frame. `file_frame` is the pixel frame of `cx, cy`, OpenCV's
own by default; a file that declares another (`pixel_frame`) is refused. Any
key outside the camera's is refused, a calibration's `rms`, `poses`, `images`
and `unit` included: a calibration is read by `load_opencv_calibration`, whose
camera is then `cal.camera`.
"""
load_opencv_camera(path::AbstractString) = load_opencv_camera(PixelFrame{:opencv}, path)
function load_opencv_camera(file_frame::Type{<:PixelFrame}, path::AbstractString)
    d = _read_json(path)::AbstractDict   # a JSON object
    return _opencv_file_camera(d, nothing, pixel_origin(file_frame), path, "OpenCV camera", _OPENCV_CAMERA_KEYS)
end

"""
    load_matlab_calibration([file_frame = PixelFrame{:julia},] path; file_unit, target = "calibration_target")
        -> ExternalCalibration

Read a MATLAB Computer Vision Toolbox calibration export. The
radial/tangential files (`fx, fy, cx, cy, r1, r2, r3, t1, t2`) state OpenCV's
polynomial term for term, so the camera is OpenCV's five-coefficient model,
`opencv_lens([r1, r2, t1, t2, r3])`. The fisheye file
(`mapping_coeffs, distortion_center, stretch_matrix`, MATLAB's
`fisheyeIntrinsics`) is Scaramuzza's model: the sensor-plane point `(u′, v′)`
reaches the image as `stretch_matrix · (u′, v′) + distortion_center` and
back-projects to the ray `(u′, v′, a0 + a2·ρ² + a3·ρ³ + a4·ρ⁴)` in the
sensor-plane pixel radius `ρ`, so `a0` is the focal length, the stretch and
the centre are `K`, and the polynomial normalized by `a0` is VGC's
`Scaramuzza` (`aᵢ ↦ aᵢ·a0^(i−1)`). `K` must be upper triangular and the
stretch matrix is not: its RQ factorization `S = U·Q` puts `a0·U` in `K` and
`Q`, a rotation of the sensor plane, into the camera frame — a rotation about
the optical axis (a fraction of a degree on this capture) that every returned
pose carries, so the camera and its poses stay one consistent model. That
rotation is part of the difference between this camera's frame and an OpenCV
fit's, and shows in a mount compared across the two. `mean_error` is the file's
statistic — a MEAN reprojection error, not an rms (`error_statistic == :mean`).

`file_frame` is the pixel frame of the file's centre and principal point:
MATLAB's documented convention, `PixelFrame{:julia}` (top-left pixel centre
at (1, 1)), by default — a fitted principal point cannot tell it from an
exporter's shift to OpenCV's, so override it only for a file verified to be
in another frame. `file_unit` is the world unit the toolbox was given the
pattern in (`mm` for a pattern typed in millimetres) — `tvec` is in it; there
is no default. MATLAB's board frame has x and y exchanged relative to
OpenCV's for the same pattern: the poses are returned in MATLAB's own board
frame, so name its `target` apart from an OpenCV calibration's. `target` names
the pattern in the pose records (`target → camera`).
"""
load_matlab_calibration(path::AbstractString; kwargs...) = load_matlab_calibration(PixelFrame{:julia}, path; kwargs...)

function load_matlab_calibration(
        file_frame::Type{<:PixelFrame}, path::AbstractString; file_unit::Units,
        target::AbstractString = "calibration_target",
    )
    unit, pixel_frame = file_unit, pixel_origin(file_frame)
    d = _read_json(path)::AbstractDict   # a JSON object
    what = "MATLAB"
    camera, twist = if haskey(d, :mapping_coeffs)
        a = Float64.(collect(_need(d, :mapping_coeffs, path, what)))
        length(a) == 4 || throw(ArgumentError("$(path): `mapping_coeffs` is (a0, a2, a3, a4); got $(length(a))"))
        c = Float64.(collect(_need(d, :distortion_center, path, what)))
        rows = _need(d, :stretch_matrix, path, what)::Vector{Any}
        a0 = a[1]
        # a0 is the focal length. The toolbox can converge to the mirrored
        # solution — a0 < 0 with every target behind the camera (two of this
        # capture's exports, at 4.7 and 84 px mean error); that is no camera.
        a0 > 0 || throw(
            ArgumentError(
                "$(path): mapping coefficient a0 = $(a0) is not positive — MATLAB converged " *
                    "to the mirrored solution (the target behind the camera); refusing to read it as a camera"
            )
        )
        S = SMatrix{2, 2, Float64, 4}(
            Float64(rows[1][1]), Float64(rows[2][1]), Float64(rows[1][2]), Float64(rows[2][2])
        )
        # K is upper triangular and the stretch matrix is not: S = U·Q, a0·U is
        # K's pixel block, and Q — a rotation of the sensor plane, which a radial
        # lens commutes with — is a rotation of the camera frame about its
        # optical axis, applied to every pose.
        U, φ = _rq2(S)
        K = CameraCalibrationMat(
            SMatrix{3, 3, Float64}(a0 * U[1, 1], 0.0, 0.0, a0 * U[1, 2], a0 * U[2, 2], 0.0, c[1], c[2], 1.0)
        )
        lens = Scaramuzza(a[2] * a0, a[3] * a0^2, a[4] * a0^3)
        CameraModel(K; lens, pixel_frame), RotMatrix{3, Float64}(RotZ(φ))
    else
        r(k) = Float64(_need(d, k, path, what)::Real)
        lens = opencv_lens([r(:r1), r(:r2), r(:t1), r(:t2), r(:r3)])
        _external_camera(d, lens, pixel_frame, path, what), one(RotMatrix{3, Float64})
    end
    poses = _external_poses(_need(d, :poses, path, what)::Vector{Any}, unit, target, path; twist)
    return ExternalCalibration(
        :matlab, camera, poses, Float64(_need(d, :mean_error, path, what)::Real), :mean, String(path)
    )
end

# -----------------------------------------------------------------------------
# Kalibr camchain (camchain.yaml), load-only
# -----------------------------------------------------------------------------
#
# Kalibr writes one block per camera (kalibr_common/ConfigReader.py,
# CameraChainParameters): `camN:` and, indented under it, `camera_model`,
# `intrinsics`, `distortion_model`, `distortion_coeffs`, `resolution` (and
# fields this reader does not need: `cam_overlaps`, `rostopic`, `T_cn_cnm1`).
# Its principal point is in OpenCV's pixel frame (Kalibr projects with
# OpenCV's conventions; the file does not say so) — the default `file_frame`.

# The block of `camN:` — its lines up to the next top-level key.
function _kalibr_block(yml::AbstractString, cam::AbstractString, path)
    lines = split(yml, '\n')
    i = findfirst(l -> occursin(Regex("^$(cam)\\s*:\\s*\$"), rstrip(l)), lines)
    i === nothing && throw(ArgumentError("$(path): no camera `$(cam)` — not a Kalibr camchain (or another camera name)"))
    j = findnext(l -> !isempty(strip(l)) && !startswith(l, ' ') && !startswith(l, '\t') && !startswith(strip(l), '#'), lines, i + 1)
    return join(lines[(i + 1):(j === nothing ? end : j - 1)], '\n')
end
_kalibr_field(block, key, path) = _yaml_value(block, key, path, "not in the camera's block"; indented = true)   # the one YAML line reader (schoeps.jl)
function _kalibr_numbers(block::AbstractString, key::AbstractString, path)
    s = _kalibr_field(block, key, path)
    mt = match(r"^\[(.*)\]$", s)
    mt === nothing && throw(ArgumentError("$(path): `$(key)` is not a flow list, `[a, b, …]`"))
    out = Float64[]
    for x in split(something(mt.captures[1]), ','; keepempty = false)
        v = tryparse(Float64, strip(x))
        (v === nothing || !isfinite(v)) && throw(ArgumentError("$(path): `$(key)` holds `$(strip(x))`, not a finite number"))
        push!(out, v)
    end
    return out
end

"""
    load_kalibr_camchain([file_frame = PixelFrame{:opencv},] path; camera = "cam0") -> BoundedCamera

One camera of a Kalibr camchain (`camchain.yaml` of `kalibr_calibrate_cameras`):
its `camera_model` × `distortion_model` as [`kalibr_lens`](@ref) maps them, its
`intrinsics` (focal lengths and principal point) and its `resolution`, as a
`BoundedCamera` in VGC's canonical (COLMAP) pixel frame. `file_frame` is the
pixel frame of the file's principal point, which Kalibr does not write: its
projection is OpenCV's, `PixelFrame{:opencv}`, the default. The extrinsics of a
multi-camera chain (`T_cn_cnm1`) are not read.
"""
load_kalibr_camchain(path::AbstractString; kwargs...) = load_kalibr_camchain(PixelFrame{:opencv}, path; kwargs...)

function load_kalibr_camchain(file_frame::Type{<:PixelFrame}, path::AbstractString; camera::AbstractString = "cam0")
    block = _kalibr_block(read(path, String), camera, path)
    fx, fy, cx, cy, lens = kalibr_lens(
        _kalibr_field(block, "camera_model", path), _kalibr_numbers(block, "intrinsics", path),
        _kalibr_field(block, "distortion_model", path), _kalibr_numbers(block, "distortion_coeffs", path),
    )
    res = _kalibr_numbers(block, "resolution", path)
    (length(res) == 2 && all(r -> r > 0 && isinteger(r), res)) ||
        throw(ArgumentError("$(path): `resolution` is $(res), not two positive integers"))
    K = CameraCalibrationMat(SMatrix{3, 3, Float64}(fx, 0, 0, 0, fy, 0, cx, cy, 1))
    model = CameraModel(K; lens, pixel_frame = pixel_origin(file_frame))
    return BoundedCamera(model, Size2(Int(res[1]), Int(res[2])))
end
