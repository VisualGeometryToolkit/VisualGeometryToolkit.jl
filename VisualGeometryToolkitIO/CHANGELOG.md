# VisualGeometryToolkitIO changelog

## 0.12.4

### Added
- **`save_opencv_camera([to_frame = PixelFrame{:opencv},] path, camera)`** (exported, `src/external_calibration.jl`):
  a camera alone in the OpenCV shape: `fx, fy, cx, cy`, the distortion coefficients by name, `pixel_frame`. These are
  the camera fields of `save_opencv_calibration`'s file, written by the same code (`_opencv_body`, built on
  `opencv_parameters`), with no `rms`, `poses`, `images` or `unit`, which a camera that was not fitted to images here
  has no honest value for. A consumer that reads only OpenCV's camera matrix and distortion vector (an OpenCV
  detector, `cv2.undistort`) takes it in place of a hand-written file (BlobBoards' bmvc2026 marker baselines held
  one).
- **`load_opencv_camera([file_frame = PixelFrame{:opencv},] path)`** (exported): its inverse, through the camera read
  of `load_opencv_calibration` (`_opencv_file_camera`); a calibration's keys are refused.
- `save_opencv_calibration` writes its camera fields through the same code: the skew and lens refusals are now
  `opencv_parameters`' (an `ArgumentError` as before, its message naming `opencv_parameters`). Its files are byte for
  byte the same (the chain-equivalence records reproduce).
- The fixtures a writer reproduces byte for byte name their generator 0.12.4.

## 0.12.3

### Added
- **`ENVELOPE_KEYS`** (public, `src/validate.jl`): the envelope's keys in their order, `("schema", "generator",
  "units", "conventions")`, until now the private `_ENVELOPE_KEYS`. Another package's record that checks its own
  top-level keys starts its list with them instead of restating them (CaliBlobs' session record, which held a copy).
  `same_record` and `write_record` read the same constant. No record change.

## 0.12.2

- **Julia 1.13.4 or newer** (`julia = "1.13.4"`, was `"1.13"`), the stack's one Julia floor. On Julia 1.13.0 (macOS,
  Apple silicon) NLLSsolver 5.3.4's `updatesymA!` raises an `ArgumentError` from `Base.unaliascopy` of a
  `StaticArrays.SizedArray` under VisualGeometryToolkitCore's Levenberg–Marquardt route; on the same runners Julia
  1.13.4 runs it without error (RadiometricCamera 0.6.2, General #178313's review). The test, docs and benchmark
  environments carry the same floor. No API change, no record change.

## 0.12.1

### Added
- **`same_record(a, b; envelope = false, exact = false)`** (public, `src/kind_test_helpers.jl`): two PARSED records
  the same, the envelope's top-level keys (`schema`, `generator`, `units`, `conventions`) left aside unless
  `envelope = true`; a number equal by value, a `Bool` only to a `Bool`; `exact = true` asks every leaf's type too. It
  is the one recursion over parsed records: the migrations' TOML round-trip check and the calibration manifest's
  rewrite check are `same_record(…; envelope = true, exact = true)` (the private `_same_tree` is deleted), and
  BlobBoards' identity pins use it in place of a copy of their own.
- **`edited_copy(f, record::AbstractDict, dst)`**: the test helper also takes a record already parsed (a deep copy is
  edited; the record is left as it is). The file form is the parsed form on the file's record. Nothing is checked, so
  the copy may be any malformed record, its envelope included, which `write_record` refuses to write. This package's
  tests (the spline-lens, observations, target and manifest refusals) use it in place of five hand copies, and so does
  PanoramaStitching.
- The fixtures a writer reproduces byte for byte name their generator 0.12.1.

## 0.12.0

Breaking: on VisualGeometryToolkitCore 0.14 (`[compat]` `"0.14"`), whose `FitResult` is SciML's solution, read by field;
four public names are removed, each in RETIRED_NAMES with its replacement and none aliased. The fixtures a writer
reproduces byte for byte name their generator 0.12.0.

### Changed
- **The pixel frame leads the camera body's writer and reader** (a type argument leads, signatures.md):
  `camera_json([frame,] model, extent)`, `camera_json([frame,] camera::BoundedCamera; length_unit)`,
  `camera_from_json(frame, body; length_unit)` and `camera_from_json(BoundedCamera, frame, body; length_unit)` (was the
  frame after the body). The same names; the frame still defaults to `PixelFrame{:colmap}` for the writers. Core's
  `argorder_check.jl` now runs in IO's quality gate, with no allowlist.
- **A fit's termination record stores a fit that reports no residual**: `body_spec(FitResult)`'s `rms` is a number
  ≥ 0 or `null`. `JSON.lower(style, r::FitResult)` writes `"rms": null` for a NaN `r.rms` (a closed form's result, Core
  0.14 spec §2; JSON has no NaN, and the record refused one before), and `JSON.lift` reads `null` back as NaN. A record
  that holds a number — every one written before — reads as before. The record is embedded by other packages' kinds
  (PanoramaStitching's panorama, CaliBlobs' session): a reader before this release refuses `null`, so a kind that may
  now write it steps its own minor version (an addition its older files never hold).

### Changed (breaking)
- **`fit_record_json` and `fit_record_from_json` are removed**: a `FitResult`'s termination record goes through this
  package's style, as every other value a kind embeds (a camera, a trajectory). `JSON.lower(style::VgioStyle,
  r::FitResult)` writes it (a kind's body may hold the result itself: `write_kind` lowers it), and `JSON.lift(style,
  FitResult, record)` reads it back as a `FitResult{Nothing, Nothing}` whose `stats` is `SolveStats(; nsteps)` (the other
  work counters `0`: they are not stored). The record is a `Record`, a parsed `JSON.Object` or a `NamedTuple` (as for
  every lift on the style), and any `FitResult` type may be named (`FitResult{Nothing, Nothing}` too); an unknown
  `retcode` or `stop_rule` name is an `ArgumentError` listing the names. They read Core 0.14's fields: `r.retcode`, `r.stop_rule`, the loop count
  `r.stats.nsteps`, `r.rms` and `r.n`. **The persisted record is unchanged**: its keys stay `{"retcode", "stop_rule",
  "iterations", "rms", "n"}` (the loop count is `iterations` on disk), so `body_spec(FitResult)` and every file a kind
  wrote with the old pair read as before, and no version step is needed.
- `SCHOEPS_PIXEL_FRAME` and `CANONICAL_PIXEL_FRAME` (check_naming R20: a `const` naming one concrete type, owner
  2026-11-24): both are `PixelFrame{:colmap}`, written as that type.
- **`vgio/sensor_characterization/v3.0`: the kind's American name** (decision 11). `load(SensorCharacterization, path)`
  and `save(path, characterization)`; the body is v2.0's as it stands. A file of the British-named kind (v1.0, IO
  0.10.1; v2.0, IO 0.10.2) reads through its version steps: v1→v2 as before, and v2→v3, which renames the kind
  (`_RENAMED_KIND`). Only v3.0 is written: the v1.0 bytes IO 0.10.2 to 0.11 wrote for a record without a `Darks` (owner
  ruling (a)) end with the rename. **A reader older than IO 0.12 cannot read a `sensor_characterization` record.**
  `vgio_migrate` rewrites a British-named file without a dark map as v3.0 (read back and compared); one that holds a
  dark map is refused by name (its rasters are named by its record) and reads in place, `save` writing it anew. The
  published JSON Schemas: `sensor_characterization/v3.0.json`; the two British-named schemas are removed. The source
  and test files are `sensor_characterization_schema*.jl`. Tested on the recorded IO 0.10.1 fixture (its bytes pinned)
  and on RadiometricCamera's v1.0 and v2.0 records of record.
- **Breaking: American in identifiers, wave 2 (decision 11).** `VgtkIO.metres(x, u)` → `VgtkIO.meters(x, u)` (in
  `RETIRED_NAMES` by its call form); the private `_metres_json`, `_read_metres`, `_same_metres`, `_metre_quantity`
  follow. **The region body's polygon stores its centre under `"center"`** (it was `"centre"`; the detection codec's
  key was already `"center"`), as Core's `PolygonRegion.center`. No vgio kind embeds a polygon (a camera's lens
  coverage is a leaf), so no vgio schema moves. A kind of another package that embeds a region body steps its
  records written before IO 0.12 through the new public `migrate_region(body)`, which renames the key through every
  intersection to any depth (and refuses a polygon holding both keys): RadiometricCamera's `rc/initialization_region`
  and `rc/image_region`. Tested on bodies IO's writer wrote before 0.12 (`test/fixtures/old/region_*_centre.json`)
  and on RadiometricCamera's published `rc/initialization_region/v1.0` record, through a toy kind's step.
- **One written version per kind.** With the sensor characterisation's earlier-version write gone, these are removed:
  the table of versions a writer emits (`_written_versions`, `_OLDER_WRITTEN_VERSIONS`), the versioned validator
  `_spec(kind, v)`, and the `version` keyword of `_write_kind` and `_kind_spec`. `json_schema(kind, version)` is removed
  too: `json_schema(kind)` is the schema of the one version written.

### Added
- `termination_from_legacy(retcode::AbstractString, rule = NoRule) -> (ReturnCode.T, StopRule)` (public), beside the
  `FitResult` codec: the one stored-format reader of a termination a record of Core ≤ 0.13 stored as a legacy spelling
  (`"converged"`, `"max_iterations"`, a RANSAC's `"not_run"`, …), for a kind's version step (CaliBlobs' session
  v3 → v4). It holds Core 0.13's eleven-row table verbatim; `rule` fills the `"converged"` and `"stalled"` rows; any
  other spelling is an `ArgumentError` listing the eleven.

### Changed
- The `vgio/sensor_characterization` reader builds each component, and the characterization, by keyword through
  VisualGeometryToolkitCore's `construct_from_table` (the children first), never by a constructor call of its own: the
  kind's `:sensor_component` exemption in `DUPLICATION.toml` is removed. A body keeps only the keys its spec declares,
  so a newer minor's key the validator tolerates is still ignored. The files it reads and the values it returns are
  unchanged.
- Stack conformance (internal; no file, kind or public behavior changes): `write_staged` hands `f` its staged paths as
  a `Tuple`, one per output, and a rig's sensors are read into a `Tuple` (`Rig{F}(Tuple(sensors))`), so neither
  splats a collection of run-time length (their DUPLICATION.toml exemptions are deleted).
- A SplineLens camera's export refusal names VisualGeometryToolkitEstimation 0.13's camera regression,
  `solve(EstimationProblem(CameraRegressionProblem(KannalaBrandt{4}, camera, region)), CameraRegression())`, as the route
  to a parametric lens (it named the retired two-stage function).
- `opencv_lens` is VisualGeometryToolkitCore's now (its one owner: OpenCV's distortion vector as a Core lens); this
  package re-exports it beside its inverse `opencv_coefficients`. Bit-identical.

## 0.11.2

### Added
- **`nested_roundtrip(T, x; style)`** and **`edited_copy(f, src, dst)`** (public, `src/kind_test_helpers.jl`): the two
  helpers of a kind's tests, this package's and its owners' (a kind of another package): a body read back as another
  record that embeds it reads it, and a valid record file edited into one a reader is to refuse. This package's
  tests use them, and so do its kinds' owners' (VisualRadiometryToolkitIO), so the stack holds one copy of each.
- The fixtures a writer reproduces byte for byte name their generator 0.11.2.

## 0.11.1

A patch on VisualGeometryToolkitCore 0.13.0 (`[compat]` VisualGeometryToolkitCore `"0.13"`), which removed the
spherical spline and the dilogarithm and added the artifact store. No code of this package changes; the fixtures a
writer reproduces byte for byte name their generator 0.11.1 (the fifteen files' envelope `generator.version`).

## 0.11.0

Breaking: the radiometric kinds and the panorama kind move to their owners, and a package's own kind gets the
validator's table as a public hook. Radiometry builds on geometry, never the reverse: the Visual Radiometry Toolkit
depends on this package, and the types these kinds hold left VisualGeometryToolkitCore for VisualRadiometryToolkitCore
(Core 0.12). No schema name and no file changes: every file written before the move reads with its owner.

### Removed (each by name, with its replacement)

- **`vgio/vignetting`, `vgio/environment_light`, `vgio/radial_profile`** are VisualRadiometryToolkitIO's: their tables,
  their `load`/`save` methods, the bodies' `JSON.lower`/`JSON.lift` on `VgioStyle`, the v1 → v2.0 version steps of the
  vignetting and the environment light, their JSON Schemas (`docs/src/schemas/vgio/{vignetting,environment_light,radial_profile}`),
  fixtures and tests. The calls are the same once VisualRadiometryToolkitIO is loaded — `load(AbstractVignetting, path)`,
  `load(EnvironmentLight, path)`, `load(BinnedRadialProfile, path)`, `save(path, value)` — since it adds them as
  methods of this package's two verbs (declared extension points).
- **`vgio/panorama`** is PanoramaStitching's: `save_panorama` and `load_panorama` are retired (each an `ArgumentError`
  naming PanoramaStitching; no longer public), with the kind's table, its v1 → v2.0 step, its JSON Schema and tests.
- A file of a moved kind handed to this package — `validate(path)`, `vgio_migrate(path)`, a reader of another kind —
  is refused BY NAME with its owner ("the vignetting kind (vgio/vignetting) is VisualRadiometryToolkitIO's …"), and so
  is the kind's name (`json_schema("vignetting")`, `schema_versions("panorama")`). With the owner loaded, `validate`,
  `load_manifest` and `vgio_migrate` run the owner's methods: `validate_record(::Val{Symbol("vgio/<kind>")}, path,
  schema)` (the owner of a moved kind is keyed by the kind, its schema name being `vgio`'s) and the file form of
  `migrate_schema`. A manifest binds a moved kind's file by its hash when the owner is not loaded, as any other
  owner's.
- `schema_versions()` and the published schemas no longer list the four kinds.

### Added (public, not exported): a kind of another package, with its table
- **`length_unit(style)`** (public): a style's length unit, beside `pixel_frame(style)`.
- **`matrix_rows`, `rows_matrix`, `renamed_key`** (public): a matrix as a record holds it and back, and a record with
  one key renamed — the moves an owner of a kind makes in its bodies and version steps. **`MOVED_NAMES`** (public): the
  names retired by a move to another package (`save_panorama`, `load_panorama`), read by the stack's duplication check.

- **`KindSpec(schema, required, optional; package, check, rule, schema_keywords)`**: an owner's kind — its schema
  string `"<owner>/<kind>/v<major>.<minor>"` and the table of its body under this package's envelope.
  **`write_kind(path, kind, body; style, provenance)`** checks the very bytes it writes against the table;
  **`read_kind(path, kind)`** checks a file before a field is used, reads an earlier version through the owner's
  version steps and tolerates the keys of a higher minor. **`json_schema(kind; id_base)`** is its JSON Schema and
  **`schema_versions(kind)`** the versions read.
- The table's combinators: **`object_spec`**, **`token_spec`**, **`integer_spec`**, **`real_spec`**, **`array_spec`**,
  **`named_spec`**, **`checked_spec`**, **`if_key_spec`**, **`tagged_spec`** (a body told by its `type`, one that holds
  itself included), and **`body_spec(T)`**, the table of a body this package writes (`BoundedCamera`, `Trajectory`,
  `FitResult`, a `PixelFrame` position).
- **`migrate_file(T, kind, src, dst; what, length_unit)`**: the file form of an owner's version step through its
  `load` and `save`. **`migrate_body(T, body)`**: an IO 0.9 bounded camera or trajectory body, embedded in an owner's
  record, as its 0.10 body.
- **`fit_record_json`**, **`fit_record_from_json`**: a fit's termination record (private until now, the panorama's).
- **`pixel_frame(style)`** and **`pixel_frame_offset(F, G)`**: a style's pixel frame and the translation between two
  pixel frames (the private helper the vignetting body and the detection reader shared, named for what it is).

### Changed

- `src/radiometry_schema.jl` is `src/blur_schema.jl`: `vgio/blur` (a `GaussianBlur` is VisualGeometryToolkitCore's)
  stays, unchanged.

## 0.10.6

A patch: on VisualGeometryToolkitCore 0.11 (`[compat]` `"0.11"`). IO does not read Core's LM verdict, so no reader,
writer or schema changes; a stored fit record's `retcode` is written and read as it is given. The fifteen fixtures a
writer reproduces byte for byte name their generator 0.10.6 (their envelope `generator.version`; no number changes).

## 0.10.5

A patch for VisualGeometryToolkitCore 0.10.11, whose projective knot rule changed for degree `p > 1`. No kind's schema
version moves.

### Changed (stored projective records)

- **A vignetting record on the projective chart is read with Core 0.10.11's knots.** The reader rebuilds a radial
  profile's knots from its count, degree and chart (`vgio/vignetting/v2.0`, and a v1 file through its version step),
  so a projective record written before Core 0.10.11 with `p > 1` now evaluates to a different field: Core's
  `projective_knots(n, p)` keeps the pixel spacing past the rim (`p − 1` more knots there) where the old rule had one
  wide span. At `p = 1` the two rules agree. No stored projective record is known in the stack beyond IO's own fixture.
- **A projective record of `n ≤ 2p` control points is refused** (`ArgumentError`): the new knots need at least
  `2p + 1`. The message names the record, its count and degree, the minimum and the Core release; refit the profile.
- The IO 0.9 migration fixture `test/fixtures/old/vignetting_v1_chart.json` has 8 control points, replacing the 6 the
  new rule refuses at degree 3 (a hand-written record: its purpose, a v1 record with its chart, is unchanged).

### Compat

- VisualGeometryToolkitCore 0.10.11 (the projective knots), in the package, test, docs and benchmark environments.

## 0.10.4

A patch for VisualGeometryToolkitCore 0.10.10, whose `valid_domain` of a lens that is not radially symmetric is a star
polygon (`PolygonRegion`): the region body reads and writes it. No kind's schema version moves: no kind's record holds
a composite region (a camera's `lens_coverage` is the body restricted to its leaves, and a polygon is not one); a
record of another package that embeds the region body (RadiometricCamera's initialization region) can now hold one.

### Added

- **The region body's `polygon` kind**, `{"polygon": {"centre": [cx, cy], "vertices": [[x, y], …]}}`: a
  `PolygonRegion`'s star centre and its vertex ring, counter-clockwise, in pixels of `units.pixel`, moved between
  pixel conventions by Core's action of the pixel-frame map (as every region). Written by `JSON.lower(s, P)` and by
  `JSON.lower(s, r, (; region = true))`, bare or as a part of a `RegionIntersection` (an imaged region
  `Rect ∩ valid_domain`), and read back by `JSON.lift` into `PolygonRegion` or a `Union` holding it: the same region,
  its membership identical. A polygon of fewer than 3 vertices, one that is not star-shaped about its centre, or an
  unknown key in it is refused on read (`ArgumentError`), as an unknown region kind is. The JSON Schema's `region`
  definition and the kinds guide list it.

### Fixed

- A bare `PolygonRegion` lowered with `(; region = true)` was written as JSON.jl's generic record of its fields (no
  region tag, unreadable) and an imaged region holding one was a `MethodError`; both are the `polygon` record now.

### Compat

- VisualGeometryToolkitCore 0.10.10 (the `PolygonRegion` type and its pixel-frame action), in the package, test, docs
  and benchmark environments.

## 0.10.3

A patch: no API change, no schema change; no file is written differently, but where IO 0.10.2 returned the nearest
number for a length no number of its unit has the identity of (no length unit; see below). `vgio_migrate` of a
`vgio/sensor_characterisation/v1.0` file refuses ("nothing to migrate": the version is one the writer emits) where
0.10.2 rewrote it as v1.0 again, and the validator refuses a darks body listed out of band order.

### Fixed

- **A migration's length comparison accepts the length's persisted identity.** `same_value`, and the third-party
  conversions' pose check (`_same_pose`, `_same_metres`), accepted a length within 2 ulp only; IO 0.10.1's writer
  writes a computed length no file number reads back to as its persisted form (the metre value at 15 significant
  digits, `_persisted`), which reads back up to ~22 ulp off. They now also accept the same persisted identity
  (`length_ulps = 0` stays bit for bit). `convert_matlab_calibration` of a fisheye export with a stretch and many
  poses no longer throws "does not read back".
- **A version a writer emits is current to the tree migration.** `vgio_migrate_tree`'s `_is_current` accepted the
  kind's current major only, so a `vgio/sensor_characterisation/v1.0` file (written for a characterisation without a
  `Darks`) was rewritten beside itself, and a second run refused the existing `.migrated.json` and migrated it again
  (`foo.migrated.migrated.json`). It now accepts every version in `_written_versions(kind)`: such a file is logged
  `current` and a rerun is idempotent. `vgio_migrate` of such a file is an `ArgumentError`, "nothing to migrate".
- **The v1.0 sensor characterisation file form is removed.** `migrate_schema(::Val{Symbol("vgio/sensor_characterisation/v1.0")}, src, dst)`
  wrote a Dark's rasters into the staging directory, which is removed once the file is renamed into place: a file
  migrated to another directory had no rasters. A v1.0 file is current (above), so it has nothing to migrate; its
  read step stays.
- The v1 read step is keyed for every v1 minor read, `vgio/sensor_characterisation/v1` and `…/v1.0` (one version by
  `_split_schema`; `schema_versions` lists it once, with its minor).
- A v1.0 sensor characterisation whose `black` is not an object is an `ArgumentError` from its step (was a
  `MethodError` from `migrate_record`).
- The validator requires a darks body's darks in increasing band, as the writer writes them (it accepted any order).
- `_black_version(::Darks)` is `(2, 0)`, the version that added the darks body, not the kind's current version; the
  v1 step names v2.0, not the current version, so a later version's step runs after it.
- `write_length` (and every writer's length) in a unit that is not a power of ten refuses, with an `ArgumentError`
  naming the length and the unit, a length no number of the unit has the identity of, instead of returning the
  nearest number (no length unit has such a length; a unit in which its numbers are subnormal does). Its docstring
  states the last resort of a non-decimal unit (inch, ft, pt): the number that reads back to the persisted value,
  else the fewest digits with the length's identity.

### Docs

- The persisted-identity rule of a length ("or its persisted form") is stated once, in VisualGeometryToolkitCore's
  `conventions/units.md` ("What is exact"); IO's conventions page points at it.
- kinds.md's "Written" column is generated from `_written_versions` (both sensor characterisation versions), as
  json-schemas.md's list is; schemas.md states that a file of a written version is current.

### Tests

- New (failing on 0.10.2): a 50-pose fisheye MATLAB export with a stretch converts
  (`convert_matlab_calibration_tests.jl`); a tree holding a v1.0 characterisation migrates idempotently, a v1.0 file
  holding a Dark is never rewritten without its rasters, a `v1` schema reads, a non-dict black and darks out of band
  order are refused (`sensor_characterisation_schema_tests.jl`); a length with no number of its unit's identity is
  refused (`lengths_tests.jl`); the docs generate the written versions and state the rule in Core
  (`docs_tests.jl`; Core's paragraph read where Core is the monorepo's, as a registered Core 0.10.3 predates it).
- The 200 000-value batch of `length_persisted_tests.jl` runs only with `VGTK_BENCHMARK_TESTS=1`; the default suite
  checks the same claims on 2 000 values.
- Restated: the v1.0 test's `vgio_migrate` now refuses (nothing to migrate) instead of rewriting.
- The fifteen fixtures a writer reproduces byte for byte name their generator 0.10.3; the published
  `sensor_characterisation/v2.0.json` states the darks' increasing band in its rule.

## 0.10.2

A patch: one kind gains a major version for a new form, written only for a record that holds it; every other file is
written as before, byte for byte.

### Added
- **`vgio/sensor_characterisation/v2.0`**: the black slot's `"darks"` body, VisualGeometryToolkitCore 0.10.3's `Darks`
  (one Dark per exposure band at one ISO, with the shared channel black). Its darks are written in increasing band,
  each a dark body with its own raster pair, `<stem>.iso<ISO>.band<k>.dark_offset.tiff` and `….dark_variance.tiff`;
  the reader and the validator refuse overlapping bands, a dark of another source and maps of different sizes. A new
  value of a slot's `type` is a major version (a v1 reader cannot read it): v1.0 (IO 0.10.1's, at most one Dark per
  ISO) reads through its step, which renames the schema and keeps the body.
- **The writer's version follows what the record holds** (owner ruling (a)): v2.0 only when an entry's black is a
  `Darks`; every other characterisation is written as v1.0, byte for byte IO 0.10.1's file (its generator's version
  aside; tested against a v1.0 file the registered IO 0.10.1 wrote, `test/fixtures/old/`), so IO 0.10.1 reads every
  file without a Darks and this release stays a patch. The versions a writer can emit are one table,
  `_written_versions(kind)`; the JSON Schemas published are exactly those, so `schemas/vgio/sensor_characterisation/`
  holds both `v1.0.json` (IO 0.10.1's, unchanged) and `v2.0.json`; every other kind's set is its current version.
  Requires VisualGeometryToolkitCore 0.10.3.

## 0.10.1 (2026-11-14)

A patch: no API change, no schema change, no stored identity moves.

### Fixed

- **A value computed in code, the file written from it and the value loaded back have one `content_id`** (the
  design of record: a length's identity is its metre value at 15 significant digits, hashed as JCS; a value built in
  code and the value loaded from its file hash the same). For a full-precision length that no file number reads back to
  exactly (about one computed metre value in eight in millimetres), the writer's last resort was the nearest number,
  an ulp off, and for about one such value in ninety that read back on the other side of a 15th-digit rounding
  boundary: two identities for one rig (probe: 2 300 of 200 000 metre values in mm). The writer
  (`write_length`, and every writer's lengths and length covariances) now writes, in that case only, a number whose
  value has the length's identity: in a power-of-ten unit the decimal of its persisted value (which reads back as
  exactly that value), in another unit (inch, ft, pt) the number that reads back to the persisted value, else the
  fewest digits with its identity. A length some file number reads back to exactly is written as before, so every
  decimal file number is rewritten byte for byte as before, in every unit, and every rewrite is byte-stable.
  `content_id`, its normalisation and the JCS number format are unchanged; the identities of every existing file and
  value are unchanged. The reproductions of IO 0.9's identities (the 0.9 → 0.10 id maps of `vgio_migrate_tree`) keep
  0.10.0's writer, on their own leaf form, so they do not move either.
- New tests (failing on 0.10.0): `length_persisted_tests.jl` (the probe's pinned value and a seeded batch of 200 000
  computed metre values in mm, cm, μm, m, km, inch, ft and pt: the identity of the value read back is the value's own,
  write ∘ read ∘ write is byte-stable; a rig of computed lengths, its file and the rig loaded back have one
  `content_id` in mm, inch and pt).
- Tests restated (they asserted the old last resort's bound where no file number reads back to the value; each now
  states the value or its persisted identity): `units_roundtrip_tests.jl` "a file in m or inch reads to the metres of
  its mm twin" (an inch writer's poses) and "a full-precision value moves at most once" (a 17-digit number's first
  rewrite); `target_record_tests.jl` "height_field per-field units" (a height field's heights in mm and μm).

## 0.10.0 (2026-11-13)

The IO breaking wave (specs/2026-11-13-io-breaking-wave.md), on VisualGeometryToolkitCore 0.10. Every kind moves up a
major version; every earlier version a published file holds is still READ (its version steps), only the 0.10 one is
written, and `vgio_migrate_tree` rewrites a stored tree once, repointing its observation files at the re-identified rigs.

### Breaking

- **`vgio/raster/v2.0`** (IO 0.9.5's v1 in the envelope; v1 reads through its step): the frame is `{"type": "page" |
  "texture", "area"}` (lengths in `units.length`) or `{"type": "pixel"}` (`units.pixel`); `element_type` `float32` or
  `uint8` (a uint8 raster's `nan` is `"none"`). Its payload body `{file, sha256}` + a TIFF of the raster profile is the
  stack's ONE binding of a bulk array to a file: `vgio/sensor_characterisation`'s dark maps are such TIFFs (no raw
  `.f32`/`.u8` artifacts).
- **THE lattice codec** is public and 0.10's: `lattice_json(spline; name, present, length_unit)` /
  `lattice_from_json(record, Val(K); name, length_unit)` write and read `{area, grid_size: {width, height}, present
  (1-based), controls: {<name>: […]}}`, the one implementation every spline record (lens, non-central, an owner's
  aperture spline) goes through (0.9.5's positional `grid_size`, 0-based runs and bare `controls` array are gone).
- **A height field's per-field units are length ROLES**: `units.length_roles.node` (`"chart"`, a reserved role value:
  plain numbers of the owner's chart; or a length unit) and `units.length_roles.height`; `target_calibration_json` /
  `target_calibration_from_json` read them off the style (`VgioStyle(; length_roles = (node = :chart, height = m))`).
  IO 0.9.5's `node_unit`/`height_unit` keyword and record keys are gone; `migrate_envelope` moves the keys to the roles.
- **One codec of quantities, sizes and feature frames, on the style** (core_json.jl): `json_value`, `from_json`,
  `read_quantity` and `write_quantity` are retired (no alias): a quantity, a `Size2` (`{"width", "height"}`) and every
  `FeatureFrame` are written by `JSON.lower(::VgioStyle, x)` and read by `JSON.lift(::VgioStyle, T, x[, tags])`; what a
  number is (a pixel is dimensionless) is the field's TAG, `(; quantity = :length | :pixel | :density[, role])`, a lift
  without tags reading plain numbers. `migrate_units(declaration)` (public) gives the 0.10 `units` object of a record in
  the retired UnitContract layout (an owner's version step: BlobBoards' boards).
- **THE frame codec**: a frame is `{"center"}` and its shape under ASCII keys (`sigma`, `angle`, `shape_matrix`,
  `affine_matrix`, matrices in rows); an uncertain frame's `covariance` is over the frame's `frame_dof` parameters,
  centre first, in the storage it holds (rows / `{"diagonal"}` / `{"isotropic"}`). `cov`, `cov_size`, a `null`
  covariance and the 3×3 fallback for a size-less `null` are gone. `PointFrame` (0.9.4's codec) is its 2-DOF case.
- **`vgio/panorama/v2.0`**: 0.9.4's v1 in the envelope, `frame_index` for `t`, the rotations `camera` → `world`; v1 reads
  through its step (`fit = nothing`). `vignetting` is optional (`nothing`: a panorama with no Core vignetting), and an
  optional `fit` records the bundle's termination (`retcode`, `stop_rule`, `iterations`, `rms`, `n`, the stack's one
  record; read back as a `FitResult{Nothing, Nothing}`): `save_panorama(path, camera, rotations, vignetting, gains,
  fit = nothing; length_unit, provenance)`, `load_panorama(path) -> (; camera, rotations, vignetting, gains, fit)`.
- **One envelope for every file**: `schema`, `generator` (`{"name": "VisualGeometryToolkitIO", "version", "caller"?}`,
  the caller named by `with_caller(f, Mod)`), ONE `units` object (`length`, `time`, `angle`, `pixel`, `density`,
  `radiance`, `length_roles`) and ONE `conventions` object (`rotation_encoding`, `transform_convention`,
  `matrix_layout`, `grid_layout`, `index_base: 1`), then the body, then `provenance`. Every key is always written; a
  file missing one is refused. The top-level `length_unit`, `pixel_frame`, `time_unit`, `rotation_encoding`,
  `transform_convention` and `point_index_base` are gone; no block states a unit of its own (a field's unit is a power
  of a declared base). `VgioStyle` holds a `UnitContract` and the pixel frame; `VgioStyle(record)` is a record's
  declared style. `UnitContract`'s own JSON layout (`{"world", "density", "lengths"}`) is retired. `write_record`
  writes the envelope of an owner's record from its style (the record states none of it).
- **Versions are `v<major>.<minor>`**: a reader reads its major at any minor; a higher minor's undeclared keys are
  tolerated, an unknown key at its own minor is refused. The versions read are derived from the version steps
  (`schema_versions()`), never a hand list. 0.10 majors: cameras v6.0, rig v10.0, transforms v5.0, trajectory v5.0,
  target v6.0, target_poses v3.0, target_homographies v2.0, observations v3.0, capture_settings v2.0, calibration
  v3.0, vignetting v2.0, environment_light v2.0, blur v2.0, units v3.0.
- **One observation kind**, `vgio/observations/v3.0` (VGC 0.10's `TargetObservations`; the entity `target_point` or
  `landmark`): `target_points2d`, `target_points3d` and `target_detections` are read through version steps into it;
  `save`/`load` of `TargetPoints2D`/`TargetPoints3D`/`TargetDetections` are gone (the types are gone from Core). One
  point vocabulary, `{"xy"|"xyz", "covariance"?}`, also a point target's (`point_covariances` retired).
- **The correspondences export** is `export/correspondences/v2` (not a vgio kind; it has no reader) and takes
  `TargetObservations`; `save_trc` takes a 3-D `TargetObservations`; Schöps' `dataset.bin` reads as
  `load(TargetObservations, path; target)`.
- **One camera kind**: the cameras store holds any bounded camera, central or non-central (`vgio/noncentral_spline/v1`
  retired; read as a store of its one camera). ONE lattice record for every spline, `{area, grid_size: {width,
  height}, present (1-based), controls: {direction, point?}}`. A camera body's size is `image_size: {width, height}`,
  a pitch `{width, height}`. A camera's `calibration` block is `calibration_record` (as a target's).
- **Every Size2 is a `{width, height}` object; every index is 1-based**, declared once (`index_base: 1`); lattice
  `present` runs moved from 0-based to 1-based (a +1 version step).
- **Names**: the frame join key `t` is `frame_index`; the frame `camera_optical` is `camera` (the name mirrors its
  type); target body tags `points`/`planar` are `point_target`/`planar_target`; environment light `l_max` is
  `max_degree`; the manifest's `kind` is `result_kind` and `files[].kind` is `schema`.
- **The manifest binds any owner's records** (`<owner>/<kind>/v<major>[.<minor>]`): every listed file is hash-checked,
  VGIo's kinds are validated and another owner's when it has a `validate_record` method (a new declared extension
  point). `metrics` is a closed object of named numbers; `model` VGC's closed `CameraModelSpec` table.
- **Content identity, one deliberate re-id**: `canonical_json` is RFC 8785 (JCS); the identity tree is the writer's
  0.10 record under its current names (specified in the docs, "Content identity"), lengths normalised in metres to 15
  significant digits (a rig built in code from decimals of at most 15 digits, its file in any decimal unit and the rig
  loaded back share one identity; IO 0.9's millimetre grid also absorbed a 16–17-digit file number's ≤2-ulp rewrite, which
  no unit-free normalisation can); the v2/v3 converters left the identity path. Every `content_id` changes once.
- **Quaternions with w < 0 are refused on read**, never flipped (an earlier file's are written w ≥ 0 by its step, as
  its reader read them).
- **Blurs state their plane** (`blur/v2.0`): `pixel_frame` (or `frame: "image:<id>"`) on a sensor, px²; `frame:
  "target_plane"` on a print, `units.length`²; read back into the labeled `CovMat`. `blur/v1` (no published file) is
  refused by name.
- **Vignetting** (`v2.0`): a radial profile always states its `chart`; positions in any registered pixel frame
  (`units.pixel`). The `chart` that IO 0.9 added inside v1 is read by v1's version step.
- **Capture settings** (`v2.0`): the device identities are the one `device` encoding (`{"body", "lens"}`, a camera's
  `calibration_record.device` too), with `identity_sources` and `exif_lens`; an optional `sensor` names the camera.
- **Renamed**: `migrate_opencv` → `convert_opencv_calibration`, `migrate_matlab` → `convert_matlab_calibration`
  ("migrate" is schema migration only); ColmapDatabase's `keypoints` → `detections` (the terminology). `save_manifest`
  takes `result_kind`.
- **Retired**: `ScalarOrQuantity` (use `Number`; listed in Core's RETIRED_NAMES), `pose_declarations` (the envelope's
  objects), `json_value`/`from_json` (folded into `JSON.lower`/`JSON.lift` on `VgioStyle`).

- **Detection records written before IO 0.10 without a schema** (`json_value`'s output, RC's hand-made Förstner CSVs) are
  NOT read and have no importer or version step: they are derived results, regenerated from the photos (RC 0.9 re-detects).
- **The JSON Schemas' `$id`s** are `https://visualgeometrytoolkit.github.io/schemas/vgio/<kind>/v<major>.<minor>.json`,
  published with each IO release on the stack's GitHub Pages site at those stable, versioned paths (RELEASING.md, "The
  published JSON Schemas"); a published schema never changes.

### Added

- **THE region body** (core_json.jl), one encoding of VisualGeometryToolkitCore's 2-D regions: `{"rect": [x, y, w, h]}`
  | `{"ellipse": [cx, cy, a, b, θ]}` | `{"circle": [cx, cy, r]}` | `{"intersection": [<region>, <region>]}` (Core's
  binary `RegionIntersection`, nested to any depth, read back as stored, by type) | `{"whole_plane": {}}`, pixels in
  `units.pixel`. `JSON.lower(::VgioStyle, region)` (a leaf with the tag `(; region = true)`) / `JSON.lift(::VgioStyle, T,
  record)` (`T` a region type or a `Union` of them; a parsed record is checked first) for an owner's record (RC's
  initialization region). A camera's `lens_coverage` is this body restricted to its leaves (same bytes as before); the
  published schemas state it once, as `$defs/region` and `$defs/region_leaf`.
- **`vgio/detection/v1.0`** (new kind): detections per image, `save(path, Dict(image => detections))` /
  `load(Dict{String, <:AbstractVector{<:AbstractDetection}}, path)`, through the one frame codec; the file declares once
  the type of every detection (frame type, number type, covariance storage, each attribute's type), so it reads back
  exact by type. A detection without a covariance omits it and states its `covariance_status` attribute.
- **`vgio/sensor_characterisation/v1.0`** (new kind): VisualGeometryToolkitCore's `SensorCharacterisation`
  (`save(path, characterisation)`, `load(SensorCharacterisation, path)`): one sensor keyed by `device.body` (the one
  device-identity encoding) and per ISO its black, noise and defect slots, each ONE component body told by its `type`
  (`channel` | `dark`; `read_noise` | `poisson_gaussian` | `relative`; a `DefectList`'s `sites` `[x, y, onset]`, 1-based,
  x the column) with its `source` (measured, estimated, specified) and standard error; an absent slot is absent and loads
  as its absent type (`FileBlack`, `NoNoise`, `NoDefects`); a dark's offset and variance maps are raster payload bodies
  beside the record, bound by their SHA-256. It replaces the `vgio/sensor_noise/v1.0` kind of IO 0.10's earlier drafts,
  which never shipped: that tag is an unknown kind, with no migration.
- `canonical_json` is VisualGeometryToolkitCore's (the ONE RFC 8785 canonical JSON, moved there verbatim); IO
  re-exports it, and every content identity is unchanged.
- `schema_versions()`, `with_caller`, `validate_record`; the published JSON Schemas (draft 2020-12) of every kind.

## 0.9.5 (unreleased)

Additive: one new kind, the stack's TIFF codec, and three building blocks made public (RadiometricCamera's IO audit; the
owner's rulings of 2026-11-13). No existing file, writer or reader changes: every file 0.9.4 writes is written byte for
byte, and every file it reads still reads.

- **`target_calibration_json(s::VgioStyle, c; node_unit = nothing)` and `target_calibration_from_json(s, record)`, public**
  (formerly the private `_target_calibration_json` / `_target_calibration_from_json`): a target's calibration record —
  the parametric record of every `TargetCalibration` kind and composition, `Uncertain` with its `covariance` — alone, for a
  package that stores one in a kind of its own (RadiometricCamera's in-plane print error, `Aspect ∘ Skew`). The public
  reader validates the record against the calibration table first, as a calibration in a file is (an unknown or retired
  kind, a parameter count, Core's composition order, each refused by name); a target body's reader, whose file is already
  validated, reads its calibration as before.
- **`lattice_json(spline::ChartSpline; present, length_unit)` and `lattice_from_json(record, Val(K); length_unit)`,
  public**: the ONE lattice record, `{"area", "grid_size", "present"?, "controls"}`, which the spline lens record writes
  each of its splines with (formerly camera_schema.jl's private `_spline_json` / `_spline_from_json`, moved beside the
  lattice codec in style.jl; the lens record and the non-central record call it, unchanged on disk). New: `length_unit`
  for controls that are lengths (an aperture spline's radii: plain metres in memory, decimal-exact in the file's unit).
- **`write_tiff(path, image; compression, predictor, rows_per_strip, density, software, icc)` and `read_tiff(T, path)`,
  public: the stack's one TIFF codec**, libtiff (`Libtiff_jll`, a new dependency, `[compat] "4.7.3"`), hoisted from
  BlobBoards (its board writer, `src/authoring/tiff.jl`, and its page reader, `_read_grey_tiff`), which ports to it and
  deletes its copy in its next release. A grey image, `UInt8` or `Float32` (bit for bit, NaN included), one sample per
  pixel, little-endian, in strips; uncompressed, LZW or Deflate, the horizontal predictor optional; a density, a
  `Software` string and an ICC profile as optional tags (a predictor only with a compression). BlobBoards' board TIFFs are byte-identical through it.
- **`vgio/raster/v1`: a Float32 raster**, `save_raster(path, values; frame, nan, length_unit = mm, compression = :deflate,
  provenance)` and `load_raster(path) -> (; values, frame, nan)`, public: a JSON header (validated on read and on the bytes
  before write) — the size `{width, height}`, the element type `"float32"`, the frame (a page or texture chart rectangle in
  the design chart with its `length_unit`, or a pixel frame), what a NaN means (`"unobserved"`, or `"none"`) and the
  SHA-256 of the payload — beside its TIFF payload, the reserved `payload` key's first kind (`{"file", "sha256"}`; every
  other kind still refuses it). The TIFF profile, checked on write, on the file written and on read: baseline,
  little-endian, one image, one 32-bit IEEE floating-point sample per pixel (`SampleFormat` 3), uncompressed or Deflate
  with no predictor, strips, no meaning in the tags. A payload whose digest is not the header's is refused before it is
  decoded. Python's `tifffile` reads the payload bit for bit, and a TIFF it writes reads as a raster (a test run when the
  pixi `py` environment holds tifffile, which now lists it; IO's CI does not install it, the release gate does).
- **Height-field records with per-field units** (owner ruling 2026-11-13, option i): a `height_field` calibration record
  may state `"node_unit"` (`"chart"`, dimensionless numbers of a chart its owner defines, or a length unit) and
  `"height_unit"` (a length unit), together, in a calibration record of its own (a target body's calibration states
  neither: unknown keys there); `target_calibration_json(s, field; node_unit)` writes them (the heights in
  the style's `length_unit`). Pure bending depends on the nodes' unit, never on the heights', and the field is checked
  pure bending on its nodes as written; its bending energy is in `height_unit² · node_unit⁻²`. Over chart nodes the
  field reads back as a plain `HeightField` (the chart's numbers, heights in plain metres): RadiometricCamera's board
  warping, 5 × 5 page fractions with heights in metres (`height_unit` "m"), round-trips bit for bit; in a decimal unit
  (mm) a computed height reads back as its persisted form, within the decimal codec's 2 ulp, and is fixed from then on. A record without the two keys (every target
  body's) is in its file's one unit, as before.

## 0.9.4 (unreleased)

Additive: one new kind and one more frame in the detection codec. No existing file, writer or reader changes.

- **`vgio/panorama/v1`: a panorama's results** (PanoramaStitching's: the owner's ruling of 2026-11-13, "everything an
  experiment produces or consumes is saved and loaded through IO"). `save_panorama(path, camera, rotations,
  vignetting, gains; length_unit = mm, provenance = (;))` and `load_panorama(path) -> (; camera, rotations,
  vignetting, gains)`, both public. The kind is composed ONLY of bodies other kinds already write, each through its own
  lower and lift: the camera store's bounded camera body (`camera`), the trajectory body (`rotations`: per frame index
  its pose camera → world, `Trajectory{CameraFrame, WorldFrame}`, with its image and time; no IO body holds a rotation
  alone, so every translation is a zero length, and other frames or a translation that is not zero are refused on
  write and on read) and the vgio/vignetting body (`vignetting`). `gains` (positional, stated: `nothing`, every frame
  at one exposure, or the `K × C` exposure gains, `gains[k, c]` of frame index `k` in colour plane `c`, every one
  positive, the rotations' frame indices then `1:K`) is written per frame index `t` as plain numbers,
  `{"t": k, "gain": [g_R, g_G, g_B]}`: no IO body holds a gain. Its validator (`validate`, the readers and the bytes
  before every write) composes the three bodies' tables: `_TRAJECTORY_BODY` is the trajectory file's table without
  its schema and declarations (the trajectory kind's own table is now built from it; the same checks). A matrix stored
  as rows is written and read by one pair of private helpers (`_matrix_rows`, `_rows_matrix`: the vignetting and light
  bodies' and the gains'; the same bytes). A panorama has no VisualGeometryToolkitCore type of its own, so its value is
  the NamedTuple of the four VGC values, through a pair of verbs as the calibration manifest's
  (`save_manifest`/`load_manifest`).
- **`PointFrame` in the detection codec** (`json_value` / `from_json`; VisualGeometryToolkitFeatures' Förstner
  detections, `Attributed{Uncertain{PointFrame}}`): the family's 2-DOF frame, `{"center": [x, y]}`, plain pixels, and an
  uncertain one's 2×2 covariance under `covariance` on the leaves an uncertain point (`Uncertain{Point2}`, a
  `vgio/target_points2d` point's `xy` and `covariance`) is written with: rows, `{"diagonal": […]}` or
  `{"isotropic": λ}`, the storage it holds; `null` when not finite (Förstner's unclassified window). One encoding of a
  point and its covariance. A frame object with a `center` alone reads as a `PointFrame` (it was refused before: a
  `Disc` without `σ`); a frame with any other key reads as before. A point frame's covariance under the other frames'
  `cov`/`cov_size` is refused; a covariance object keyed by Symbol or a NamedTuple (a record built in memory) reads as
  a parsed one. A Float32 frame is written
  exactly and reads back as the same numbers in Float64; metadata read as parsed (a Symbol as a string, a `Point2` as
  an array), as for every frame.

## 0.9.3 (unreleased)

A patch: no API change.

- **Julia 1.13** (the owner's ruling of 2026-11-13: the whole stack requires 1.13): `[compat] julia = "1.13"` in the
  package and in every environment of its workspace; CI runs 1.13 only.
- **Every `[compat]` floor raised to the gated resolution** (the owner's ruling of 2026-11-13): a stack dependency at
  its registry latest or its in-wave version, a third-party one at the version the release gate resolved (a floor
  only, the semver upper bound kept); the monorepo's Downgrade workflow is deleted.
- **Internal: the private `_json`, a forward to `JSON.json`, is deleted** (the owner's no-shim order); its callers
  (the exporters' sorted JSON, the JSONL writer) call `JSON.json` directly. The same bytes.

## 0.9.2 (unreleased)

### Fixed

- **An old grid body embedded in a record reads.** `camera_from_json` (both forms) took any body with a `type` for
  the current non-central body, so the old grid bodies (`"type": "CentralGenericModel"` or
  `"NoncentralGenericModel"`, `direction_grid`, `point_grid`, `present`, `nominal_intrinsics`, `domain`) that
  RadiometricCamera's `rc/calibration_state/v1` and `rc/radiometric_camera/v1` store as their camera failed with
  `KeyError: key "spline" not found`. They now read as the camera they migrate to, through the one conversion an old
  grid file (`vgio/generic_camera/v2`/`v3`) and an old rig sensor take: a central one as a `CameraModel` with a
  `SplineLens`, a non-central one as a `NoncentralSplineModel` (its line points in the enclosing record's length
  unit), the domain the lens coverage; bit for bit the camera the whole-file migration of the same body gives. An
  old grid body is read in the colmap pixel frame, the frame of every old grid body, whatever frame the call names.

## 0.9.1 (2026-11-12)

Additive patch: public names for two private functions a downstream package (RadiometricCamera) called by their
private names; behaviour unchanged, the private names gone (no alias).

- **`with_provenance(body, provenance)`, public** (was `_with_provenance`): a record body with the writer's
  free-form provenance appended (the body itself when it is empty), as every `save` stores it; for a kind of another
  package written through `write_record`.
- **`metres(x, u::Units)`, public** (was `_metres`): a file number in the unit `u` as plain metres, `read_length`
  stripped (decimal-exact for a power-of-ten unit).

## 0.9.0 (2026-11-12)

On VisualGeometryToolkitCore 0.9 (a bounded camera's lens coverage).

- **`vgio/calibration/v2`: a manifest's model names the coefficients held, `"fixed"`** (VisualGeometryToolkitCore's
  `LensSpec`, the owner's ruling). A `vgio/calibration/v1` manifest is read through its version step: its model's
  `"free"` (the coefficients moved) becomes the complement `"fixed"` within the lens's `parameter_names`, the same
  LensSpec; it is never rewritten on disk, and `save_manifest` writes v2.
- **The exporters' SplineLens refusal names `approximate_camera`**: a SplineLens camera has no OpenCV/COLMAP form,
  and the message now points at `VisualGeometryToolkitEstimation.approximate_camera(KannalaBrandt{4}, camera, region)`
  (Estimation 0.9's `fit_camera` is linear only; its approximation from no guess is `approximate_camera`).

- **The 2026-09 hand-eye record reads** (owner ruling 2026-11-11): a `vgio/transforms/v2` file of the one layout
  bmvc2026's hand-eye writer wrote for CaliBlobs icra2026's motion-capture runs — `camera_rig → camera_optical`, then
  one `printed_board_<id>` or `scene_<c>` → `board_rig` per marker — reads through a version step
  (`migrate_schema(::Val{Symbol("vgio/transforms/v2")}, tree)`) as the frames the current writer names
  (`body:camera_rig`, `camera_optical`, `target:<id>`, `target:scene_<c>`, `body:board_rig`), every number as it
  stands. Saving writes `vgio/transforms/v4`. Any other v2 file is refused as before (its names are free strings).
- **CaliBlobs' 2026-09 track segment reads** (owner ruling 2026-11-11, Option A): a `vgio/trajectory/v2` file of the
  layout CaliBlobs icra2026's motion-capture runs wrote (`track:<s>` → `camera`, the frames' images and the segment's
  `component` in its provenance) reads through a version step as `target:scene_<c>` → `camera_optical` (the gauge
  named by its component, as the run's hand-eye record names it; v2 recorded no gauge board), each frame with its
  image, every pose as it stands. Saving writes `vgio/trajectory/v4`. Any other v2 trajectory is refused as before.

- **A radial vignetting body states a non-linear chart**: `vgio/vignetting/v1`'s `radial` body carries
  `"chart": "projective"` for a profile on the projective chart (VisualGeometryToolkitCore's
  `RadialVignetting(…; chart)`), so it reads back as itself. A linear profile's body has no `chart`, byte for byte the
  body IO 0.8 writes and reads (its validator refuses an unknown key under the same schema string), as the camera
  body's `pitch` is absent for a bare extent; a body stating `"chart": "linear"` reads too.

- **`load` and `save` are contract generics** (`CONTRACT_GENERICS = (migrate_schema, load, save)`): a package whose own
  kinds are files adds `load(::Type{<:T}, path)` and `save(path, x::T)` methods for its types (BlobBoards' boards and
  patterns), so every kind of the stack is read and written through the two verbs. The kinds guide states the
  extension point.

- **New: `Record`, `snap_integer`, `MATRIX_LAYOUT`** (public, not exported): what a lift reads (a parsed JSON object
  or a NamedTuple, read by property access; was `_Record`), a file number as a record writes it (an integral value as
  an `Int`; `Integer` and `Rational` methods beside the float one; was `_snap_integer`) and the matrix layout a record
  declares (`"rows"`; was `_MATRIX_LAYOUT`). BlobBoards' lifts and CaliBlobs' session record restated them. A `Bool`
  is not a number and is returned unchanged (`snap_integer(true) === true`, was `1`), and an integer past `Int`'s range
  (a large `UInt64`, a `BigInt`) is kept as it is (was an `InexactError`).

- **Internal: a stored grid's calibrated area is read as a `Rect`** (from its inclusive pixel bounds) and its size as a
  `Size2`, the one spelling each that Core's SplineLens constructors now take. Values unchanged.
- **Internal: an old grid body's missing K is detected by Core's `has_spline_gauge`**, not by matching the text of
  Core's refusal, and a K given to `load(…; intrinsics)` is written into the parsed record directly (the record was
  re-serialized to JSON and parsed again). The refusal's wording is IO's own; behaviour unchanged.
- **Internal: one lowering, one spline-lattice reader, a body by dispatch.** The lens record's `_plain` was `_lower`
  under another name (gone); both spline lens schemas read a record's grid size, present runs and area through one
  `_lattice_from_json`; a bounded camera's model body is `_model_body` by the model's type (was an `isa` branch over
  `_camera_body` and `_noncentral_body`). Records unchanged.
- **Breaking: the COLMAP database's raw matches are `raw_matches(cdb, i, j)`** (was `matches`), beside
  `verified_matches`. `matches` is VisualGeometryToolkitCore's plot of matched points; one public name had two meanings.
  Three private helpers that shared a name with Core's are renamed after what they do (`_CheckedSpec`, `_K_SPEC`,
  `_export_stamps`), and the frame pair of a pose is Core's `map_frames` (the copy here is deleted).
- **New: the public camera bodies of a bounded camera and of a non-central grid camera.**
  `camera_json(camera::BoundedCamera, frame; length_unit)` is the body a camera store's entry, a rig sensor and the
  non-central record embed — the model's body, the sensor's pitch and the lens coverage (which `camera_json` of a
  `CameraModel` does not carry) — and `camera_from_json(BoundedCamera, body, frame; length_unit)` reads it back,
  checked against its table. `camera_json(model::NoncentralSplineModel, extent, frame; length_unit)` is the non-central
  body, and `camera_from_json(body, frame; length_unit)` reads either kind's `(model, extent)`. The store, the rig and
  the non-central record write and read through these one implementation.

- A stored camera's `BoundedCamera` and a loaded target's geometry are read with Core's `value_of` (the private
  `_bounded` is gone); nothing a caller sees changes.

- **Breaking: a target's placement reads back as Core's `SimilarityMap{3}`** (scale the chart's side, the identity
  rotation, the translation `(origin, 0)`, plain metres), formerly a `ChartPlacement` with lengths; the record keeps its
  `"placement": {"origin", "side"}` keys, so every file reads as before. Writing a placed target without lengths
  (no unit form: its placement's numbers would be read as metres) is an `ArgumentError`.
- **Breaking: an old grid file whose lattice has no complete 4 × 4 window at the gauge's pixel, and no
  `nominal_intrinsics`, is refused** (Core's gauge: no scale to derive K from), where 0.8 loaded it; supply K with
  the new keyword `load(BoundedCamera, path; intrinsics = K)` (also `load(Dict{Symbol, BoundedCamera}, …)` and
  `load(CameraModel, …)`; an old rig's grid sensors take one per sensor id, `load(Rig, path; intrinsics =
  Dict(:id => K))`), used only when the record holds no K (a record that holds one refuses it); the file is
  never edited. With a stored nominal pinhole it loads as before.
- **Breaking: the OpenCV calibration JSON declares its pixel frame under `pixel_frame`**: `save_opencv_calibration`
  writes `"pixel_frame"`; `load_opencv_calibration` reads it, and also the legacy key of files written before 0.9
  (never both: an `ArgumentError`); a file on disk is never rewritten. Every caller of Core's `CameraModel(K; …)`
  calls it with `pixel_frame` (formerly `image_origin`).
- **Breaking: `vgio/cameras/v5`**: a stored camera may carry an optional `lens_coverage` — `{"circle": [cx, cy, r]}`,
  `{"ellipse": [cx, cy, a, b, θ]}` or `{"rect": [x, y, w, h]}` (a letterboxed or padded image), pixels in the store's
  pixel frame, moved into the canonical frame on read as K's principal point is — read back as its `lens_coverage`;
  absent, the whole sensor is covered. A v4 store reads through its migration (its schema line alone; one that
  already holds a `lens_coverage` was not written by v4 and is refused), with the whole sensor covered; `save` writes
  v5. `JSON.lower`/`lift` pairs for `Circle` and `Rect2` join the `Ellipse` one.
- **Breaking: the spline lens (VisualGeometryToolkitCore 0.9 folds the central grid camera into `CameraModel` as a
  `SplineLens`).** A SplineLens camera is stored as any camera, in `vgio/cameras/v5`: its camera body's `lens` is
  `{"spline": {"area", "grid_size", "present"?, "controls", "forward"?}}` — the backward spline over the K-normalized
  plane, the held nodes as runs per lattice row and their controls row by row, the forward spline exactly when it has
  been fitted (by Estimation's `fit_camera(SplineLens, …)`; a 0.8 `SplineProjection`'s spline is never stored as one:
  its chart is about another ray — refit it) — and K is the body's own (a gauge, skew 0). It reads back bit for bit,
  and moves between pixel frames by its K alone.
- **A stored spline camera's K is refused unless it is a skew-0 gauge** — a `{"spline": …}` lens in a camera store or a
  rig sensor, and a non-central record — by Core's one check of a spline camera's K, when the camera is built (the
  non-central record's own copy of the check is gone). A skewed spline lens record once loaded silently.
- **Breaking: `vgio/noncentral_spline/v1`** — the old grid kind `vgio/generic_camera` renamed after its `type` token
  (its v4 was never released) — holds the non-central grid camera alone, a
  `BoundedCamera{<:NoncentralSplineModel}`: `type` "noncentral_spline" (a token of the format, not a Julia type name), the extent, K and
  `{"spline": {"area", "grid_size", "present"?, "directions", "points"}}` (points in `length_unit`), with an optional
  `pitch` and `lens_coverage`; `save(path, camera)`, `load(BoundedCamera, path)`. A record naming the central type is
  refused, pointing at the read below.
- **Old grid files are read, never rewritten** (owner, 2026-11-09): a central `vgio/generic_camera/v2` or `v3` file
  reads as the camera store of its one camera, named after the file's basename (`fisheye_14mm.json` →
  `:fisheye_14mm`) — `load(BoundedCamera, path)` — K its `nominal_intrinsics` (skew 0) else the lattice's gauge, its
  `domain` the camera's lens coverage; a non-central one reads through its step to `vgio/noncentral_spline/v1`. `vgio_migrate` on a central
  one writes a NEW file, the `vgio/cameras/v5` record of its camera at `<stem>.camera.json` beside it, the input
  byte for byte untouched (an existing output, or `out == path`, is an `ArgumentError` naming the path);
  on a non-central one writes its `vgio/noncentral_spline/v1` record to a new `<stem>.noncentral.json` under the same
  rule; `vgio_migrate_tree` does the same for each, in place or not (a rerun finds the output current). Every pixel backprojects as the old models did (the old reader's values,
  `test/fixtures/spline_lens_golden_io.jl`).
- **Breaking: `vgio/rig/v9`**: a sensor's camera body carries its `lens_coverage` (a camera store's form, in the rig's
  pixel frame), which `save` used to refuse; a v8 sensor's old grid body becomes its SplineLens camera's body or the
  non-central body. A rig of a v5–v8 version holding a grid sensor reports the identity its version minted (its old
  identity tree) as its `old_ids`. Every rig sensor is a `BoundedCamera`, a grid camera's included; a grid sensor
  is no longer bound to the COLMAP pixel frame.
- Schöps' `intrinsics0.yaml` reads through `load(BoundedCamera, path; file_unit)`: a central model as a SplineLens
  camera, a non-central one as a `NoncentralSplineModel`, K the lattice's gauge.
- `load(CameraModel, path)` refuses a camera whose lens coverage is not its whole sensor, rather than drop it.
- The exporters to OpenCV and COLMAP (`opencv_parameters`, `colmap_camera`/`colmap_cameras`,
  `save_opencv_calibration`) refuse a SplineLens camera with one message: it has no OpenCV/COLMAP form.
- Removed: `load(CentralGenericModel, path)`, `load(NoncentralGenericModel, path)`, `save(path, m)` of a grid model
  (VisualGeometryToolkitCore 0.9 retired both types); the identity tree's `grid_model` form of a grid sensor (a
  SplineLens sensor is identified by its lens record, a non-central one by its `noncentral_spline` record).

## 0.8.0 (2026-11-09)

On VisualGeometryToolkitCore 0.8 (its `RadialHomography{T, N}`, `TargetHomographies` and
`PLANAR_MAP_TAGS` are this release's records' types); nothing of IO's own is removed.

- **New kind `vgio/target_homographies/v1`** (`save`, `load(TargetHomographies, path)`,
  `load(TargetHomographies{F}, path)`): per frame, each target's plane (mm) to
  pixel `HomographyMap`, against the camera the frame's `sensor` names, before
  its lens (VGC's `radial_homography(camera, H)` pairs them, for a projective
  camera and for a metric one with `fx == fy` and no skew). The pixel frame is
  the value's type; `targets` are the `content_id`s its ids resolve in. Each
  homography is ONE `JSON.lower` / `JSON.lift(::VgioStyle, …)` pair on the
  parametric record — `{"type": "homography_map", "parameters": [h11 … h33]}`,
  VGC's parameter protocol of a `HomographyMap` (nine entries row-major,
  canonical: unit Frobenius norm, `h33 ≥ 0`) — and an `Uncertain` one's 8×8
  `covariance` in the `HomographyManifold8` chart, in the storage it holds. Its
  frames are given by where it sits. The minimal-form rule (style.jl) names it.
- **`content_id` of a single unposed target** (a `vgio/target` path, an
  `AbstractTarget`, or an `Attributed` one): the SHA-256 of its `target` record,
  distinct from every rig's. A `PosedTarget` is an `ArgumentError`.
- **`target_detections` names single targets** (no new version): its `targets`
  may be the content id of a single unposed target (`vgio/target/v5`) as well
  as a rig's; the reader always took any content id, so a released reader reads
  such a file as written. `vgio_migrate_tree` resolves a measurement's ids
  against the tree's current single target files as well as its rigs (0.6.0
  logged such a file `FAILED`), and the manifest checks a `target_detections`
  file's targets like the other measurements'.
- **`vgio_migrate_tree` leaves every measurement file** (`target_points2d`, `target_points3d`,
  `target_detections`, any version) to its re-pointing step, which rewrites an earlier version as the
  current one. 0.6.0 migrated an earlier one by its file form in the first loop, so with `in_place = false`
  a file naming a stale rig id kept that id in its `<stem>.migrated.json` and the second loop found it
  "already re-pointed" (a test pins it now; checked against 0.6.0's order).
- **New kind `vgio/calibration/v1`, the manifest** (`save_manifest(dir, files;
  kind, model, metrics, provenance)`, `load_manifest(dir)`): one
  `calibration.json` binding a result's record files by SHA-256, each with its
  record schema, its `role` (`"authority"` or `"derived"`) and, for a derived
  file, `derived_from`. `kind` is `"metric"`, `"projective"` or `"image"`;
  `model` is an optional `CameraModelSpec`, written on `VgioStyle` as VGC's
  `toml_value` table and lifted by VGC's reader. A load refuses a changed file by
  name, and a `target_detections` / `target_homographies` / `target_points2d` file naming a targets
  identity or a rig target the listed target and rig files do not hold. A
  measurement names a single target by its `reference`, or by its content id
  when it has none; a rig's target by its id. Written by the kind's own writer
  and reader (`_write_store`, `_read_store`) in a `write_staged` directory, so a
  refused manifest leaves nothing at `calibration.json`.
- **Manifest refusals**: a `kind` of `"image"` listing a `trajectory` or
  `target_poses` record; `./a.json` and `a.json` as two entries of one file; a
  listed file that is a symlink resolving outside the manifest's directory.
  A malformed `.toml` file given to `vgio_migrate` (or read for its schema) is an
  `ArgumentError` naming the path, not a `TOML.ParserError`.
- **`vgio_migrate` rewrites a `.toml` record** whose schema has a
  `migrate_schema(::Val, tree)` step and no file form (a schema owner's config):
  parse, the steps, `TOML.print`, and a verified read-back (the same tree, types
  included, or an `ArgumentError`). Comments are dropped: when the file has any
  `#` (a comment line or a trailing comment; a `#` inside a string also counts,
  conservatively) the result's `comments_dropped` is `true` and a `@warn` says
  so; a file without one migrates silently.
- The Schöps YAML decimal reader binds its exponent capture once (a JET report on Julia 1.13).

## 0.7.0 (2026-11-07)

- **Breaking: `sha256_hex` is VisualGeometryToolkitCore's** (public there, with its new byte-vector and stream forms;
  a file's digest is `open(sha256_hex, path)`), so a package below IO (VisualGeometryToolkitFeatures) reads the
  same digest; IO no longer defines or exports it, and drops its SHA dependency. Migration:
  `VgtkIO.sha256_hex(x)` → `VgtkCore.sha256_hex(x)` (same value).
- **`same_value(a, b; length_ulps = 2)` (public)**, the typed-record comparison every migration verifies with
  (formerly the private `_same_value`): a length within `length_ulps` ulp of its metre value, every other leaf bit
  for bit; `length_ulps = 0` is exact everywhere (BlobBoards' board migration check). Two leaves it compared loosely
  now differ: two quantities of different numeric types (`3m` against `3.0m`), and a `Type` (compared by
  `isequal`, not field by field).
- **Named blurs as a body**: `JSON.lower(::VgioStyle, ::AbstractDict{Symbol, <:GaussianBlur})` and
  `JSON.lift(::VgioStyle, Dict{Symbol, GaussianBlur}, body)`, the `blurs` list of a `vgio/blur/v1` file (one block per
  blur, in name order; the lift refuses a repeated name), which `save`/`load` now call and a record of another kind
  nests (RadiometricCamera's per-channel in-focus blur). No file changes.
- The `vgio/vignetting/v1` body's `type` is read and written through VisualGeometryToolkitCore's `VIGNETTING_TAGS`
  (`tensor_product`, `radial`, `log`): the same strings, so no file changes; an unknown type is refused naming the
  registry's tags.

## 0.6.0 (2026-11-06)

- **`read_record(io::IO)`**: a record from JSON text (BlobBoards' `rebuild_board` takes a board's JSON as text),
  the same parse, version steps and refusals as `read_record(path)`. A schema owner's step that refuses a record
  (an `ArgumentError`, or a key its version always held missing) is an `ArgumentError` naming the file (or "the
  JSON text") and its schema, as the native kinds' readers name theirs.
- **One serializer, `VgioStyle` (public).** Every VisualGeometryToolkitCore value a record embeds is written by one
  `JSON.lower(::VgioStyle, x)` method and read by one `JSON.lift(::VgioStyle, T, record)` method (StructUtils' hooks,
  through JSON.jl's public names), on IO's own style, `VgioStyle <: JSON.JSONStyle`, which carries the file's
  `length_unit` and `pixel_frame`: a pose (`EuclideanMap{3}`, `Uncertain` too), a `CameraModel` (its K and lens), a
  generic grid model, a `PointTarget` or `PlanarTarget` body (`JSON.lift(style, AbstractTarget, record; resolve)`), an
  `AbstractTargetLayout` and an `Ellipse`. A target's calibration is part of its body and has no `lower` of its own (one
  on VGC's `TargetCalibration` union would claim every planar `EuclideanMap` left in a record). No method lands on
  those functions for another style, and there is no global `JSON.lower(x)`. Every writer serializes on its own file's
  style, `JSON.json(body; style = VgioStyle(…))` (a required argument of the one write path), so a value left in a body
  is lowered in the unit and pixel frame the file declares; a reader is parse → `migrate_record` → validate → `lift`.
  A parametric record with more or fewer parameters than its kind is an `ArgumentError` naming the tag, its kind's
  count and the record's.
- **The parametric record.** A target calibration kind's `{"type": tag, ["nodes": …], ["parameters": …]}` is written
  generically: the tag from `TARGET_CALIBRATION_TAGS`, the parameters VGC's `parameter_vector` (its lengths, by
  `length_mask`, through the decimal-exact shift), `parameters` omitted for a kind with none (`rigid`); it is read back
  by `with_parameters` on the kind's prototype, and a thin-plate kind (its nodes are structure, its values read back
  unprojected) by its constructor. A layout is the keyed record of its fields, read back by its keyword constructor.
  The per-kind writers and readers are gone.
- **One encoder per minimal form.** A K's five numbers (`fx, fy, cx, cy, skew`) and an ellipse's
  (`[cx, cy, a, b, θ]`) are written in one place each, for the camera body, a generic model's `nominal_intrinsics` and
  `domain`, and the rig identity tree, which now reads a generic model off the writer's own body; a board is a
  rectangle of the design chart, written as the canvas's are.
- **No file changes.** Every kind writes the same bytes as before (every test fixture, and each of the ~11,800 files
  and ~10,000 identity trees the test suite writes, written with the old and the new code and compared), no content
  identity moves, and no schema version moves. The lens record stays VisualGeometryToolkitCore's `lens_record`: it
  already is the generic structure-and-coefficients record (type tags and coefficient arrays, read by
  `lens_from_record`), and a `{"type", "parameters"}` lens would need that structure under another key and a new
  cameras and rig version, removing no code.
- `pose_json`/`pose_from_json`, `camera_json`/`camera_from_json` and `target_json`/`target_from_json` keep their
  signatures; each is the style's `lower`/`lift` for the unit or pixel frame it is given. The readers take a record read
  by property access, a parsed `JSON.Object` or a `NamedTuple` (`camera_from_json(camera_json(…))` round-trips in
  memory); a `Dict` (no property access) is a `TypeError` at the call.

- **The covariance storage (new versions).** A covariance is written in the storage its value's `CovMat` holds — rows
  (full, as before), `{"diagonal": […]}` or `{"isotropic": λ}` — and read back as that storage; an isotropic one over a
  pose's angles and lengths is written as its diagonal. Every kind that carries a covariance moved up a version:
  `target_detections` v2, `target_points2d` v2, `target_points3d` v2, `target_poses` v2, `trajectory` v4, `transforms`
  v4, `target` v5, `rig` v8. An earlier file reads through its version step (its covariances are rows; only the schema
  is renamed) and `vgio_migrate` rewrites it; a rig's identity does not change. Fixtures of each replaced version under
  `test/fixtures/old/`.
- **New kinds, a radiometric camera's values:** `vgio/vignetting/v1` (`TensorProductVignetting` with its knots stated,
  `RadialVignetting`, `LogVignetting`; COLMAP pixels; rebuilt bit for bit), `vgio/environment_light/v1` (an
  `EnvironmentLight` of a `SphericalHarmonicMap`: centre and radius in `length_unit`, a plain light refused; the basis
  convention stated) and `vgio/blur/v1` (name → `GaussianBlur`, each one's `covariance` — the blur is the density
  `N(0, Σ)` — in the storage it holds and in the unit its block states, `"px^2"` on a sensor or `length_unit` squared
  on a print by IO's length rule: a decimal variance reads back exactly, a variance computed in code within an ulp;
  the unit is recorded, the blur's frame tag is not). The three bodies are VGC values on `VgioStyle`, so another package's record can nest
  them: `JSON.lower(style, x)` and `JSON.lift(style, AbstractVignetting, record)`, `JSON.lift(style, EnvironmentLight,
  record)` (centre and radius in the style's length unit) and `JSON.lift(style, GaussianBlur, record)` (`{"unit",
  "covariance"}`: the lift reads the stated unit, px² as plain numbers and a length² as m² quantities); the kinds'
  save and load go through them.
- A target calibration's covariance and a point target's point covariances take the three storage forms too.
- Requires the VisualGeometryToolkitCore whose `CovMat{N, T, M, C}` holds a static matrix (`ScaledIdentity`), with
  `TensorProductVignetting(knots_x, knots_y, P; degree)` and `radius` public.

## 0.5.3 (2026-11-05)

- Requires VisualGeometryToolkitCore 0.5.7 (compat floor raised).

- **`vgio/target_detections/v1`**, VisualGeometryToolkitCore 0.5.7's
  `TargetDetections`: `save(path, td; length_unit = mm, provenance)` and
  `load(TargetDetections, path)`. Per frame (its stamps), per target, the
  point `index` array (1-based, `point_index_base`), the `points`, a
  `covariance` per point iff the points are `Uncertain` (px² as they are;
  3D in `length_unit²` through `write_length`/`read_length`), and the
  `weights` column where the set has one (the only column the kind holds; a
  set with another is refused). A pixel file declares `pixel_frame` and
  requires every frame's `image` and `sensor` and a `targets` identity; a 3D
  file declares `frame` and `length_unit`, requires every frame's `sensor`,
  and refuses plain points (`p .* m`). `payload` reserved and refused, as for
  every kind.
- **`load(TargetDetections, path)` reads a `vgio/target_points2d/v1` or
  `vgio/target_points3d/v1` file**, converted, except a file with a
  (target, index) twice in one frame or with plain and `Uncertain` points
  mixed, which those kinds allow: refused with an `ArgumentError` naming the
  path, frame, target and index, and still read by `load(TargetPoints2D/3D,
  path)`. `load(TargetPoints2D/3D, …)` and their writers are unchanged. `vgio_migrate_tree` and the re-pointing
  of a migrated rig's measurement files handle a `target_detections` file
  as the other measurement kinds.
- **File names** (docs, "Kinds and the I/O Surface"): the stem is the kind,
  the suffix what tells copies apart (`target_detections_<sensor>.json`,
  `target_poses_<sensor>.json`, `trajectory_<body>.json`,
  `targets_<rig>.json`, `cameras.json`), never a timestamp; loaders read
  `schema`, never the name, and published files keep theirs.
- Requires VisualGeometryToolkitCore 0.5.7 (the compat floor is raised with
  Core's version bump at the release: Core's Project.toml is still 0.5.6).

- **`vgio/target/v4` and `vgio/rig/v7`**: a planar target may state its design
  by its `layout` — VisualGeometryToolkitCore's `AprilGrid` or `SchoepsPattern`,
  the record's `type` the layout's tag in `TARGET_LAYOUT_TAGS` (`april_grid`,
  `schoeps_pattern`), every key written (the tag family, the first id, the star
  segments, each Schöps tag's id), lengths in the file's `length_unit` through
  `write_length`/`read_length` — instead of its `reference` or its `nominal`
  points; a body states exactly one of the three. A target built with
  `PlanarTarget(layout; …)` (VGC records it, `layout(t)`) is written by its
  layout and reads back the same target, its points VGC's from the layout.
- **`content_id` does not move**: a layout target enters the identity tree by
  its points, as a nominal one, so a layout file and a nominal file of the
  same design name one target, and every rig without a layout keeps its id.
- **`vgio/target/v3` and `vgio/rig/v6` keep loading**, through their version
  steps (a v3/v6 body is a v4/v7 one as it stands; only the schema changes),
  and `vgio_migrate` rewrites them; a rig's migration reports its id
  unchanged. The writers write v4 and v7 only.
- **The tools' own layout files load directly**, through the typed `load` of
  the target they define (`load(PlanarTarget, path)`, new, and
  `load(AbstractTarget, path)`; the form is told from the content): Schöps et
  al.'s pattern YAML (`create_calibration_pattern.py`) as
  `PlanarTarget(SchoepsPattern(…); canvas)`, its `page` the canvas (lower-left
  corner at `(−pattern_start_x, pattern_end_y − height)` in the design chart;
  the pattern rectangle checked against the layout; no board, which the file
  does not state), and Kalibr's `aprilgrid` target YAML as
  `PlanarTarget(AprilGrid(…))`, its `tagSpacing` ratio read as the gap
  `tagSize · tagSpacing` — the exact product of the two decimals, rounded once
  (0.088 · 0.3 is 26.4 mm, as a file's 26.4 reads). Either saves as a
  `layout` record. Both read YAML comments (a `#` at a line's start or after
  whitespace, outside quotes: Kalibr's stock files carry them), skip a UTF-8
  byte-order mark (the Schöps intrinsics YAML too), and take a list's items at
  column 0 under their key (PyYAML's default dump) as well as indented.
- `vgio_migrate`'s rig identities (`_old_rig_ids`) match rig v4, v5 and v6 by
  name and refuse any other version, so a future identity-changing step must
  state its own.
- Compat: VisualGeometryToolkitCore 0.5.7 (`AbstractTargetLayout`, `layout`,
  `TARGET_LAYOUT_TAGS`).

## 0.5.2 (2026-11-04)

- **`vgio/generic_camera/v3`**: a grid model's held nodes (VisualGeometryToolkitCore
  0.5.4's `present_nodes`) as `present`, runs per lattice row
  (`[[row, [[col_lo, col_hi], …]], …]`, 0-based, inclusive; any shape, holes
  included), and its grids over those nodes only, row-major; written only for a
  model that does not hold every node (a record without it holds every node).
  A model reads back with its mask and NaN in its absent slots, which no
  evaluation reads. The writer writes v3 only.
- **`vgio/generic_camera/v2` keeps loading**, through its version step (a v2
  record is a v3 one that holds every node: only the schema changes), and
  `vgio_migrate` rewrites it.
- **rig/v6 is unchanged**: a generic sensor's body carries `present` the same
  way, so every rig written before reads, writes and is identified
  (`content_id`) as before; a masked model's identity names its held nodes.
- **New kind `vgio/capture_settings/v1`** (`save`, `load(CaptureSettings, path)`):
  per frame index the exposure (time in seconds, f-number, ISO) and the
  nominal lens settings (focal length, focus distance where known) in the
  declared `length_unit`, and the body and lens identities, each with its
  source (`"exif"` or `"config"`; a config-stated lens may keep the EXIF claim
  it overrode). In memory `Attributed(cs, (; identity_sources[, exif_lens]))`.
- **A calibration block may state its `device`** (`{"body": {…}, "lens": {…}}`,
  each a `DeviceIdentity`): the hardware a camera's calibration was made for.
  Additive: every cameras/v4 file without it reads as before.
- Compat: VisualGeometryToolkitCore 0.5.4.

## 0.5.1 (2026-11-04)

Every earlier schema version a published file holds is read again. A reader
that meets one migrates it in memory, version by version, to its kind's
current record and reads that; the writers write only the current version.
The reason: every schema change had forced a re-upload of the published data
(Zenodo, Hugging Face; multi-GB archives), and a published file must keep
loading.

- **Read on load**: `vgio/cameras/v1`, `v2` and `v3`; `vgio/target/v1` and
  `v2`; `vgio/rig/v4` and `v5` (before: refused, naming `vgio_migrate`). A load
  is silent; an `@debug` names the version migrated. `content_id` of an old rig
  file is the identity of the value it loads as, which is its migrated file's;
  `validate` checks an old file as the record it migrates to.
- **One step per version, shared.** `migrate_schema(::Val{schema}, tree)`, the
  extension point's new in-memory form, takes a parsed record of `schema` to the
  next version's record; `migrate_record(tree)` (new, public) runs the steps
  until the record is current. The readers and `vgio_migrate`, which still
  rewrites a file (verified, staged, renamed into place), run the same steps. A
  schema's owner adds the steps of its own kinds and calls `migrate_record` in
  its reader; `migrate_schema(::Val{schema}, src, dst)`, the file form, stays
  the owner's migration for `vgio_migrate`.
- **cameras v1 and v2 restored** (VisualGeometryIo's v1 reader and v2 lens
  table): v1's per-camera records (each in its own `pixel_chart`) and positional
  lens parameters, v2's named ones, as VGC's lens families — BrownConrady as
  `opencv_lens` of OpenCV's shortest vector holding its non-zero coefficients,
  KannalaBrandt, DoubleSphere, Scaramuzza, the division and RationalRadial
  models, and the pinhole and EquidistantFisheye lenses, each the same map (the
  tests check each against VGC 0.x's formula). v1's top-level metadata becomes
  the provenance.
- **A version step refuses a record its version did not write** (a current
  record relabeled old: a v1/v4 target holding `calibration` or `reference`, a
  v2/v5 `composition`, a v3/v5 lens `compose`), as the readers refused a later
  key before.
- **Measurements naming an old rig**: `save_correspondences` resolves the
  identity a v4 rig file (or a v5 one whose affine calibration became its
  factors) was named by against that file.
- Still refused, by name: transforms and trajectory v1/v2 (free-form frame
  names, which have no typed successor), the retired kinds (`observations/v2`,
  `point_observations/v1`, `targets/v2`, `rig/v3`, `session/v3`), and `rig`
  v1/v2 and `generic_camera/v1`, which no published file holds.

## 0.5.0 (2026-11-04)

Breaking: the target and rig records bump with VisualGeometryToolkitCore
0.5's composition (CoordinateTransformations' `∘`) and its gauge-free target
calibration.

- **`vgio/target/v3` and `vgio/rig/v6`.** The calibration kinds are VGC 0.5's:
  new leaf records `euclidean` (a planar `EuclideanMap`, `[angle, tx, ty]`,
  the translation in the file's unit; the angle the one VGC's member stores,
  its `Angle2d`'s, written as it is and read back as an `Angle2d`, so value →
  file → value is exact — no search for an angle that rebuilds a matrix),
  `scale` (`[log_scale]`), `aspect` (`[a1]`) and
  `skew` (`[u12]`), the last three dimensionless; `thin_plate_spline` and
  `height_field` hold pure bending, and a record whose values carry an affine
  term is refused (VGC's constructor would move them). A composition — 2 to 6
  kinds in the canonical order `HeightField ∘ ThinPlateSpline ∘ EuclideanMap
  ∘ Scale ∘ Aspect ∘ Skew`, any left out — is written flat by its structure,
  `{"type": "composition", "compose": [outer, …, inner]}`, in CT's order (the
  outer map first), its covariance over the concatenated parameters in that
  order, and read back right-associated; v2/v5's
  `{"type": "calibration_chain", "members": […]}` listed them in application
  order. The key changed with the order, so the retired form in a current
  record is refused by name (an `ArgumentError` naming `vgio_migrate`), never
  read in the new order. The `"affine"` kind (CT's `AffineMap`) is retired:
  refused by name, naming its factors `EuclideanMap ∘ Scale ∘ Aspect ∘ Skew`
  and `vgio_migrate`. A calibration without lengths (the dimensionless
  factors) is written whatever its form; one with lengths must be physical.
- **A planar target's chart placement** (VGC's `ChartPlacement`): an optional
  `"placement": {"origin": [u, v], "side": s}` beside `board` and `canvas`,
  lengths in the file's unit (decimal-exact), refused on a points target. A
  placed target's calibration acts in the board's dimensionless chart, so its
  record — nodes, parameters, covariance — is plain chart numbers, written and
  read bit for bit in any unit. The placement enters the `content_id` tree
  (origin and side in metres). A body without one reads as before.
- **`vgio/cameras/v4`, and `vgio/rig/v6`'s sensors**: a lens's distortion
  stages in sequence (CT's `∘`) are listed in the lens record's `"compose"`
  outer first (the key a composed calibration lists its members under); v3/v5
  listed them under `"chain"` in application order, and a `"chain"` in a
  current record is refused naming `vgio_migrate`. `vgio_migrate` converts a
  v3 store (and a v4 or v5 rig's sensors with its targets). OpenCV's 14-coefficient lens is `Tilt ∘ Additive` and COLMAP's
  `RAD_TAN_THIN_PRISM_FISHEYE` `Additive ∘ Radial` in `opencv_lens` and the
  COLMAP assembly; the exported coefficients and COLMAP parameters are
  unchanged.
- **`vgio_migrate` converts `vgio/target/v2` and `vgio/rig/v5`** (reversing a
  chain's members and permuting its covariance). An affine calibration
  becomes its Iwasawa factors (A = Q·T by QR, det A > 0 required: ϑ =
  atan(Q₂₁, Q₁₁), log s = ½ log(t₁₁ t₂₂), a₁ = ½ log(t₁₁/t₂₂), u₁₂ = t₁₂/t₁₁),
  the same map, its covariance through the factorization's Jacobian; in a
  chain it is replaced by the four in its place. A chain with no current form
  (in-plane kinds out of the canonical order, a Rigid member) is refused, and
  so is a thin-plate spline or height field whose interpolant carries an
  affine term: no exact form exists (the factors compose after the spline,
  and a plane of heights is a shear, not a rigid motion a pose could take),
  so it is re-fitted rather than silently changed. The readers refuse v2/v5,
  naming the migration. A rig keeps its `content_id` unless its value
  changes: the identity tree lists a composition's members and a lens's
  stages in one fixed order, application order (the order v5 held), whatever
  order the record lists them in; a rig whose target held the affine kind
  changes it, and the migration reports v5's id as the old one so
  `vgio_migrate_tree` re-points its measurement files.
- Depends on CoordinateTransformations (the calibration's composition type).
- The calibration record reads the composition's structure from VGC (`members`,
  `TARGET_CALIBRATION_ORDER`, `planar_kind`, `is_pure_bending`) instead of
  restating it, and the v2 → v3 migration factors a retired affine with VGC's
  `iwasawa_parameters_with_jacobian`; records, covariances and messages are
  unchanged (a reflection's refusal is VGC's message, still naming `det A`; a
  chain with no affine member still has its covariance permuted exactly, an
  `Inf` or a `-0.0` entry included, not multiplied through `J Σ Jᵀ`).

## 0.4.0 (2026-11-02)

- The stack moves to the 0.4 series with VisualGeometryToolkitCore 0.4.0; no change to this package's API.

## 0.2.0 (2026-10-29)

- **A `:length` detection's covariance is written in the declared unit
  squared.** Example: a `Disc` detection's `cov` under `kind = :length`. Under
  `MM_PX` it is written in mm², and it is read back the same way. IO 0.1.0's
  `json_value` wrote it raw, in m², with no marker of the change. The same
  JSON read by 0.2.0 under a mm contract therefore comes back 10⁶ times
  smaller. Such a record from 0.1.0 has to be rewritten: multiply each `cov`
  entry by the number of length units per metre, squared. No writer in the
  stack persisted such records.
- **A detection's covariance size is the size of the value.** It is no
  longer tied to the frame type. For example, ASIFT's `EllipticFrame` carries
  a 3×3 covariance. A covariance that is not finite is written as `"cov":
  null` together with its size under `"cov_size"`. A `null` with no
  `cov_size` (IO 0.1.0's record) reads as 3×3, as it did in 0.1.0.
