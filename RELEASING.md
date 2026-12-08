# Releasing

Every package is registered from a subdirectory of this repository in exactly
ONE registry: General once the package is there, and
[CauRegistry](https://github.com/prittjam/CauRegistry.jl) (public) until then.
A package leaves CauRegistry when its first General version merges (its folder
and its `Registry.toml` line removed in one registry commit, after General holds
every version CauRegistry had). One registry per package means one release step
and no version that is in one registry and not the other; nothing installed
breaks when an entry moves, since a Manifest records UUID, version and tree hash,
never the registry. Users add CauRegistry only for the packages not yet in
General (README, "Installation").

All six packages are in General (VisualGeometryToolkitCore,
VisualGeometryToolkitIO, VisualGeometryToolkitFeatures and
VisualGeometryToolkitEstimation since 2026-10-29, then VisualGeometryToolkitEval
and PoseLib); none is in CauRegistry, so a user adds no registry.

## NLLSsolver

The stack's LM driver is NLLSsolver, from the registry: `[compat] NLLSsolver = "5.3.4"` (5.3.1 contains our pull requests #61–#65; 5.3.2 adds #66, so `optimize!` in a PrecompileTools workload precompiles; 5.3.3 adds #68, so the damping loop stops at a non-finite step; 5.3.4 adds #69, the run-time block views, so a residual block of a run-time size is assembled without a per-block allocation). The workspace no longer pins our fork. #60 (the Schur complement) was closed upstream unmerged on 2026-11-28: NLLSsolver 6.0 provides the reduction through `NLLSModel`, outside the stack's compat. The packages detect it at load (VisualGeometryToolkitCore's `has_nlls_schur()`) and fall back to the full linear system without it — correct, slower for the bundles that eliminate variables. The fork's `stack` branch is at version 5.3.0, below the compat floor, so pinning it downgrades VisualGeometryToolkitCore to a release without that floor (0.3.0, checked 2026-12-08); the README no longer offers the pin. No registered package and no tracked file names the fork as a dependency. Reaching the reduction again means rebasing the fork onto 5.3.4 or moving the stack to NLLSsolver 6.

## Registration

1. All checks green on `main` (CI, Nightly, Docs).
2. Local pre-release checks on the release machine (no hosted runner can do them):
   - GPU items: `CUDA_VISIBLE_DEVICES=0 julia --project=VisualGeometryToolkitCore -e 'using Pkg; Pkg.test()'`
     (and BlobBoards' GPU suites downstream). Never device 1.
   - LO timing gate: `LO_TIMING_GATE=1` in VisualGeometryToolkitCore, VisualGeometryToolkitEstimation
     and LocalOptimizationDoneRight, against the pinned baselines, on a quiet machine.
   - Strict run: `Pkg.test(; julia_args = ["--depwarn=error"])` for each package.
3. Bump `version` in `<Package>/Project.toml`; widen dependents' compat in the
   same commit if the bump is breaking.
4. A package in General: comment on that commit `@JuliaRegistrator register
   subdir=<Package>` (one comment per package, dependency order —
   VisualGeometryToolkitCore first), with release notes for a breaking version
   (AutoMerge requires them). A dependent's release waits for the merge.
5. A package not yet in General: register it in CauRegistry from a clean checkout
   of that commit (`LocalRegistry.register("<Package>"; registry = "CauRegistry",
   repo = "https://github.com/VisualGeometryToolkit/VisualGeometryToolkit.jl.git")`;
   the subdirectory is detected), push the registry, and submit it to General the
   same way; when General merges its first version, remove it from CauRegistry.
6. TagBot tags `<Package>-v<version>` and creates the GitHub release; the tag
   push builds that package's docs into `gh-pages/<Package>/v<version>`.
7. Zenodo archives the whole repository at that release as a new version of the
   toolkit's one record (metadata from `CITATION.cff`). Every package's release
   is a version of the same record; the concept DOI in `CITATION.cff` and the
   README always resolves to the latest, and is the one to cite.

## The published JSON Schemas (VisualGeometryToolkitIO)

VisualGeometryToolkitIO's JSON Schemas (`VisualGeometryToolkitIO/docs/src/schemas/vgio/<kind>/v<major>.<minor>.json`,
generated from the validator's tables; a test keeps the committed files equal to the generator's output) are published with
each IO release on the stack's GitHub Pages site at `schemas/vgio/<kind>/v<major>.<minor>.json`, so every schema's `$id`
(`https://visualgeometrytoolkit.github.io/schemas/vgio/<kind>/v<major>.<minor>.json`) resolves. The path is the schema's
version, not the package's: a published schema file never changes (a changed schema is a new minor or major version, a new
file).

Nothing is copied by hand: the docs of every IO release carry its schemas (`VisualGeometryToolkitIO/vX.Y.Z/schemas/`), and
the site's Portal workflow (`VisualGeometryToolkit/visualgeometrytoolkit.github.io`) serves their union under `schemas/` on
every build (the docs deploy of the release tag triggers one). After an IO release, check one `$id` of each new schema
version answers 200 (`curl -sfI <$id>`).

## The Zenodo DOI

The toolkit has ONE concept DOI, not one per package. Zenodo's GitHub
integration is switched on for this repository: sign in to Zenodo with GitHub,
have an organization owner approve the Zenodo OAuth app for
`VisualGeometryToolkit` (until then the repository is not listed, and Sync does
not help), then toggle `VisualGeometryToolkit.jl` on Zenodo's GitHub page. It
archives every published GitHub release, so a release that is not a package's
— the PoseLib binaries — becomes a toolkit version too unless the toggle is off
while it is published. If a package release has no Zenodo version, check that
the toggle is still on.

Only releases published after the toggle are archived. The first one mints the
concept DOI. Zenodo reads `CITATION.cff` from the tagged commit, and
VisualGeometryToolkitCore 0.1.0's commit predates the file, so that first
record's title and authors are set by hand on Zenodo. Then record the concept
DOI as `doi:` in `CITATION.cff`, as a DOI badge in the README, and as
`doi = {…}` in the one BibTeX entry repeated in every "Citing" section: the
root README, each package's README and the docs index of
VisualGeometryToolkitCore, VisualGeometryToolkitEstimation and
VisualGeometryToolkitEval.

## The first release (0.1.0)

CauRegistry goes public with the release, in one commit
(`registry/cauregistry_golive.jl` of the assembly tooling): for the nine
released packages (the six here, RANSACScoringDoneRight,
LocalOptimizationDoneRight, BlobBoards) every earlier, private version is
removed, and 0.1.0 is registered from the public repositories. The registry's
other entries are unchanged.

General registrations follow in waves; each wave starts after the previous one
merges:

| wave | packages | needs |
|---|---|---|
| 1 | VisualGeometryToolkitCore | — |
| 2 | VisualGeometryToolkitIO, VisualGeometryToolkitFeatures, VisualGeometryToolkitEstimation (+ RANSACScoringDoneRight) | VisualGeometryToolkitCore |
| 3 | VisualGeometryToolkitEval | VisualGeometryToolkitIO, VisualGeometryToolkitEstimation |
| 4 | PoseLib, the last of the six | VisualGeometryToolkitCore; its binaries uploaded as release assets first |
| 5 | (LocalOptimizationDoneRight) | VisualGeometryToolkitEstimation; PoseLib (a weak dependency, which General also requires registered) |
| 6 | (BlobBoards) | the above |

New packages wait three days in General; `PoseLib` needs a manual merge
(name distance 2 from `PDELib`).
