<p align="center"><img src="assets/logo.svg" width="160" alt="VisualGeometryToolkit logo"></p>

# VisualGeometryToolkit.jl

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23548372.svg)](https://doi.org/10.5281/zenodo.23548372)

Composable Julia packages for robust multiple-view geometry: geometric types,
file formats, feature detection, robust estimation and RANSAC, calibration
(camera and lens models, hand–eye), fiducial markers (BlobBoards), evaluation
protocols, and a PoseLib wrapper, factored so each layer is usable on its own.

This repository is a Julia workspace. Each directory below is a separately
registered package with its own version, tests and documentation.

| Package | Role | Docs |
|---|---|---|
| [VisualGeometryToolkitCore](VisualGeometryToolkitCore) | Geometric types, frames, camera and lens models, minimal solvers, scale-space kernels, the robust-estimation contracts | [docs](https://visualgeometrytoolkit.github.io/VisualGeometryToolkitCore/) |
| [VisualGeometryToolkitIO](VisualGeometryToolkitIO) | Versioned file formats: cameras, rigs, observations, targets, correspondences | [docs](https://visualgeometrytoolkit.github.io/VisualGeometryToolkitIO/) |
| [VisualGeometryToolkitFeatures](VisualGeometryToolkitFeatures) | Feature detection (ASIFT/DoG with keypoint covariance) and matching | [docs](https://visualgeometrytoolkit.github.io/VisualGeometryToolkitFeatures/) |
| [VisualGeometryToolkitEstimation](VisualGeometryToolkitEstimation) | The RANSAC loop, problem implementations, IRLS, hand–eye calibration | [docs](https://visualgeometrytoolkit.github.io/VisualGeometryToolkitEstimation/) |
| [VisualGeometryToolkitEval](VisualGeometryToolkitEval) | Evaluation protocol, benchmark pools, tuning, reproducible paper projects | [docs](https://visualgeometrytoolkit.github.io/VisualGeometryToolkitEval/) |
| [PoseLib](PoseLib) | Julia wrapper of the PoseLib minimal solvers (prebuilt binaries from `PoseLib_jll`) | [docs](https://visualgeometrytoolkit.github.io/PoseLib/) |

### Built on the toolkit (separate repositories)

Public packages that build on these and live in their own repositories:

| Package | Role | Repository |
|---|---|---|
| RANSACScoringDoneRight | Scale-free marginal RANSAC scoring | [VisualGeometryToolkit/RANSACScoringDoneRight.jl](https://github.com/VisualGeometryToolkit/RANSACScoringDoneRight.jl) |
| LocalOptimizationDoneRight | Local optimization for RANSAC | [VisualGeometryToolkit/LocalOptimizationDoneRight.jl](https://github.com/VisualGeometryToolkit/LocalOptimizationDoneRight.jl) |
| BlobBoards | Fiducial blob-board targets: design, detection and tracking | [VisualGeometryToolkit/BlobBoards.jl](https://github.com/VisualGeometryToolkit/BlobBoards.jl) |
| PanoramaStitching | Rotation-only panoramas: feature matching on unit bearings, robust rotation averaging and a rotation bundle | [VisualGeometryToolkit/PanoramaStitching.jl](https://github.com/VisualGeometryToolkit/PanoramaStitching.jl) |

All documentation is aggregated at <https://visualgeometrytoolkit.github.io>.

## Package stack

```mermaid
graph TD
    VGC["VisualGeometryToolkitCore"]
    VGF["VisualGeometryToolkitFeatures"]
    VGIO["VisualGeometryToolkitIO"]
    RVG["VisualGeometryToolkitEstimation"]
    PL["PoseLib"]
    VGE["VisualGeometryToolkitEval"]
    subgraph separate["separate repositories"]
        RSDR["RANSACScoringDoneRight"]
        LODR["LocalOptimizationDoneRight"]
        BB["BlobBoards"]
        PS["PanoramaStitching"]
    end

    VGC --> VGF
    VGC --> VGIO
    VGC --> RVG
    VGC --> PL
    VGC --> RSDR
    VGIO --> VGE
    RVG --> VGE
    RVG --> LODR
    PL -.-> LODR
    VGF --> BB
    VGIO --> BB
    RSDR --> BB
    LODR --> BB
    VGF --> PS
    RVG --> PS
```

Each package builds on the ones above it (direct dependencies; edges implied through another package are omitted). Dashed: optional (package extension).

## Installation

There is no meta-package: add the package for what you want to do, and its
dependencies come with it.

```julia-repl
pkg> add VisualGeometryToolkitEstimation
```

The packages require Julia 1.13.4 or later. All six (VisualGeometryToolkitCore,
VisualGeometryToolkitIO, VisualGeometryToolkitFeatures,
VisualGeometryToolkitEstimation, VisualGeometryToolkitEval and PoseLib) and
every dependency are in Julia's General registry. Each package's README has its
own install line and example.

**The Schur complement of the LM driver.** The stack's Levenberg–Marquardt driver is NLLSsolver 5 (compat `5.3.4`); release 5.3.1 contains our pull requests [#61](https://github.com/ojwoodford/NLLSsolver.jl/pull/61)–[#65](https://github.com/ojwoodford/NLLSsolver.jl/pull/65) (allocation-free copies, `OptimizeCache`, the trial-point reuse, a NaN trial rejected, a non-finite start stopped). The Schur-complement linear system for eliminable variables, [#60](https://github.com/ojwoodford/NLLSsolver.jl/pull/60), was closed upstream unmerged: NLLSsolver 6 provides the reduction through `NLLSModel` instead, which the stack does not use yet. Without it, everything is correct but the bundles that eliminate variables (the relative-pose bundle, PanoramaStitching's rotation bundle) solve the full system and run slower. `VisualGeometryToolkitCore.has_nlls_schur()` says whether the loaded NLLSsolver has it.

## Development

```bash
git clone https://github.com/VisualGeometryToolkit/VisualGeometryToolkit.jl
cd VisualGeometryToolkit.jl
git config core.hooksPath .githooks
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=VisualGeometryToolkitCore -e 'using Pkg; Pkg.test()'
```

Inside the workspace every stack package resolves to its directory here, so a
change to VisualGeometryToolkitCore is seen by the packages that depend on it. See
[CLAUDE.md](CLAUDE.md) for the conventions and [RELEASING.md](RELEASING.md)
for registration.

## Citing

Cite the toolkit; [CITATION.cff](CITATION.cff) is the source of this entry
(GitHub's "Cite this repository" button exports it):

```bibtex
@software{pritts2026vgtk,
  author = {Pritts, James and Sauer, Hendrik},
  title  = {{VisualGeometryToolkit.jl}: Julia Packages for Multiple-View Geometry},
  url    = {https://github.com/VisualGeometryToolkit/VisualGeometryToolkit.jl},
  doi    = {10.5281/zenodo.23548372},
  year   = {2026}
}
```

Cite also the papers behind the methods you use, listed on
[the portal](https://visualgeometrytoolkit.github.io/#publications).

## License

MIT, James Pritts; PoseLib, MIT, Kiel University (each package directory
carries its own copy). See
[AUTHORS.md](AUTHORS.md).

Maintainer: [James Pritts](https://prittjam.github.io/).
