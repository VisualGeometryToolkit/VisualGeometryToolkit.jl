# Third-Party Calibrations

The OpenCV and Kalibr lens conventions, the OpenCV and MATLAB calibration
readers, the Schöps camera_calibration readers, the OpenCV-shaped writers (a calibration, or a camera alone) and the camera reader, the conversions to native files, and the
migration of an earlier schema version: the version steps every reader runs
(`migrate_schema`, `migrate_record`, `schema_versions`, `migrate_envelope`),
the rewrite of a file (`vgio_migrate`, `vgio_migrate_tree`) and the comparison
that verifies one (`same_value`).

```@meta
CurrentModule = VisualGeometryToolkitIO
```

```@autodocs
Modules = [VisualGeometryToolkitIO]
Pages = ["conventions.jl", "external_calibration.jl", "schoeps.jl", "migrate.jl", "migrate_v010.jl"]
```
