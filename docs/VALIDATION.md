# Validation

## CPU checks

- Installed the package and its CPU/test dependencies in a clean Python 3.12
  environment without Torch, MinkowskiEngine, or Open3D.
- All 18 tests passed in the clean environment. Tests cover geometry invariance,
  independent nearest-neighbor agreement, PCD parsing, GT alignment, metric scopes,
  required calibration, command-line evaluation, and LOCO selection.
- Evaluated real cached point clouds for bottle0, ashtray0, cup1, and tap1 using
  the CPU symmetry backend, score fusion, and object-level AUROC.
- Reaggregated all 40 Anomaly-ShapeNet and 12 Real3D reference result tables and
  recalculated their LOCO summaries. This validates table aggregation.
- Checked the CASL resume patch against the retained upstream source changes.

## Full benchmark validation

The checks above do not include CASL/CUDA inference, model retraining, or a fresh
full-benchmark point-level evaluation. These require the datasets and GT files
plus the optional CASL environment described in the reproduction guide.

CPU dependency versions are provided in `constraints-cpu-py312.txt`.
