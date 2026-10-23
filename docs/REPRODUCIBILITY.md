# Reproduction guide

## Evaluation settings

- Geometry: center, PCA/SVD, reflect across each of three PCA planes, nearest
  Euclidean neighbor in the original cloud, take the minimum per point.
- No smoothing or subsampling in the symmetry score.
- Fusion: `alpha * (casl-mu_casl)/sigma_casl + (1-alpha) * (sym-mu_sym)/sigma_sym`.
- Default calibration: class-wide normal training-template statistics for both
  branches; population standard deviation plus `1e-6`.
- Object score: mean of the highest `ceil(0.02*N)` scores, at least one point.
- P-AUROC: pooled points within each category, followed by an equal-weight
  average over categories.
- O-AUROC: normal and anomalous test samples, followed by an equal-weight
  average over categories.
- Fixed weights: 0.7 for the reported point score and 0.8 for the object score.
  The CLI emits both metrics at both weights.

`configs/paper.json` summarizes the settings. The execution options used for each
evaluation are saved in its JSON output.

## Calibration modes

The default `--normalization train` requires the four calibration constants
`mu_casl`, `sigma_casl`, `mu_sym`, and `sigma_sym` for each class. Generate them
with `export-casl --split train` followed by `calibrate`, as shown in the README.
Missing calibration files cause an error.

For a test-distribution calibration experiment, use `--normalization test`.
This computes both branches' statistics across that class's test samples without
using GT labels. Outputs retain the selected mode.

## Benchmark metric scopes

The default Anomaly-ShapeNet P-AUROC includes all test samples. The Real3D-AD
default follows the retained benchmark evaluation scripts and includes anomalous
samples only in P-AUROC. O-AUROC always uses all test samples. Set
`--point-scope all` or `--point-scope anomalous` explicitly to choose the point
metric scope; it is also saved in the output.

Legacy CASL caches contain a scalar object AUROC computed at top-10%. The CLI
recomputes object scores at the selected rate, including the CASL-only endpoint,
so comparisons in an evaluation use the same aggregation rule.

## CPU and GPU execution

The SciPy CPU backend uses full-cloud k-d tree nearest-neighbor queries. The
Torch backend uses the original chunked float32 pairwise-distance calculation.
Use the same backend for training calibration and test scoring.

When checking legacy Torch statistics on CPU, the explicit
`--allow-mixed-backend` option permits SciPy scoring with those statistics.
The output records this option. For regular CPU runs, generate the calibration
statistics with SciPy as well.

## Data and model assets

Obtain point clouds and GT from the dataset projects linked in the README.
CASL fine-tuning also needs the original ASN OBJ templates and Real3D PLY
templates; see `CASL.md` for the layout.

Full fusion needs one fine-tuned checkpoint per category: 40 for Anomaly-ShapeNet
and 12 for Real3D-AD. The original backbone pretraining weights alone do not
replace these checkpoints. Downloadable author-trained weights and inference
caches are not hosted with this initial code release. The code supports score
extraction from local fine-tuned weights and dataset files.

`tools/package_assets.py` inventories trusted local checkpoints and can export
model-only versions, excluding optimizer state, with SHA-256 manifests.

## Output validation

Every requested category must be available. Missing classes, nonfinite scores,
or point-count/order mismatches cause errors rather than incomplete averages.
Subset runs selected with `--classes` are marked as partial benchmarks.

Each evaluation records backend, device, class selection, normalization mode,
metric scope, score-cache hashes, and calibration-file hashes. Point-level
evaluation requires GT; `--object-only` explicitly selects object-only evaluation
when GT is unavailable.

The reference JSON files retain the original per-category results. Run
`python tools/audit_reference.py` to recompute their macro means and LOCO
summaries. This checks table aggregation, independently of model inference.

See `VALIDATION.md` for the checks completed on the release code.
