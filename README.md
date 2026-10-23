# Sym3D-AD — Reflect for Free

Code for **Reflect for Free: Symmetry for Training-Free Point Cloud 3D Anomaly Detection**, ACCV 2026.

Jun-Ting Wu, Yuan-Chiun Lo, Chao-Yu Chen, Kuan-Hung Chen, Ming-Ching Chang, and Jhih-Ciang Wu.

The geometric branch scores each point by its nearest reflected counterpart,
minimized over three PCA mirror planes. Sym3D-AD combines this score with CASL
using class-wide z-score normalization and a fixed linear weight. The symmetry
branch adds **zero trainable parameters**; the fused detector uses a trained CASL network.

The camera-ready reports **0.933 P-AUROC / 0.918 O-AUROC** on Anomaly-ShapeNet.
See the [reproduction guide](docs/REPRODUCIBILITY.md) for evaluation settings.
Reference results are included; datasets, inference caches, and model weights
are obtained separately.

## Install

Python 3.10 or newer:

```bash
git clone https://github.com/happylittle7/Sym3D-AD.git
cd Sym3D-AD
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest
python run.py --help
```

For the tested CPU dependency versions, add
`-c constraints-cpu-py312.txt` to the install command (Python 3.12).
See [what was actually validated](docs/VALIDATION.md).

The CPU symmetry/evaluation path needs NumPy, SciPy, and scikit-learn only.
For the paper's float32 GPU pairwise-distance implementation, install a suitable
PyTorch build and pass `--backend torch --device cuda`. For CASL extraction,
also install Open3D and a matching source build of MinkowskiEngine in a separate
CUDA environment; see [CASL setup](docs/CASL.md).

## Data

Download from the original dataset projects:
[Anomaly-ShapeNet](https://github.com/Chopper-233/Anomaly-ShapeNet) and
[Real3D-AD](https://github.com/M-3LAB/Real3D-AD).

```text
Anomaly-ShapeNet-v2/dataset/pcd/<category>/{train,test,GT}/
Real3D-AD-PCD/<category>/{train,test,gt}/
```

```bash
export SYM3DAD_ASN_ROOT=/path/to/Anomaly-ShapeNet-v2/dataset/pcd
export SYM3DAD_R3D_ROOT=/path/to/Real3D-AD-PCD
python run.py doctor --dataset asn --dataset-root "$SYM3DAD_ASN_ROOT"
```

Dataset roots can also be passed with `--dataset-root`. No user-specific paths
are embedded in the implementation. Normal ASN test samples contain `positive`
in their filename; normal Real3D samples contain `good`. Original point order is
retained and checked against GT. ASCII and uncompressed binary PCD are supported.

## Symmetry only — no CASL installation or weights

```bash
python run.py cache-symmetry --dataset asn --output outputs/asn_sym
python run.py evaluate --dataset asn --mode sym \
  --scores-dir outputs/asn_sym --output outputs/asn_sym_metrics.json
```

Replace `asn` with `r3d` for Real3D-AD. CPU k-d tree distances use the full cloud.
There is no automatic point subsampling or score smoothing.

## Full fusion

First extract test and training-template scores with the optional CASL adapter:

```bash
python run.py export-casl --dataset asn --split test \
  --casl-dir /path/to/CASL/casl_ft --checkpoint-root /path/to/weights/asn \
  --output outputs/asn_scores
python run.py export-casl --dataset asn --split train \
  --casl-dir /path/to/CASL/casl_ft --checkpoint-root /path/to/weights/asn \
  --output outputs/asn_train_scores
python run.py calibrate --dataset asn --scores-dir outputs/asn_train_scores \
  --backend torch --device cuda --output outputs/asn_stats
python run.py evaluate --dataset asn --scores-dir outputs/asn_scores \
  --stats-dir outputs/asn_stats --backend torch --device cuda \
  --output outputs/asn_fusion.json
```

By default this evaluates both fixed weights, **α=0.7 and α=0.8**, at **top-2%**.
It normalizes **both** branches with training-template statistics and refuses to
fall back to test statistics if calibration files are missing. For CPU evaluation,
calibrate and evaluate with `--backend scipy` instead.

For a quick subset, add `--classes bottle0` consistently to each command.
Outputs mark incomplete benchmarks explicitly. The code stops on missing classes,
GT length/order mismatches, nonfinite values, or scoring failures.

## Existing research caches

Legacy `xyz_per_sample` caches contain pickled NumPy objects. Convert **trusted**
author-created files once to the new pickle-free format:

```bash
python run.py convert-cache --dataset asn --trusted-legacy \
  --legacy-dir /path/to/out_casl_scores --dataset-root "$SYM3DAD_ASN_ROOT" \
  --output outputs/asn_scores
```

`--dataset-root` embeds validated GT. Without the dataset, conversion still works,
but evaluation requires explicit `--object-only`; it cannot produce P-AUROC.
New caches are read with `allow_pickle=False`.

## Supplementary experiments

```bash
# Figure 3 alpha sweep / supplementary top-K table
python run.py evaluate --dataset asn --scores-dir outputs/asn_scores \
  --stats-dir outputs/asn_stats --backend torch --device cuda \
  --alphas 0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1 \
  --topk-rates 0.005 0.01 0.02 0.05 0.1 --output outputs/asn_sweep.json

# Generate a fixed-rate alpha sweep for LOCO
python run.py evaluate --dataset asn --scores-dir outputs/asn_scores \
  --stats-dir outputs/asn_stats --backend torch --device cuda \
  --alphas 0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1 \
  --topk-rates 0.02 --output outputs/asn_alpha_sweep.json
python run.py loco --results outputs/asn_alpha_sweep.json --output outputs/asn_loco.json

# Check archived table aggregation without dataset/weights
python tools/audit_reference.py
```

LOCO uses labeled results from the other categories, then evaluates the selected
weight on the held-out category. It does not use the held-out labels to select α.

## Repository layout

```text
src/sym3dad/       symmetry, score caches, calibration, evaluation, CASL adapter
tests/            geometry invariance, GT alignment, metrics, failure modes, CLI
configs/          camera-ready settings
reference/        original per-category numerical tables (historical records)
docs/             reproduction guide and optional CASL setup
patches/          original CASL resume fixes, with provenance
tools/            table audit and checkpoint inventory/packaging
```

Early RVQ/AE/proxy experiments, queue scripts tied to a specific GPU, LaTeX build
files, virtual environments, and compiled MinkowskiEngine binaries are omitted.

## Citation and acknowledgements

```bibtex
@inproceedings{wu2026reflect,
  title={Reflect for Free: Symmetry for Training-Free Point Cloud 3D Anomaly Detection},
  author={Wu, Jun-Ting and Lo, Yuan-Chiun and Chen, Chao-Yu and Chen, Kuan-Hung and Chang, Ming-Ching and Wu, Jhih-Ciang},
  booktitle={Asian Conference on Computer Vision (ACCV)},
  year={2026}
}
```

Our code is MIT licensed. The optional learned branch uses the external
[CASL project](https://github.com/zyh16143998882/CASL); retain its license and
follow the dataset licenses when obtaining or redistributing external assets.
