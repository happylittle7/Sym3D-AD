# Optional CASL branch

CASL is an external dependency. The CPU geometric branch, table audit, and tests
do not import MinkowskiEngine or Open3D. Precompiled binaries from the research
machine are deliberately excluded from this release.

## Source and environment

```bash
git clone https://github.com/zyh16143998882/CASL.git external/CASL
git -C external/CASL checkout c26b898fcb4310550613bcec40d16f294379c77f
git -C external/CASL apply ../../patches/casl-resume.patch
```

Use the upstream README for its CUDA, PyTorch, Open3D, and source-built
MinkowskiEngine installation. The bundled adapter uses the original
`network.CASL_AD.CASL_AD.test_inference` API, voxel size 0.03, k=20 covariance
curvature, and `-log(p_normal / (p_anomaly + 1e-8))` scoring. A checkpoint must
load strictly, allowing only removal of a DataParallel `module.` prefix.
No unvalidated CUDA/ME version combination is claimed here.

The source checkpoint was available with a Python 3.12 research environment and
MinkowskiEngine 0.5.4 build. That environment did not survive as a portable install.
The cleaned CPU path has a separate dependency list and CI; full CUDA integration
still requires validation on a supported GPU machine.

## Trained weights

```text
weights/asn/<category>/checkpoint_best.pth
weights/r3d/<category>/checkpoint_best.pth
```

The original backbone pretrained file alone is **not** sufficient to reproduce the
fused results: there is one fine-tuned checkpoint per category. Author-trained
checkpoints and validated score caches are not yet hosted with this release.

For author-side packaging from an existing trusted CASL backup:

```bash
python tools/package_assets.py --casl-root /path/to/CASL --output artifacts/weights
# Optional: write model-only checkpoints, without optimizer state
python tools/package_assets.py --casl-root /path/to/CASL \
  --output artifacts/weights --copy-models
```

## Retraining

Upstream CASL expects meshes as well as point clouds for training:

```text
CASL/casl_ft/data/Anomaly-ShapeNet-v2/dataset/obj/<category>/*template*.obj
CASL/casl_ft/data/Anomaly-ShapeNet-v2/dataset/pcd/<category>/...
CASL/casl_ft/data/Real3D/Real3D-AD-PLY/<category>/*template*.ply
CASL/casl_ft/data/Real3D/Real3D-AD-PCD/<category>/...
```

Run in `CASL/casl_ft`:

```bash
python train.py --dataset AnomalyShapeNet --category bottle0 \
  --logpath log/AnomalyShapeNet/bottle0 \
  --checkpoint_name /path/to/000000299.pth \
  --epochs 201 --batch_size 16 --num_works 4
```

For Real3D use `--dataset Real3D --category airplane` and the corresponding log
directory. On resume, omit `--checkpoint_name`. The included patch restores
optimizer state and preserves an existing best checkpoint when training resumes.
It was copied from the research backup; it does not change the learned detector.

The historical CASL training loop uses test-set object AUROC for best-checkpoint
selection, following the supplied upstream training code. This is distinct from
the label-free score calibration in the fusion module. Retraining stochastic
augmentation and model selection may change scores; using the exact released
fine-tuned weights is required for a numerical reproduction claim.
