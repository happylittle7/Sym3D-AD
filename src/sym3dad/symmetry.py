"""Paper Eq. (5): minimum mirror NN distance in the PCA frame.

No smoothing, subsampling, canonical rotation, or fitted parameters are used.
The SciPy implementation evaluates the same distances using a CPU k-d tree;
the Torch implementation retains the original float32 torch.cdist arithmetic.
"""
import numpy as np
from scipy.spatial import cKDTree


def validate_xyz(xyz):
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 3:
        raise ValueError("Expected at least three points with shape (N, 3)")
    if not np.isfinite(xyz).all():
        raise ValueError("Point coordinates must be finite")
    return xyz


def normalize(xyz):
    """CASL CenterShift + NormalizeCoord; float32 is applied after transforms."""
    x = validate_xyz(xyz).copy()
    lo, hi = x.min(0), x.max(0)
    x -= [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]
    x -= x.mean(0)
    radius = np.linalg.norm(x, axis=1).max()
    if radius == 0:
        raise ValueError("Cannot normalize a cloud with zero radius")
    return (x / radius).astype(np.float32)


def pca_frame(xyz):
    xyz = validate_xyz(xyz)
    centered = xyz - xyz.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ vt.T


def per_axis_distances(xyz, backend="scipy", device="cpu", chunk=4096):
    x = pca_frame(xyz)
    if chunk < 1:
        raise ValueError("chunk must be positive")
    if backend == "scipy":
        tree = cKDTree(x)
        distances = []
        for axis in range(3):
            mirrored = x.copy()
            mirrored[:, axis] *= -1
            distances.append(tree.query(mirrored, k=1, workers=1)[0])
        return np.column_stack(distances)
    if backend != "torch":
        raise ValueError(f"Unknown backend: {backend}")
    import torch
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --backend scipy for CPU")
    with torch.no_grad():
        ref = torch.as_tensor(x, dtype=torch.float32, device=device)
        distances = []
        for axis in range(3):
            query = ref.clone()
            query[:, axis] *= -1
            values = [torch.cdist(query[i:i + chunk], ref).min(1).values.cpu().numpy()
                      for i in range(0, len(x), chunk)]
            distances.append(np.concatenate(values))
    return np.column_stack(distances)


def symmetry_score(xyz, **kwargs):
    return per_axis_distances(xyz, **kwargs).min(axis=1)
