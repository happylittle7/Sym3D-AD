"""Optional adapter to the unmodified CASL network API (external dependency)."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree


def curvature(xyz, k=20):
    k = min(k, len(xyz))
    if k < 2:
        raise ValueError("Curvature requires at least two points")
    neighbors = cKDTree(xyz).query(xyz, k=k)[1]
    local = xyz[neighbors]
    local -= local.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", local, local) / (k - 1)
    eig = np.linalg.eigvalsh(cov)
    total = eig.sum(axis=1)
    result = np.zeros(len(xyz))
    valid = total > 1e-8
    result[valid] = eig[valid, 0] / total[valid]
    return result[:, None].astype(np.float32)


class CASLPredictor:
    def __init__(self, casl_dir, checkpoint, device="cuda"):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CASL extraction requires a CUDA/MinkowskiEngine environment")
        casl_dir = Path(casl_dir).resolve()
        if not (casl_dir / "network" / "CASL_AD.py").is_file():
            raise FileNotFoundError("--casl-dir must point to CASL/casl_ft")
        sys.path.insert(0, str(casl_dir))
        from network.CASL_AD import CASL_AD
        self.device = device
        self.model = CASL_AD(in_channels=1, out_channels=32).to(device)
        # Only load trusted checkpoints obtained from the authors/upstream.
        state = torch.load(checkpoint, map_location=device, weights_only=False)["model"]
        state = {k.removeprefix("module."): v for k, v in state.items()}
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

    def __call__(self, xyz):
        import torch
        import torch.nn.functional as F
        import MinkowskiEngine as ME
        curv = curvature(xyz)
        q, features, _, inverse = ME.utils.sparse_quantize(
            xyz, curv, quantization_size=0.03, return_index=True, return_inverse=True)
        _, features2, _, _ = ME.utils.sparse_quantize(
            xyz, xyz, quantization_size=0.03, return_index=True, return_inverse=True)
        coords, features = ME.utils.sparse_collate([q], [features])
        _, features2 = ME.utils.sparse_collate([q], [features2])
        with torch.no_grad():
            logits = self.model.test_inference(features, features2, coords,
                torch.as_tensor(inverse, dtype=torch.int64),
                torch.from_numpy(curv).to(self.device))
            prob = F.softmax(logits, dim=1)
            scores = -torch.log(prob[:, 0] / (prob[:, 1] + 1e-8))
        # Preserve the original CASL exporter nonfinite-score convention.
        return np.nan_to_num(scores.cpu().numpy(), nan=0, posinf=1e6, neginf=-1e6)
