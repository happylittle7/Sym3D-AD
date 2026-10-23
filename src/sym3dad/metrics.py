"""Per-category pooled P-AUROC; object AUROC from top-ceil(r*N) mean."""
import math
import numpy as np
from sklearn.metrics import roc_auc_score


def topk_mean(scores, rate=0.02):
    x = np.asarray(scores)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or not 0 < rate <= 1:
        raise ValueError("Expected finite scores and 0 < top-k rate <= 1")
    k = max(1, math.ceil(rate * len(x)))
    return float(np.partition(x, len(x) - k)[-k:].mean())


def evaluate(cache, scores, rate=0.02, point_scope="all", object_only=False):
    if len(scores) != len(cache.xyz) or not np.isfinite(scores).all():
        raise ValueError("Score length or values invalid")
    if len(np.unique(cache.labels)) != 2:
        raise ValueError("Object AUROC requires normal and anomalous samples")
    obj_scores = [topk_mean(scores[s], rate) for s in cache.slices()]
    result = {"O-AUROC": float(roc_auc_score(cache.labels, obj_scores))}
    if not object_only:
        if cache.gt is None:
            raise ValueError("Missing GT; supply --dataset-root or explicitly use --object-only")
        slices = [s for s, label in zip(cache.slices(), cache.labels)
                  if point_scope == "all" or label == 1]
        pred = np.concatenate([scores[s] for s in slices])
        gt = np.concatenate([cache.gt[s] for s in slices])
        if len(np.unique(gt)) != 2:
            raise ValueError("Point AUROC requires both point labels")
        result["P-AUROC"] = float(roc_auc_score(gt, pred))
    return result
