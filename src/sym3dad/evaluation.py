"""Explicit calibration protocols and fail-fast benchmark evaluation."""
from pathlib import Path
import platform
import sys
import numpy as np
from .io import attach_gt, load_cache, sha256
from .metrics import evaluate
from .symmetry import symmetry_score


def training_stats(cache, symmetry):
    if np.any(cache.labels != 0) or cache.casl is None:
        raise ValueError("Calibration requires CASL scores on normal training templates only")
    return {"mu_casl": float(cache.casl.mean()), "sigma_casl": float(cache.casl.std() + 1e-6),
            "mu_sym": float(symmetry.mean()), "sigma_sym": float(symmetry.std() + 1e-6),
            "n_templates": len(cache.names)}


def validate_stats(stats):
    required = ("mu_casl", "sigma_casl", "mu_sym", "sigma_sym")
    for k in required:
        if k not in stats or not np.isfinite(float(stats[k])):
            raise ValueError(f"Missing/nonfinite calibration statistic: {k}")
    if float(stats["sigma_casl"]) <= 0 or float(stats["sigma_sym"]) <= 0:
        raise ValueError("Calibration standard deviations must be positive")
    return {k: float(stats[k]) for k in required}


def score_symmetry(cache, backend, device, chunk):
    # Exceptions propagate; an unsuccessful geometric branch must never become zeros.
    return np.concatenate([symmetry_score(cache.xyz[s], backend=backend, device=device, chunk=chunk)
                           for s in cache.slices()])


def run_evaluation(args, classes):
    if args.mode != "fusion" and args.normalization == "test":
        raise ValueError("--normalization test applies only to fusion")
    # Check every requested class before doing expensive scoring.
    for cls in classes:
        cache_path = args.scores_dir / cls / "scores.npz"
        if not cache_path.is_file():
            raise FileNotFoundError(f"Missing requested class: {cache_path}")
        if args.mode == "fusion" and args.normalization == "train":
            if args.stats_dir is None or not (args.stats_dir / cls / "stats.npz").is_file():
                raise FileNotFoundError(f"Missing training statistics for {cls}; run calibrate or set --stats-dir")
    scope = args.point_scope or ("all" if args.dataset == "asn" else "anomalous")
    results, provenance = {}, {}
    for cls in classes:
        path = args.scores_dir / cls / "scores.npz"
        cache = load_cache(path)
        if cache.gt is None and not args.object_only:
            if args.dataset_root is None:
                raise ValueError(f"{cls}: GT absent from cache; specify --dataset-root")
            attach_gt(cache, args.dataset_root, cls, args.dataset)
        if args.mode in ("fusion", "casl") and cache.casl is None:
            raise ValueError(f"{cls}: CASL scores missing")
        sym = score_symmetry(cache, args.backend, args.device, args.chunk) if args.mode != "casl" else None
        stats = None
        if args.mode == "fusion":
            if args.normalization == "train":
                stat_path = args.stats_dir / cls / "stats.npz"
                with np.load(stat_path, allow_pickle=False) as raw:
                    stats = validate_stats(raw)
                if args.backend != "torch" and args.allow_mixed_backend is False:
                    # Legacy statistics were computed with Torch float32 distances.
                    metadata = stat_path.with_suffix(".json")
                    if not metadata.exists():
                        raise ValueError("Legacy stats have no backend metadata. For SciPy verification, "
                                         "pass --allow-mixed-backend and report the numerical difference.")
                    import json
                    if json.loads(metadata.read_text()).get("backend") != args.backend:
                        raise ValueError("Statistics/backend mismatch; recalibrate or use --allow-mixed-backend")
                provenance[cls] = {"cache_sha256": sha256(path), "stats_sha256": sha256(stat_path)}
            else:
                stats = {"mu_casl": float(cache.casl.mean()), "sigma_casl": float(cache.casl.std() + 1e-6),
                         "mu_sym": float(sym.mean()), "sigma_sym": float(sym.std() + 1e-6)}
        alphas = args.alphas if args.mode == "fusion" else ([0.0] if args.mode == "sym" else [1.0])
        entries = {}
        for a in alphas:
            if args.mode == "fusion":
                scores = a * ((cache.casl - stats["mu_casl"]) / stats["sigma_casl"]) + \
                         (1 - a) * ((sym - stats["mu_sym"]) / stats["sigma_sym"])
            else:
                scores = sym if args.mode == "sym" else cache.casl
            for r in args.topk_rates:
                key = f"alpha={a:g},rate={r:g}"
                entries[key] = evaluate(cache, scores, r, scope, args.object_only)
        results[cls] = entries
        provenance.setdefault(cls, {"cache_sha256": sha256(path)})
        print(f"{cls}: {entries}", flush=True)
    first = next(iter(results.values()))
    summary = {k: {m: float(np.mean([v[k][m] for v in results.values()])) for m in first[k]}
               for k in first}
    return {"metadata": {"dataset": args.dataset, "classes": classes, "mode": args.mode,
                         "normalization": args.normalization if args.mode == "fusion" else "none",
                         "point_scope": scope, "object_only": args.object_only,
                         "backend": args.backend, "device": args.device, "chunk": args.chunk,
                         "allow_mixed_backend": args.allow_mixed_backend,
                         "python": sys.version.split()[0], "numpy": np.__version__,
                         "platform": platform.platform()},
            "summary": summary, "classes": results, "provenance": provenance}
