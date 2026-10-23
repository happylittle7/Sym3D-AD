import argparse
import json
import os
from pathlib import Path
import numpy as np
from .constants import CLASSES, CASL_DATASETS
from .io import ScoreCache, attach_gt, is_normal, load_cache, read_gt, read_pcd, save_json, sha256
from .symmetry import normalize


def selected_classes(args):
    classes = args.classes or list(CLASSES[args.dataset])
    if len(set(classes)) != len(classes) or any(c not in CLASSES[args.dataset] for c in classes):
        raise ValueError("Unknown or duplicate benchmark classes")
    return classes


def dataset_root(args):
    if args.dataset_root is not None:
        return args.dataset_root
    env = os.environ.get("SYM3DAD_ASN_ROOT" if args.dataset == "asn" else "SYM3DAD_R3D_ROOT")
    return Path(env).expanduser().resolve() if env else None


def convert_cache(args, classes):
    if not args.trusted_legacy:
        raise ValueError("Legacy xyz_per_sample uses pickle; pass --trusted-legacy only for trusted files")
    for cls in classes:
        source = args.legacy_dir / cls / "scores.npz"
        with np.load(source, allow_pickle=True) as d:
            cache = ScoreCache(np.concatenate(list(d["xyz_per_sample"])),
                               d["split_indices"], d["fns"].astype(str), d["labels"], d["pred_masks"])
        cache.validate()
        if args.dataset_root:
            attach_gt(cache, args.dataset_root, cls, args.dataset)
        target = args.output / cls / "scores.npz"
        if target.exists():
            raise FileExistsError(target)
        cache.save(target)
        save_json(target.with_suffix(".json"), {"source_sha256": sha256(source),
            "dataset": args.dataset, "category": cls, "gt_available": cache.gt is not None})
        print(f"Converted {cls}: {len(cache.names)} samples, GT={cache.gt is not None}", flush=True)


def export_data(args, classes):
    if args.dataset_root is None:
        raise ValueError("--dataset-root or dataset environment variable is required")
    from .casl import CASLPredictor
    for cls in classes:
        target = args.output / cls / "scores.npz"
        if target.exists():
            raise FileExistsError(target)
        files = sorted((args.dataset_root / cls / args.split).glob("*.pcd"))
        if not files:
            raise FileNotFoundError(f"No {args.split} PCDs for {cls}")
        predictor, checkpoint = None, None
        if args.command == "export-casl":
            if args.checkpoint_root is None or args.casl_dir is None:
                raise ValueError("--checkpoint-root and --casl-dir are required for CASL")
            checkpoint = args.checkpoint_root / cls / "checkpoint_best.pth"
            predictor = CASLPredictor(args.casl_dir, checkpoint, args.device)
        points, labels, masks, scores, names = [], [], [], [], []
        for f in files:
            normal = args.split == "train" or is_normal(f.stem, args.dataset)
            if args.split == "test" and not normal:
                gt_xyz, gt = read_gt(args.dataset_root, cls, f.stem, args.dataset)
                # CASL uses ASN GT coordinates to guarantee point/GT alignment.
                xyz = gt_xyz if args.dataset == "asn" else read_pcd(f)
                if len(gt) != len(xyz) or not np.allclose(gt_xyz, xyz, atol=2e-5, rtol=2e-5):
                    raise ValueError(f"GT coordinate/order mismatch: {f}")
            else:
                xyz = read_pcd(f)
                gt = np.zeros(len(xyz), dtype=np.int8)
            xyz = normalize(xyz)
            points.append(xyz)
            masks.append(gt)
            labels.append(int(not normal))
            names.append(f.stem)
            if predictor:
                scores.append(predictor(xyz))
        cache = ScoreCache(np.concatenate(points), np.cumsum([len(x) for x in points]),
            np.array(names), np.array(labels), np.concatenate(scores) if scores else None,
            np.concatenate(masks))
        cache.save(target)
        save_json(target.with_suffix(".json"), {"dataset": args.dataset, "split": args.split,
                  "checkpoint_sha256": sha256(checkpoint) if checkpoint else None,
                  "normalization": "CASL CenterShift then NormalizeCoord", "voxel_size": 0.03})
        print(f"Exported {cls}: {len(names)} {args.split} samples", flush=True)


def calibrate(args, classes):
    from .evaluation import score_symmetry, training_stats
    for cls in classes:
        source = args.scores_dir / cls / "scores.npz"
        metadata = source.with_suffix(".json")
        if not metadata.exists() or json.loads(metadata.read_text()).get("split") != "train":
            raise ValueError("Calibration requires cache metadata with split=train; export training templates first")
        cache = load_cache(source)
        sym = score_symmetry(cache, args.backend, args.device, args.chunk)
        stats = training_stats(cache, sym)
        path = args.output / cls / "stats.npz"
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **stats)
        save_json(path.with_suffix(".json"), {"backend": args.backend, "device": args.device,
            "chunk": args.chunk, "split": "train", "source_sha256": sha256(source)})
        print(f"Calibrated {cls}: {stats}", flush=True)


def loco(args):
    """Select alpha on other categories' labeled scores; do not fit on held-out class."""
    from .analysis import loco_summary
    result = loco_summary(json.loads(args.results.read_text()))
    save_json(args.output, result)
    print(json.dumps(result["summary"], indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Sym3D-AD camera-ready reproduction tools")
    commands = parser.add_subparsers(dest="command", required=True)
    for cmd in ["evaluate", "convert-cache", "cache-symmetry", "export-casl", "calibrate", "doctor"]:
        p = commands.add_parser(cmd)
        p.add_argument("--dataset", choices=CLASSES, required=True)
        p.add_argument("--classes", nargs="+")
        p.add_argument("--dataset-root", type=Path)
        if cmd in ("evaluate", "calibrate"):
            p.add_argument("--scores-dir", type=Path, required=True)
            p.add_argument("--backend", choices=["scipy", "torch"], default="scipy")
            p.add_argument("--device", default="cpu")
            p.add_argument("--chunk", type=int, default=4096)
        if cmd in ("convert-cache", "cache-symmetry", "export-casl", "calibrate"):
            p.add_argument("--output", type=Path, required=True)
        if cmd == "convert-cache":
            p.add_argument("--legacy-dir", type=Path, required=True)
            p.add_argument("--trusted-legacy", action="store_true")
        if cmd in ("cache-symmetry", "export-casl"):
            p.add_argument("--split", choices=["train", "test"], default="test")
        if cmd == "export-casl":
            p.add_argument("--casl-dir", type=Path)
            p.add_argument("--checkpoint-root", type=Path)
            p.add_argument("--device", default="cuda")
        if cmd == "evaluate":
            p.add_argument("--stats-dir", type=Path)
            p.add_argument("--mode", choices=["fusion", "casl", "sym"], default="fusion")
            p.add_argument("--normalization", choices=["train", "test"], default="train")
            p.add_argument("--alphas", nargs="+", type=float, default=[0.7, 0.8])
            p.add_argument("--topk-rates", nargs="+", type=float, default=[0.02])
            p.add_argument("--point-scope", choices=["all", "anomalous"])
            p.add_argument("--object-only", action="store_true")
            p.add_argument("--allow-mixed-backend", action="store_true")
            p.add_argument("--output", type=Path, required=True)
        if cmd == "doctor":
            p.add_argument("--scores-dir", type=Path)
            p.add_argument("--stats-dir", type=Path)
            p.add_argument("--checkpoint-root", type=Path)
    p = commands.add_parser("loco")
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "loco":
            return loco(args)
        args.dataset_root = dataset_root(args)
        classes = selected_classes(args)
        if args.command == "evaluate":
            if not args.alphas or any(not 0 <= a <= 1 for a in args.alphas):
                raise ValueError("Alpha must be in [0, 1]")
            if any(not 0 < r <= 1 for r in args.topk_rates):
                raise ValueError("Top-k rates must be in (0, 1]")
            from .evaluation import run_evaluation
            result = run_evaluation(args, classes)
            result["metadata"]["partial_benchmark"] = set(classes) != set(CLASSES[args.dataset])
            save_json(args.output, result)
            print(json.dumps(result["summary"], indent=2))
        elif args.command == "convert-cache":
            convert_cache(args, classes)
        elif args.command in ("cache-symmetry", "export-casl"):
            export_data(args, classes)
        elif args.command == "calibrate":
            calibrate(args, classes)
        elif args.command == "doctor":
            from .analysis import doctor
            result = doctor(args, classes)
            print(json.dumps(result, indent=2))
            if result["missing"]:
                raise SystemExit(1)
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as e:
        parser.exit(2, f"Error: {e}\n")
