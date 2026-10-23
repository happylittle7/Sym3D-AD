"""Supplementary alpha selection and asset preflight."""
from pathlib import Path
import numpy as np


def loco_summary(data):
    classes = data["classes"]
    names = sorted(classes)
    if len(names) < 2:
        raise ValueError("LOCO needs at least two categories")
    keys = sorted(next(iter(classes.values())))
    if any(set(row) != set(keys) for row in classes.values()):
        raise ValueError("All classes need identical alpha/rate grids")
    rates = {key.split(",rate=")[1] for key in keys}
    if len(rates) != 1:
        raise ValueError("LOCO selects alpha at a fixed rate; provide one rate only")
    metrics = next(iter(classes.values()))[keys[0]]
    folds, summary = {}, {}
    for metric in metrics:
        table = np.array([[classes[c][k][metric] for k in keys] for c in names])
        selections, values = [], []
        for i, c in enumerate(names):
            train = np.delete(table, i, axis=0).mean(axis=0)
            index = int(np.argmax(train))
            selections.append(keys[index])
            values.append(float(table[i, index]))
        folds[metric] = {c: {"selected": k, "held_out": v}
                         for c, k, v in zip(names, selections, values)}
        global_index = int(np.argmax(table.mean(axis=0)))
        summary[metric] = {"loco": float(np.mean(values)), "global": float(table[:, global_index].mean()),
                           "global_selected": keys[global_index],
                           "selection_counts": {k: selections.count(k) for k in sorted(set(selections))}}
    return {"summary": summary, "folds": folds,
            "protocol": "Uses labeled results of the other categories; no held-out category labels for selection."}


def doctor(args, classes):
    missing = []
    for c in classes:
        if args.dataset_root is not None:
            for subdir in ["train", "test", "GT" if args.dataset == "asn" else "gt"]:
                p = args.dataset_root / c / subdir
                if not p.is_dir() or not any(p.iterdir()):
                    missing.append(str(p))
        for directory, name in [(args.scores_dir, "scores.npz"), (args.stats_dir, "stats.npz"),
                                 (args.checkpoint_root, "checkpoint_best.pth")]:
            if directory is not None and not (directory / c / name).is_file():
                missing.append(str(directory / c / name))
    if all(x is None for x in [args.dataset_root, args.scores_dir, args.stats_dir, args.checkpoint_root]):
        raise ValueError("doctor requires at least one asset directory to check")
    return {"dataset": args.dataset, "classes": len(classes), "missing": missing,
            "note": "Presence check only; use evaluate for full array/GT validation."}
