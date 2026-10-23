"""Inventory and optionally package locally trained checkpoints, without modifying backups.

Example: python tools/package_assets.py --casl-root /path/to/CASL --output artifacts/weights
By default writes a manifest only. --copy-models loads trusted local checkpoints,
removes optimizer state, and writes model-only checkpoints under the output folder.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sym3dad.constants import CLASSES, CASL_DATASETS
from sym3dad.io import sha256, save_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--casl-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--copy-models", action="store_true")
    a = p.parse_args()
    manifest = {}
    for dataset, classes in CLASSES.items():
        for cls in classes:
            source = a.casl_root / "casl_ft" / "log" / CASL_DATASETS[dataset] / cls / "checkpoint_best.pth"
            if not source.is_file():
                raise FileNotFoundError(source)
            key = f"{dataset}/{cls}/checkpoint_best.pth"
            row = {"source_sha256": sha256(source), "source_bytes": source.stat().st_size}
            if a.copy_models:
                import torch
                target = a.output / key
                if target.exists():
                    raise FileExistsError(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                checkpoint = torch.load(source, map_location="cpu", weights_only=False)
                torch.save({"model": checkpoint["model"]}, target)
                row.update(sha256=sha256(target), bytes=target.stat().st_size)
                del checkpoint
            manifest[key] = row
            print(key, flush=True)
    save_json(a.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
