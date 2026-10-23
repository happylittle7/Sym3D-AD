"""Recalculate historical table means. This is a table audit, not inference."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sym3dad.analysis import loco_summary
from sym3dad.io import save_json


def main():
    root = Path(__file__).resolve().parents[1]
    reports = {}
    for name, expected_count in [("asn_test_stats", 40), ("asn_train_stats", 40), ("r3d_test_stats", 12)]:
        data = json.loads((root / "reference" / f"{name}.json").read_text())["classes"]
        if len(data) != expected_count:
            raise ValueError(f"{name}: expected {expected_count} classes")
        normalized = {c: {f"alpha={float(k.split('_')[1]):g},rate=0.02":
                         {"P-AUROC": v["pt_auroc"], "O-AUROC": v["obj_auroc"]}
                         for k, v in row["alpha_results"].items()} for c, row in data.items()}
        keys = next(iter(normalized.values()))
        summary = {k: {metric: sum(row[k][metric] for row in normalized.values()) / len(normalized)
                       for metric in ["P-AUROC", "O-AUROC"]} for k in keys}
        reports[name] = {"class_count": len(data), "summary": summary,
                         "loco": loco_summary({"classes": normalized})["summary"]}
    output = root / "docs" / "reference_audit.json"
    save_json(output, {"verification": "Reaggregated stored per-category JSON only; no model inference or GT reread.",
                       "sources": reports})
    print(json.dumps({name: {k: v for k, v in data["summary"].items()
                           if k.startswith(("alpha=0.7,", "alpha=0.8,"))}
                      for name, data in reports.items()}, indent=2))


if __name__ == "__main__":
    main()
