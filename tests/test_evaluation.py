import json
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from sym3dad.cli import main
from sym3dad.evaluation import training_stats
from sym3dad.io import ScoreCache, attach_gt, load_cache
from sym3dad.metrics import evaluate, topk_mean
from sym3dad.analysis import loco_summary


def fixture_cache():
    return ScoreCache(np.arange(18).reshape(6, 3), np.array([3, 6]),
        np.array(["bottle0_positive0", "bottle0_bulge0"]), np.array([0, 1]),
        np.array([0., 0, 0, 0, 1, 2]), np.array([0, 0, 0, 0, 0, 1])).validate()


def test_topk_uses_ceiling_and_at_least_one():
    assert topk_mean(np.arange(101.), 0.02) == 99
    assert topk_mean(np.arange(5.), 0.02) == 4


def test_pooled_metric_and_real3d_scope_are_distinct():
    cache = fixture_cache()
    scores = np.array([10., 9, 8, 0, 1, 2])
    assert evaluate(cache, scores)["P-AUROC"] == roc_auc_score(cache.gt, scores)
    assert evaluate(cache, scores, point_scope="anomalous")["P-AUROC"] == 1
    assert evaluate(cache, scores)["P-AUROC"] < 1


def test_cache_roundtrip_without_pickle(tmp_path):
    cache = fixture_cache()
    cache.save(tmp_path / "scores.npz")
    np.testing.assert_array_equal(load_cache(tmp_path / "scores.npz").xyz, cache.xyz)
    cache.gt = np.zeros(5)
    with pytest.raises(ValueError, match="refusing truncation"):
        cache.validate()


def test_gt_coordinate_order_rejected(tmp_path):
    from sym3dad.symmetry import normalize
    cache = fixture_cache()
    xyz = np.array([[0, 0, 0], [1, 2, 3], [2, 0, 0.]])
    cache.xyz = np.concatenate([normalize(xyz), normalize(xyz)])
    d = tmp_path / "bottle0" / "GT"
    d.mkdir(parents=True)
    np.savetxt(d / "bottle0_bulge0.txt", np.column_stack([xyz[::-1], [0, 0, 1]]), delimiter=",")
    with pytest.raises(ValueError, match="order mismatch"):
        attach_gt(cache, tmp_path, "bottle0", "asn")


def test_calibration_rejects_anomalies():
    cache = fixture_cache()
    with pytest.raises(ValueError, match="normal training"):
        training_stats(cache, np.zeros(6))


def test_cli_evaluates_known_casl_scores_and_missing_class_fails(tmp_path):
    cache = fixture_cache()
    cache.save(tmp_path / "bottle0" / "scores.npz")
    out = tmp_path / "result.json"
    main(["evaluate", "--dataset", "asn", "--classes", "bottle0", "--mode", "casl",
          "--scores-dir", str(tmp_path), "--output", str(out)])
    data = json.loads(out.read_text())
    assert data["summary"]["alpha=1,rate=0.02"]["O-AUROC"] == 1
    assert data["metadata"]["partial_benchmark"] is True
    with pytest.raises(SystemExit) as exc:
        main(["evaluate", "--dataset", "asn", "--classes", "bottle0", "bowl0", "--mode", "casl",
              "--scores-dir", str(tmp_path), "--output", str(tmp_path / "bad.json")])
    assert exc.value.code == 2
    assert not (tmp_path / "bad.json").exists()


def test_training_statistics_required_without_fallback(tmp_path):
    fixture_cache().save(tmp_path / "bottle0" / "scores.npz")
    with pytest.raises(SystemExit) as exc:
        main(["evaluate", "--dataset", "asn", "--classes", "bottle0", "--scores-dir", str(tmp_path),
              "--output", str(tmp_path / "bad.json")])
    assert exc.value.code == 2


def test_loco_does_not_select_using_held_out_category():
    a, b = "alpha=0.7,rate=0.02", "alpha=0.8,rate=0.02"
    data = {"classes": {"one": {a: {"P-AUROC": 1.}, b: {"P-AUROC": 0.}},
                        "two": {a: {"P-AUROC": 0.}, b: {"P-AUROC": 1.}}}}
    report = loco_summary(data)
    assert report["folds"]["P-AUROC"]["one"]["selected"] == b
    assert report["summary"]["P-AUROC"]["loco"] == 0


def test_symmetry_errors_propagate(monkeypatch, tmp_path):
    import sym3dad.evaluation as module
    fixture_cache().save(tmp_path / "bottle0" / "scores.npz")
    def failed(*args, **kwargs):
        raise RuntimeError("injected NN failure")
    monkeypatch.setattr(module, "symmetry_score", failed)
    with pytest.raises(SystemExit) as exc:
        main(["evaluate", "--dataset", "asn", "--classes", "bottle0", "--mode", "sym",
              "--scores-dir", str(tmp_path), "--output", str(tmp_path / "bad.json")])
    assert exc.value.code == 2
    assert not (tmp_path / "bad.json").exists()
