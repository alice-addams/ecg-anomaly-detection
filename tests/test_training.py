import importlib
import os
import pytest
from src.backend.split import split_files
from src.models import training
from src.utils.logging_setup import setup_logging
from tests.synth import make_files

NAMES = ["isolation_forest", "gmm", "mahalanobis"]


def test_split():
    a = split_files(range(34), range(100, 138), 7)
    assert a == split_files(range(34), range(100, 138), 7) and a != split_files(range(34), range(100, 138), 8)
    ctrl = [v for k, v in a.items() if k < 100]
    arrh = [v for k, v in a.items() if k >= 100]
    assert [ctrl.count(s) for s in ("train", "valid", "test")] == [20, 7, 7]
    assert [arrh.count(s) for s in ("train", "valid", "test")] == [0, 19, 19]


@pytest.mark.parametrize("name", NAMES)
def test_train_search_save_load(name, tmp_path):
    m = importlib.import_module(f"src.models.{name}.model")
    state = {"status": "running"}
    req = dict(model_id=1, seed=42, n_iter=3, params={}, percentiles=[95, 99], file_share=0.05, files=make_files())
    training.run_training(m, req, state, setup_logging(name), str(tmp_path))
    assert state["status"] == "finished", state
    t = state["metrics"]["test"]
    assert t["roc_auc"] > 0.9 and t["fpr_rows_anomaly"] < 0.1
    assert sum(t["confusion_matrix"].values()) == t["n_files"]
    assert state["thresholds"]["border"] < state["thresholds"]["anomaly"]

    est, meta = training.load(m, str(tmp_path), 1)
    assert len(est.anomaly_score(req["files"][0]["X"][:5])) == 5 and meta["name"] == name
    with open(tmp_path / "model_1.joblib", "ab") as f:         # повреждение весов должно обнаруживаться
        f.write(b"x")
    with pytest.raises(ValueError):
        training.load(m, str(tmp_path), 1)
    with pytest.raises(FileNotFoundError):
        training.load(m, str(tmp_path), 2)


def test_fixed_params_skip_search(tmp_path):
    m = importlib.import_module("src.models.gmm.model")
    state = {}
    req = dict(model_id=5, seed=1, n_iter=3, params={"n_components": 2}, percentiles=[95, 99],
               file_share=0.05, files=make_files())
    training.run_training(m, req, state, setup_logging("gmm"), str(tmp_path))
    assert state["status"] == "finished" and state["cv"] is None and state["params"] == {"n_components": 2}
