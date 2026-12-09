"""HTTP-слой сервисов моделей (нужен FastAPI)."""
import time
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from tests.synth import make_files


@pytest.mark.parametrize("name", ["isolation_forest", "gmm", "mahalanobis"])
def test_service(name):
    import importlib
    app = importlib.import_module(f"src.models.{name}.app").app
    files = [dict(id=f["id"], signal_type=f["signal_type"], split=f["split"], rows=f["X"].tolist())
             for f in make_files()]
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    assert c.post("/predict", json={"model_id": 99, "rows": [[1] * 6]}).status_code == 404
    r = c.post("/train", json={"model_id": 1, "seed": 42, "n_iter": 3, "files": files})
    assert r.status_code == 202, r.text
    for _ in range(240):
        st = c.get("/metrics").json()
        if st["status"] != "running":
            break
        time.sleep(0.5)
    assert st["status"] == "finished", st
    rows = [f for f in files if f["split"] == "test" and f["signal_type"] == "ARRH"][0]["rows"][:20]
    p = c.post("/predict", json={"model_id": 1, "rows": rows}).json()
    assert len(p["classes"]) == 20
    s = c.post("/predict_stream", json={"model_id": 1, "row": rows[0]}).json()
    assert len(s["contributions"]) == 6
    assert c.post("/predict", json={"model_id": 1, "rows": [[1, 2]]}).status_code == 422
