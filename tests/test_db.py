"""CRUD на живой БД (пропускается, если Postgres недоступен)."""
import pytest

pytest.importorskip("sqlalchemy")
from src.backend import db


@pytest.fixture(scope="module")
def live_db():
    try:
        db.ping()
    except Exception as e:
        pytest.skip(f"Postgres недоступен: {e}")


def test_crud(live_db):
    fid = db.add_file("CTRL_test.csv", "CTRL", "train")
    db.add_rows(fid, "CTRL", [(1, 2, 3, 4, 5, 6), (1.1, 2.1, 3.1, 4.1, 5.1, 6.1)])
    assert db.get_file(fid)["row_count"] == 2 and len(db.get_rows(fid)) == 2
    mid = db.add_model("gmm", {"status": "finished"}, {"border": 0.5, "anomaly": 0.7})
    assert db.get_model(mid)["params"]["status"] == "finished"
    rid = db.add_run(mid, fid, "full")
    db.add_results(rid, [(1, 1, 2, 3, 4, 5, 6, "normal", 0.1), (2, 1, 2, 3, 4, 5, 6, "anomaly", 0.9)])
    assert len(db.get_results(rid)) == 2
    db.finish_run(rid, "finished")
    assert db.get_run(rid)["status"] == "finished"
    db.delete_model(mid)
    db.delete_file(fid)
    assert db.get_file(fid) is None and db.get_run(rid) is None      # каскадное удаление
