"""Режимы расчёта на заглушках БД и сервиса модели (без Postgres и HTTP)."""
import importlib
import sys
import time
import types
import pytest


@pytest.fixture
def env(monkeypatch):
    import httpx
    saved, finished = [], {}
    db = types.ModuleType("src.backend.db")
    db.add_results = lambda rid, buf: saved.append(len(buf))
    db.finish_run = lambda rid, status: finished.update({rid: status})
    db.ex = lambda *a, **k: 1
    monkeypatch.setitem(sys.modules, "src.backend.db", db)
    import src.backend
    monkeypatch.setattr(src.backend, "db", db, raising=False)

    class Resp:
        def __init__(self, d): self.d = d
        def raise_for_status(self): pass
        def json(self): return self.d

    class Client:
        def __init__(self, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def post(self, url, json):
            if json["row"][0] == 999:
                raise RuntimeError("сервис недоступен")
            return Resp({"class": "anomaly" if json["row"][0] % 3 == 0 else "normal", "score": 0.5,
                         "contributions": [0.0] * 6})

    monkeypatch.setattr(httpx, "Client", Client)
    monkeypatch.setattr(httpx, "post", lambda url, json, timeout: Resp(
        {"classes": ["normal"] * len(json["rows"]), "scores": [0.1] * len(json["rows"])}))
    sys.modules.pop("src.backend.runner", None)
    runner = importlib.import_module("src.backend.runner")
    yield runner, saved, finished
    sys.modules.pop("src.backend.runner", None)


def rows(n):
    return [{"row_num": i + 1, **{f"p{k}": float(i + 1) for k in range(1, 7)}} for i in range(n)]


def wait(runner, rid):
    while runner.CONTROL[rid]["status"] == "running":
        time.sleep(0.02)


def test_full_chunks(env):
    runner, saved, finished = env
    res = runner.run_full(1, 1, "http://x", rows(120))
    assert saved == [50, 50, 20] and finished[1] == "finished" and res["rows"] == 120


def test_stream_chunks_and_series(env):
    runner, saved, finished = env
    runner.start_stream(2, 1, "http://x", rows(120), 0)
    wait(runner, 2)
    assert saved == [50, 50, 20] and finished[2] == "finished"
    d = runner.live(2, 100)
    assert d["total"] == 120 and len(d["rows"]) == 20 and d["summary"]["series_count"] == 40


def test_pause_resume_stop(env):
    runner, saved, finished = env
    runner.start_stream(3, 1, "http://x", rows(120), 50)
    time.sleep(0.2)
    assert runner.toggle_pause(3) is True
    time.sleep(0.15)
    n = len(runner.CONTROL[3]["live"])
    time.sleep(0.3)
    assert len(runner.CONTROL[3]["live"]) == n and runner.live(3)["status"] == "paused"
    assert runner.toggle_pause(3) is False
    time.sleep(0.2)
    assert runner.stop(3) is True
    wait(runner, 3)
    assert finished[3] == "stopped" and sum(saved) == len(runner.CONTROL[3]["live"])   # неполный чанк дописан
    assert runner.stop(3) is False and runner.toggle_pause(3) is None


def test_stream_error_flushes_chunk(env):
    runner, saved, finished = env
    r = rows(120)
    r[60]["p1"] = 999.0
    runner.start_stream(4, 1, "http://x", r, 0)
    wait(runner, 4)
    assert finished[4] == "failed" and saved == [50, 10]
