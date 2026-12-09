"""Сервис модели (п. 9.2): /train (фоновый), /predict, /predict_stream, /health, /metrics."""
import json
import os
import threading
import time
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models import training
from src.utils.logging_setup import setup_logging, set_level, LEVELS


class FileData(BaseModel):
    id: int
    signal_type: Literal["CTRL", "ARRH"]
    split: Literal["train", "valid", "test"]
    rows: list[list[float]]


class TrainReq(BaseModel):
    model_id: int
    seed: int = 42
    n_iter: int = Field(30, ge=1, le=100)
    params: dict = {}                      # если не пусто - подбор пропускается
    percentiles: list[float] = [95, 99]    # граница, аномалия
    file_share: float = 0.05               # файл аномален, если доля anomaly-строк выше
    files: list[FileData]


class PredictReq(BaseModel):
    model_id: int
    rows: list[list[float]]


class StreamReq(BaseModel):
    model_id: int
    row: list[float]


def to_array(rows):
    X = np.asarray(rows, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] != training.N_FEATURES or not np.isfinite(X).all():
        raise HTTPException(422, f"Нужен непустой массив строк по {training.N_FEATURES} конечных чисел")
    return X


def create_app(m):
    log = setup_logging(m.NAME)
    app = FastAPI(title=f"{m.NAME} service")
    store = os.path.join(os.getenv("STORAGE_DIR", "storage"), m.NAME)
    os.makedirs(store, exist_ok=True)
    cache = {}
    state = {"status": "idle"}

    def _load(model_id):
        if model_id not in cache:
            try:
                cache[model_id] = training.load(m, store, model_id)
            except FileNotFoundError:
                raise HTTPException(404, f"Модель {model_id} не найдена")
            except ValueError as e:
                log.warning("Неконсистентная модель %d: %s", model_id, e)
                raise HTTPException(409, f"Модель неконсистентна: {e}")
        return cache[model_id]

    @app.get("/health")
    def health():
        return {"status": "ok", "service": m.NAME}

    @app.post("/train", status_code=202)
    def train(req: TrainReq):
        if state.get("status") == "running":
            raise HTTPException(409, "Обучение уже идёт")
        if len(req.percentiles) != 2 or not 0 < req.percentiles[0] < req.percentiles[1] < 100:
            raise HTTPException(422, "percentiles: [граница, аномалия], 0 < граница < аномалия < 100")
        data = req.model_dump(exclude={"files"})
        data["files"] = [dict(id=f.id, signal_type=f.signal_type, split=f.split, X=to_array(f.rows))
                         for f in req.files]
        cache.pop(req.model_id, None)
        state.clear()
        state.update(status="running", model_id=req.model_id, stage="starting", iteration=0,
                     n_iter=req.n_iter, started_at=time.time())
        threading.Thread(target=training.run_training, args=(m, data, state, log, store), daemon=True).start()
        return {"status": "running", "model_id": req.model_id}

    @app.get("/metrics")
    def metrics():
        """Ход и результат последнего обучения (для polling раз в 1-2 с)."""
        if state.get("status") != "idle":
            return state
        path = os.path.join(store, "last_training.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        return state

    @app.post("/predict")
    def predict(req: PredictReq):
        est, meta = _load(req.model_id)
        s = est.anomaly_score(to_array(req.rows))
        log.debug("predict: model_id=%d, строк=%d", req.model_id, len(s))
        return {"scores": s.tolist(), "classes": training.classify(s, meta["thresholds"]).tolist()}

    @app.post("/predict_stream")
    def predict_stream(req: StreamReq):
        est, meta = _load(req.model_id)
        X = to_array([req.row])
        s = est.anomaly_score(X)
        z = np.abs(X[0] - np.array(meta["median"])) / (1.4826 * np.maximum(np.array(meta["mad"]), 1e-9))
        return {"score": float(s[0]), "class": str(training.classify(s, meta["thresholds"])[0]),
                "contributions": z.tolist()}

    @app.put("/log_level")
    def log_level(level: str):
        if level.upper() not in LEVELS:
            raise HTTPException(400, f"Допустимо: {list(LEVELS)}")
        set_level(level)
        return {"level": level.upper()}

    log.info("Сервис %s запущен", m.NAME)
    return app
