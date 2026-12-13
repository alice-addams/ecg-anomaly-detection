import json
import threading
import time

import httpx
from fastapi import APIRouter, HTTPException
from src.backend import db
from src.backend.routers.system import SERVICES
from src.backend.schemas import TrainRequest
from src.backend.split import split_files
from src.utils.logging_setup import setup_logging

log = setup_logging("backend")
router = APIRouter(prefix="/api/v1/models", tags=["models"])
COLS = ["p1", "p2", "p3", "p4", "p5", "p6"]


def _update(model_id, params, thresholds=None):
    db.ex("UPDATE models SET params = CAST(:p AS jsonb), thresholds = CAST(:t AS jsonb) WHERE id = :id",
          p=json.dumps(params), t=json.dumps(thresholds), id=model_id)


def _fail(model_id, seed, error):
    log.error("Ошибка обучения model_id=%d: %s", model_id, error)
    _update(model_id, {"status": "failed", "seed": seed, "error": error})


def watch(model_id, name, seed, extra):
    """Фоновый поток: раз в секунду опрашивает сервис и по окончании записывает результат в БД."""
    url, fails = SERVICES[name], 0
    while True:
        time.sleep(1)
        try:
            st = httpx.get(url + "/metrics", timeout=5).json()
            fails = 0
        except Exception:
            fails += 1
            if fails >= 30:
                return _fail(model_id, seed, "сервис модели недоступен")
            continue
        if st.get("model_id") != model_id:
            return _fail(model_id, seed, "сервис потерял состояние обучения")
        if st["status"] == "failed":
            return _fail(model_id, seed, st.get("error", "неизвестная ошибка"))
        if st["status"] == "finished":
            _update(model_id, {"status": "finished", "seed": seed, "hyperparams": st["params"],
                               "cv": st["cv"], "metrics": st["metrics"], **extra}, st["thresholds"])
            log.info("Обучение завершено: model_id=%d, модель=%s", model_id, name)
            return


@router.post("/train")
def train(req: TrainRequest):
    if req.model_name not in SERVICES:
        raise HTTPException(422, f"model_name: одно из {list(SERVICES)}")
    files = db.q("SELECT id, filename, signal_type FROM files ORDER BY id")
    ctrl = [f["id"] for f in files if f["signal_type"] == "CTRL"]
    arrh = [f["id"] for f in files if f["signal_type"] == "ARRH"]
    if len(ctrl) < 5 or len(arrh) < 4:
        raise HTTPException(422, f"Мало файлов: CTRL={len(ctrl)} (нужно >=5), ARRH={len(arrh)} (нужно >=4)")
    log.info("Запуск обучения: модель=%s, seed=%d, CTRL=%d, ARRH=%d", req.model_name, req.seed, len(ctrl), len(arrh))

    split = split_files(ctrl, arrh, req.seed)
    db.ex("UPDATE files SET split = :s WHERE id = :id", many=[{"s": s, "id": i} for i, s in split.items()])
    names = {"train": [], "valid": [], "test": []}               # имена файлов по выборкам - для резюме в GUI
    for f in files:
        names[split[f["id"]]].append(f["filename"])
    extra = {"files": names, "percentiles": req.percentiles}
    payload = {"model_id": None, "seed": req.seed, "n_iter": req.n_iter, "params": req.params,
               "percentiles": req.percentiles,
               "files": [{"id": f["id"], "signal_type": f["signal_type"], "split": split[f["id"]],
                          "rows": [[r[c] for c in COLS] for r in db.get_rows(f["id"])]} for f in files]}

    model_id = db.add_model(req.model_name, {"status": "training", "seed": req.seed}, None)
    payload["model_id"] = model_id
    try:
        r = httpx.post(SERVICES[req.model_name] + "/train", json=payload, timeout=300)
    except Exception as e:
        db.delete_model(model_id)
        log.error("Сервис %s недоступен: %s", req.model_name, e)
        raise HTTPException(502, "Сервис модели недоступен")
    if r.status_code != 202:
        db.delete_model(model_id)
        log.error("Сервис %s отклонил обучение: %s %s", req.model_name, r.status_code, r.text[:200])
        raise HTTPException(409 if r.status_code == 409 else 502, r.text[:500])
    threading.Thread(target=watch, args=(model_id, req.model_name, req.seed, extra), daemon=True).start()
    return {"model_id": model_id, "status": "training"}

@router.get("")
def list_models():
    return db.list_models()

@router.get("/{model_id}")
def get_model(model_id: int):
    m = db.get_model(model_id)
    if not m:
        raise HTTPException(404, "Модель не найдена")
    if (m["params"] or {}).get("status") == "training":          # GUI опрашивает этот эндпоинт раз в 1-2 с
        try:
            m["progress"] = httpx.get(SERVICES[m["name"]] + "/metrics", timeout=2).json()
        except Exception:
            m["progress"] = None
    return m

@router.delete("/{model_id}")
def delete_model(model_id: int):
    if not db.delete_model(model_id):
        raise HTTPException(404, "Модель не найдена")
    log.info("Модель %d удалена", model_id)
    return {"deleted": model_id}
