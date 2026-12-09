import os
import httpx
from fastapi import APIRouter, HTTPException
from src.backend import db
from src.utils.logging_setup import setup_logging, set_level, LEVELS

log = setup_logging("backend")
router = APIRouter(prefix="/api/v1", tags=["system"])

SERVICES = {
    "isolation_forest": os.getenv("ISOLATION_FOREST_URL", "http://isolation_forest:8001"),
    "gmm": os.getenv("GMM_URL", "http://gmm:8002"),
    "mahalanobis": os.getenv("MAHALANOBIS_URL", "http://mahalanobis:8003"),
}

@router.get("/health")
def health():
    res = {"backend": "ok"}
    try:
        db.ping()
        res["db"] = "ok"
    except Exception as e:
        log.error("БД недоступна: %s", e)
        res["db"] = "down"
    for name, url in SERVICES.items():
        try:
            ok = httpx.get(url + "/health", timeout=2).status_code == 200
        except Exception:
            ok = False
        res[name] = "ok" if ok else "down"
        if not ok:
            log.warning("Healthcheck не прошёл: %s", name)
    log.info("Healthcheck: %s", res)
    return res

@router.get("/logs")
def get_logs(component: str = "backend", lines: int = 200):
    if not component.replace("_", "").isalnum():
        raise HTTPException(400, "Недопустимое имя компонента")
    path = os.path.join(os.getenv("LOG_DIR", "logs"), f"{component}.log")
    if not os.path.exists(path):
        raise HTTPException(404, "Лог ещё не создан")
    with open(path, encoding="utf-8") as f:
        return {"component": component, "lines": f.read().splitlines()[-lines:]}

@router.put("/logs/level")
def set_log_level(level: str):
    """Уровень из GUI (п. 8.4) применяется к backend и ко всем сервисам моделей."""
    if level.upper() not in LEVELS:
        raise HTTPException(400, f"Допустимо: {list(LEVELS)}")
    set_level(level)
    for name, url in SERVICES.items():
        try:
            httpx.put(url + "/log_level", params={"level": level}, timeout=2)
        except Exception:
            log.warning("Не удалось применить уровень логов к %s", name)
    return {"level": level.upper()}
