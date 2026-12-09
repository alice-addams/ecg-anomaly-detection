from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from src.backend import runner
from src.backend.routers import files, models, runs, system
from src.utils.logging_setup import setup_logging

log = setup_logging("backend")
app = FastAPI(title="ECG Anomaly Backend", docs_url="/docs", openapi_url="/openapi.json")

for r in (files.router, models.router, runs.router, system.router):
    app.include_router(r)

@app.on_event("startup")
def on_startup():
    try:
        runner.mark_orphans()
    except Exception as e:
        log.error("Не удалось обновить статусы незавершённых запусков: %s", e)
    log.info("Backend запущен")

@app.exception_handler(Exception)
async def on_error(request: Request, exc: Exception):
    log.error("Необработанная ошибка %s %s: %s", request.method, request.url.path, exc, exc_info=True)
    return JSONResponse(status_code=500, content={"detail": "Внутренняя ошибка сервера"})

@app.middleware("http")
async def log_requests(request: Request, call_next):
    resp = await call_next(request)
    log.debug("HTTP %s %s -> %d", request.method, request.url.path, resp.status_code)
    return resp
