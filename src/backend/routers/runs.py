import csv
import io

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from src.backend import db, runner
from src.backend.routers.system import SERVICES
from src.backend.schemas import RunRequest
from src.backend.series import summary
from src.utils.logging_setup import setup_logging

log = setup_logging("backend")
router = APIRouter(prefix="/api/v1/runs", tags=["runs"])


def _prepare(req: RunRequest):
    m = db.get_model(req.model_id)
    if not m:
        raise HTTPException(404, "Модель не найдена")
    if (m["params"] or {}).get("status") != "finished":
        raise HTTPException(409, "Модель не обучена")
    if not db.get_file(req.file_id):
        raise HTTPException(404, "Файл не найден")
    rows = db.get_rows(req.file_id)
    if not rows:
        raise HTTPException(422, "В файле нет строк")
    return SERVICES[m["name"]], rows


@router.post("/full")
def run_full(req: RunRequest):
    url, rows = _prepare(req)
    run_id = db.add_run(req.model_id, req.file_id, "full")
    log.info("Запуск расчёта: run_id=%d, модель=%d, файл=%d, режим=full", run_id, req.model_id, req.file_id)
    try:
        res = runner.run_full(run_id, req.model_id, url, rows)
    except Exception:
        raise HTTPException(502, "Ошибка расчёта")
    return {"run_id": run_id, "status": "finished", "summary": res}


@router.post("/stream")
def run_stream(req: RunRequest):
    url, rows = _prepare(req)
    run_id = db.add_run(req.model_id, req.file_id, "stream")
    log.info("Запуск расчёта: run_id=%d, модель=%d, файл=%d, режим=stream, пауза=%dмс",
             run_id, req.model_id, req.file_id, req.pause_ms)
    runner.start_stream(run_id, req.model_id, url, rows, req.pause_ms)
    return {"run_id": run_id, "status": "running"}


@router.post("/{run_id}/pause")
def pause(run_id: int):
    """Переключатель: пауза / продолжить."""
    paused = runner.toggle_pause(run_id)
    if paused is None:
        raise HTTPException(409, "Запуск не активен")
    return {"run_id": run_id, "paused": paused}


@router.post("/{run_id}/stop")
def stop(run_id: int):
    if not runner.stop(run_id):
        raise HTTPException(409, "Запуск не активен")
    return {"run_id": run_id, "status": "stopping"}


@router.get("")
def list_runs():
    return db.list_runs()


@router.get("/{run_id}")
def get_run(run_id: int):
    r = db.get_run(run_id)
    if not r:
        raise HTTPException(404, "Запуск не найден")
    classes = [x["class"] for x in db.q("SELECT class FROM run_results WHERE run_id = :id ORDER BY row_num", id=run_id)]
    return {**r, "summary": summary(classes)}


@router.get("/{run_id}/live")
def get_live(run_id: int, after: int = 0):
    """Такты имитации с вкладом ячеек (robust z-score); after - сколько тактов GUI уже получил."""
    res = runner.live(run_id, after)
    if res is None:
        raise HTTPException(404, "Активный запуск не найден")
    return res


@router.get("/{run_id}/results")
def results(run_id: int, limit: int = 100, offset: int = 0):
    if not db.get_run(run_id):
        raise HTTPException(404, "Запуск не найден")
    return db.get_results(run_id, limit, offset)


@router.get("/{run_id}/export")
def export(run_id: int):
    if not db.get_run(run_id):
        raise HTTPException(404, "Запуск не найден")
    rows = db.q("SELECT row_num,p1,p2,p3,p4,p5,p6,class,score FROM run_results "
                "WHERE run_id = :id ORDER BY row_num", id=run_id)
    buf = io.StringIO()
    wr = csv.writer(buf)
    wr.writerow(["row_num", "K_p", "K_n", "B", "std_K_p", "std_K_n", "std_B", "class", "score"])
    wr.writerows([list(r.values()) for r in rows])
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f"attachment; filename=run_{run_id}.csv"})
