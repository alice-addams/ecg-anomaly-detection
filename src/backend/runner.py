"""Режимы расчёта (п. 5): весь сигнал и имитация реального времени. Без async: потоки threading."""
import threading
import time

import httpx
from src.backend import db
from src.backend.series import summary
from src.utils.logging_setup import setup_logging

log = setup_logging("backend")
CHUNK = 50
COLS = ["p1", "p2", "p3", "p4", "p5", "p6"]
CONTROL = {}      # run_id -> {"pause": Event, "stop": Event, "live": [...], "status": str}


def write_chunk(run_id, buf):
    if buf:
        db.add_results(run_id, buf)
        log.info("Чанк записан: run_id=%d, строк=%d", run_id, len(buf))


def run_full(run_id, model_id, url, rows):
    """Полный проход: один батч в сервис модели, запись в run_results чанками по 50."""
    try:
        X = [[r[c] for c in COLS] for r in rows]
        resp = httpx.post(url + "/predict", json={"model_id": model_id, "rows": X}, timeout=120)
        resp.raise_for_status()
        d = resp.json()
        out = [(r["row_num"], *x, c, s) for r, x, c, s in zip(rows, X, d["classes"], d["scores"])]
        for i in range(0, len(out), CHUNK):
            write_chunk(run_id, out[i:i + CHUNK])
    except Exception as e:
        log.error("Ошибка расчёта run_id=%d: %s", run_id, e)
        db.finish_run(run_id, "failed")
        raise
    db.finish_run(run_id, "finished")
    res = summary(d["classes"])
    log.info("Расчёт завершён: run_id=%d, строк=%d, аномальных серий=%d", run_id, res["rows"], res["series_count"])
    return res


def start_stream(run_id, model_id, url, rows, pause_ms):
    ctl = {"pause": threading.Event(), "stop": threading.Event(), "live": [], "status": "running"}
    CONTROL[run_id] = ctl
    threading.Thread(target=_stream, args=(run_id, model_id, url, rows, pause_ms, ctl), daemon=True).start()


def _stream(run_id, model_id, url, rows, pause_ms, ctl):
    buf, status = [], "finished"
    try:
        with httpx.Client(timeout=10) as client:
            for r in rows:
                while ctl["pause"].is_set() and not ctl["stop"].is_set():     # ПАУЗА
                    time.sleep(0.1)
                if ctl["stop"].is_set():                                      # СТОП
                    status = "stopped"
                    break
                x = [r[c] for c in COLS]
                resp = client.post(url + "/predict_stream", json={"model_id": model_id, "row": x})
                resp.raise_for_status()
                d = resp.json()
                buf.append((r["row_num"], *x, d["class"], d["score"]))
                ctl["live"].append({"row_num": r["row_num"], **dict(zip(COLS, x)), "class": d["class"],
                                    "score": d["score"], "contributions": d["contributions"]})
                log.info("Такт %d: строка=%d, score=%.2f, класс=%s", len(ctl["live"]), r["row_num"],
                         d["score"], d["class"])
                if len(buf) >= CHUNK:
                    write_chunk(run_id, buf)
                    buf = []
                ctl["stop"].wait(pause_ms / 1000)      # пауза между тактами; СТОП прерывает ожидание
    except Exception as e:
        status = "failed"
        log.error("Критическая ошибка имитации run_id=%d: %s", run_id, e)
    try:
        write_chunk(run_id, buf)                       # дописать неполный чанк
    except Exception as e:
        status = "failed"
        log.error("Ошибка записи в БД run_id=%d: %s", run_id, e)
    db.finish_run(run_id, status)
    ctl["status"] = status
    log.info("Имитация завершена: run_id=%d, статус=%s, тактов=%d", run_id, status, len(ctl["live"]))


def _active(run_id):
    ctl = CONTROL.get(run_id)
    return ctl if ctl and ctl["status"] == "running" else None


def toggle_pause(run_id):
    """Первый вызов - пауза, следующий - продолжить. None, если запуск не активен."""
    ctl = _active(run_id)
    if not ctl:
        return None
    if ctl["pause"].is_set():
        ctl["pause"].clear()
    else:
        ctl["pause"].set()
    paused = ctl["pause"].is_set()
    db.ex("UPDATE runs SET status = :s WHERE id = :id", s="paused" if paused else "running", id=run_id)
    log.info("Имитация run_id=%d: %s", run_id, "пауза" if paused else "продолжение")
    return paused


def stop(run_id):
    ctl = _active(run_id)
    if not ctl:
        return False
    ctl["stop"].set()
    log.info("Имитация run_id=%d: запрошен СТОП", run_id)
    return True


def live(run_id, after=0):
    """Такты из памяти (с вкладом ячеек), начиная с номера after, и сводка на текущий момент."""
    ctl = CONTROL.get(run_id)
    if not ctl:
        return None
    rows = ctl["live"]
    status = "paused" if ctl["pause"].is_set() and ctl["status"] == "running" else ctl["status"]
    return {"status": status, "total": len(rows), "rows": rows[after:],
            "summary": summary([r["class"] for r in rows])}


def mark_orphans():
    """При старте backend: незавершённые запуски и обучения помечаем как failed."""
    db.ex("UPDATE runs SET status = 'failed', finished_at = now() WHERE status IN ('running', 'paused')")
    db.ex("UPDATE models SET params = params || CAST(:p AS jsonb) WHERE params->>'status' = 'training'",
          p='{"status": "failed", "error": "backend перезапущен во время обучения"}')
