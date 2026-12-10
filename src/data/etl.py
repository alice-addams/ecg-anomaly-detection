"""ETL (п. 3): чтение CSV, проверка, очистка, запись в БД."""
import os
import re
import pandas as pd
from src.utils.logging_setup import setup_logging

log = setup_logging("backend")
COLS = ["p1", "p2", "p3", "p4", "p5", "p6"]                          # имена в БД
SRC_COLS = ["K_p", "K_n", "B", "std_K_p", "std_K_n", "std_B"]        # заголовки в CSV (по порядку p1..p6)


def signal_type(filename):
    """CTRL / ARRH по префиксу имени (регистр совпадает) или None."""
    m = re.match(r"(CTRL|ARRH)", os.path.basename(filename))
    return m.group(1) if m else None


def read_csv(src):
    """Читает CSV: столбцов может быть 6 и больше, берутся только SRC_COLS (по заголовкам, порядок
    в файле не важен). Нечисловые значения в этих столбцах -> ValueError.
    Индекс = исходный номер строки данных (с 1)."""
    df = pd.read_csv(src, usecols=lambda c: c.strip() in SRC_COLS, dtype=float, skip_blank_lines=False)
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in SRC_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"нет столбцов с заголовками: {', '.join(missing)}")
    df = df[SRC_COLS]
    df.columns = COLS
    df.index = range(1, len(df) + 1)
    return df


def clean(df):
    """Удаляет пустые, нули (в любом параметре) и полные дубликаты (остаётся первый).
    Возвращает (чистый df с номерами 1..N, {причина: [исходные номера]})."""
    removed = {}
    bad = df.isna().any(axis=1)
    removed["пустые"] = df.index[bad].tolist()
    df = df[~bad]
    bad = (df == 0).any(axis=1)
    removed["нули"] = df.index[bad].tolist()
    df = df[~bad]
    bad = df.duplicated()
    removed["дубликаты"] = df.index[bad].tolist()
    df = df[~bad]
    return df.reset_index(drop=True), removed


def _reject(filename, reason):
    log.error("Файл %s отклонён: %s", filename, reason)
    return {"status": "rejected", "filename": filename, "reason": reason}


def process(src, filename, max_removed=0.2):
    """Полный цикл для одного файла. status: loaded | ignored | rejected | invalid."""
    stype = signal_type(filename)
    if stype is None:
        log.warning("Файл %s без префикса CTRL/ARRH, пропущен", filename)
        return {"status": "ignored", "filename": filename}

    try:
        df = read_csv(src)
    except pd.errors.EmptyDataError:
        return _reject(filename, "файл пустой")
    except Exception as e:
        log.error("Ошибка загрузки %s: %s", filename, e)
        return {"status": "invalid", "filename": filename, "reason": str(e)}

    n0 = len(df)
    if n0 == 0:
        return _reject(filename, "файл пустой")
    df, removed = clean(df)
    n_removed = n0 - len(df)

    if n_removed:
        log.info("Удалено %d строк в %s: %s", n_removed, filename,
                 ", ".join(f"{k}={len(v)}" for k, v in removed.items()))
        for reason, nums in removed.items():
            if nums:
                log.info("Файл %s, %s, исходные строки: %s", filename, reason, nums)
    share = n_removed / n0
    if len(df) == 0 or share > max_removed:
        return _reject(filename, f"удалено {share:.0%} (порог {max_removed:.0%})")

    from src.backend import db
    try:
        file_id = db.add_file(filename, stype)
        try:
            db.add_rows(file_id, stype, df.values.tolist())
        except Exception:
            db.delete_file(file_id)     # не оставляем файл без строк
            raise
    except Exception as e:
        log.error("Ошибка записи в БД (%s): %s", filename, e)
        raise
    log.info("Файл %s загружен, тип=%s, строк до=%d, после=%d", filename, stype, n0, len(df))
    return {"status": "loaded", **db.get_file(file_id), "rows_before": n0,
            "removed": {k: len(v) for k, v in removed.items()}}
