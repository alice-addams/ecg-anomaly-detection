"""Функции без Qt (их можно тестировать отдельно)."""
from itertools import zip_longest

BASE = {"border": (255, 243, 176), "anomaly": (255, 179, 179)}      # фон строки: жёлтый / красный
STRONG = {"border": (255, 200, 0), "anomaly": (240, 70, 70)}        # насыщенный - для ячеек с большим вкладом


def cell_color(cls, contributions, col):
    """Цвет фона ячейки. col: 0 - №, 1..6 - параметры, 7 - класс, 8 - score. None - без заливки."""
    if cls not in BASE:
        return None
    t = 0.0
    if contributions and 1 <= col <= 6 and max(contributions) > 0:
        t = contributions[col - 1] / max(contributions)             # вклад ячейки относительно максимума строки
    return tuple(int(b + (s - b) * t) for b, s in zip(BASE[cls], STRONG[cls]))


def fmt(x):
    return "-" if x is None else f"{x:.3f}" if isinstance(x, float) else str(x)


def progress_pct(p):
    """Процент выполнения обучения по ответу сервиса модели (поле progress)."""
    p = p or {}
    stage, it, n = p.get("stage"), p.get("iteration") or 0, p.get("n_iter") or 0
    if stage == "search" and n:
        return min(int(90 * it / n), 90)
    return {"final_fit": 92, "evaluation": 95, "saving": 98}.get(stage, 0)


def progress_text(p):
    p = p or {}
    s = f"этап: {p.get('stage', '...')}"
    if p.get("stage") == "search":
        s += f", итерация {p.get('iteration', 0)}/{p.get('n_iter', '?')}"
        if p.get("last_roc_auc") is not None:
            s += f", ROC-AUC={p['last_roc_auc']:.3f}"
    return s


def summary_text(s):
    if not s or not s.get("rows"):
        return "нет данных"
    lens = s["series_lengths"]
    tail = ", ..." if len(lens) > 30 else ""
    return (f"строк: {s['rows']} | normal: {s['normal']} | border: {s['border']} | anomaly: {s['anomaly']} "
            f"({s['anomaly_share']:.1%}) | серий аномалий: {s['series_count']}, длины: "
            f"{', '.join(map(str, lens[:30]))}{tail}")


def model_row(m):
    """Строка таблицы моделей (без матрицы ошибок и FPR - они в резюме справа)."""
    p = m.get("params") or {}
    met = p.get("metrics") or {}
    v, t = met.get("valid") or {}, met.get("test") or {}
    return [m["id"], m["name"], p.get("status", "-"), p.get("seed", "-"),
            fmt((p.get("cv") or {}).get("best_roc_auc")), fmt(v.get("roc_auc")), fmt(t.get("roc_auc"))]


def confusion_metrics(cm):
    """accuracy, recall, precision, F1, FPR по матрице ошибок (положительный класс - ARRH). None - деление на 0."""
    tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]

    def div(a, b):
        return a / b if b else None

    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    f1 = div(2 * prec * rec, prec + rec) if prec is not None and rec is not None else None
    return {"accuracy": div(tp + tn, tn + fp + fn + tp), "recall": rec, "precision": prec,
            "f1": f1, "fpr": div(fp, fp + tn)}


def _val(x):
    return "н/д" if x is None else f"{x:.3f}"


def _three_columns(cols):
    """cols = [(заголовок, [имена])] -> текст в три колонки."""
    heads = [f"{t} ({len(c)})" for t, c in cols]
    widths = [max([len(hd)] + [len(x) for x in c]) + 3 for hd, (_, c) in zip(heads, cols)]
    lines = ["".join(hd.ljust(w) for hd, w in zip(heads, widths)).rstrip(),
             "".join(("-" * (w - 2)).ljust(w) for w in widths).rstrip()]
    for row in zip_longest(*[c for _, c in cols], fillvalue=""):
        lines.append("".join(x.ljust(w) for x, w in zip(row, widths)).rstrip())
    return lines


def model_summary(m, names=None):
    """Текстовое резюме обучения выбранной модели. names - {file_id: имя файла} для моделей без списков файлов."""
    names = names or {}
    p = m.get("params") or {}
    head = f"МОДЕЛЬ #{m['id']}: {m['name']}  (seed {p.get('seed', '-')}, статус: {p.get('status', '-')})"
    if p.get("status") != "finished":
        return head + "\n" + (f"Ошибка: {p['error']}" if p.get("error") else "Резюме появится после завершения обучения.")
    met = p.get("metrics") or {}
    test, valid = met.get("test") or {}, met.get("valid") or {}
    out = [head, "", "1. ФАЙЛЫ ВЫБОРОК"]

    files, note = p.get("files"), None
    if not files:                                    # модель обучена до обновления: известны только valid и test
        def by_ids(s):
            return sorted(names.get(f["file_id"], f"id={f['file_id']}") for f in (met.get(s) or {}).get("files", []))
        files = {"train": [], "valid": by_ids("valid"), "test": by_ids("test")}
        note = "Список train недоступен: модель обучена до обновления (переобучите модель, чтобы он сохранялся)."
    out += _three_columns([("Train", files.get("train", [])), ("Valid", files.get("valid", [])),
                           ("Test", files.get("test", []))])
    if note:
        out.append(note)

    out += ["", "2. ПАРАМЕТРЫ МОДЕЛИ"]
    cv = p.get("cv")
    if cv:
        out.append(f"Подбор: RandomizedSearchCV, итераций {cv['n_iter']}, фолдов {cv['n_splits']} (по файлам), "
                   f"лучший CV ROC-AUC = {_val(cv['best_roc_auc'])}")
    else:
        out.append("Подбор не выполнялся (параметры заданы вручную)")
    out.append("Гиперпараметры:")
    hp = p.get("hyperparams") or {}
    out += [f"  {k} = {v}" for k, v in hp.items()] or ["  (по умолчанию)"]
    pc = p.get("percentiles") or [None, None]
    th = m.get("thresholds") or {}
    lab = lambda x: f"{x:g}-й процентиль" if x else "процентиль"
    out.append("Пороги score (по контрольным файлам valid):")
    out.append(f"  граница, border ({lab(pc[0])}) = {th.get('border', 'н/д')}")
    out.append(f"  аномалия, anomaly ({lab(pc[1])}) = {th.get('anomaly', 'н/д')}")

    out += ["", "3. МАТРИЦА ОШИБОК (test, по файлам; положительный класс - аритмия ARRH)"]
    cm = test.get("confusion_matrix")
    if cm:
        out += ["                       Предсказано CTRL   Предсказано ARRH",
                f"Факт CTRL (норма)      TN = {cm['tn']:<13} FP = {cm['fp']}",
                f"Факт ARRH (аритмия)    FN = {cm['fn']:<13} TP = {cm['tp']}",
                "Файл считается аритмичным, если более 5% его строк получили класс anomaly."]
    else:
        out.append("нет данных")

    out += ["", "4. МЕТРИКИ (test, по файлам, если не указано иное)"]
    if cm:
        c = confusion_metrics(cm)
        out += ["Общее качество",
                f"  Accuracy (доля верно классифицированных файлов) = {_val(c['accuracy'])}",
                "Обнаружение аритмии",
                f"  Recall (чувствительность: доля найденных аритмичных файлов) = {_val(c['recall'])}",
                f"  Precision (точность тревог: доля действительно аритмичных среди помеченных) = {_val(c['precision'])}",
                f"  F1 (гармоническое среднее Precision и Recall) = {_val(c['f1'])}",
                "Ложные срабатывания",
                f"  FPR файлов (доля контрольных файлов, ошибочно помеченных аритмичными) = {_val(c['fpr'])}"]
    else:
        out.append("Нет данных по файлам")
    out.append(f"  FPR строк (доля нормальных строк контроля, помеченных как anomaly) = {_val(test.get('fpr_rows_anomaly'))}")
    out += ["Разделяющая способность",
            f"  ROC-AUC test (насколько score отделяет аритмичные файлы от контрольных; 0.5 - случайно, 1.0 - идеально) = {_val(test.get('roc_auc'))}",
            f"  ROC-AUC valid (то же на valid; подбор параметров его видел, оценка оптимистична) = {_val(valid.get('roc_auc'))}"]
    return "\n".join(out)
