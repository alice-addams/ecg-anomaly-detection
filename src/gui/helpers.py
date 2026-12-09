"""Функции без Qt (их можно тестировать отдельно)."""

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
    """Строка таблицы моделей: метрики из params (п. 4.5)."""
    p = m.get("params") or {}
    met = p.get("metrics") or {}
    v, t = met.get("valid") or {}, met.get("test") or {}
    cm = t.get("confusion_matrix")
    return [m["id"], m["name"], p.get("status", "-"), p.get("seed", "-"),
            fmt((p.get("cv") or {}).get("best_roc_auc")), fmt(v.get("roc_auc")), fmt(t.get("roc_auc")),
            fmt(t.get("fpr_rows_anomaly")),
            f"TN={cm['tn']} FP={cm['fp']} FN={cm['fn']} TP={cm['tp']}" if cm else "-"]
