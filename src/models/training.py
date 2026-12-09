"""Обучение, подбор гиперпараметров, оценка, сохранение и загрузка модели (п. 4). Без FastAPI.

Контракт модуля модели m: NAME, SEARCH (пространство RandomizedSearchCV),
Model - sklearn-estimator с fit(X, y) (учится только на строках y == 0, скейлер внутри)
и anomaly_score(X) (больше = аномальнее).
"""
import hashlib
import json
import math
import os
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV

N_FEATURES = 6


def control_rows(X, y=None):
    """Строки контроля (y == 0). Без y - все строки."""
    X = np.asarray(X, dtype=float)
    return X if y is None else X[np.asarray(y) == 0]


def classify(scores, th):
    return np.where(scores >= th["anomaly"], "anomaly",
                    np.where(scores >= th["border"], "border", "normal"))


def py(v):
    return v.item() if hasattr(v, "item") else v


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def make_folds(y, groups, seed, k=5):
    """GroupKFold по файлам. Перемешивание подбирается так, чтобы в каждом test-фолде были оба класса."""
    k = min(k, len(np.unique(groups)))
    Z = np.zeros((len(y), 1))
    for attempt in range(200):
        folds = list(GroupKFold(n_splits=k, shuffle=True, random_state=seed + attempt).split(Z, y, groups))
        if all(len(np.unique(y[te])) == 2 for _, te in folds):
            return folds
    raise ValueError("Не удалось построить фолды с обоими классами в каждом test-фолде")


def search(m, pool, seed, n_iter, state, log):
    """RandomizedSearchCV; метрика - ROC-AUC на уровне файла (средний score файла)."""
    X = pd.DataFrame(np.vstack([f["X"] for f in pool]))
    y = np.concatenate([np.full(len(f["X"]), int(f["signal_type"] == "ARRH")) for f in pool])
    groups = np.concatenate([np.full(len(f["X"]), f["id"]) for f in pool])
    folds = make_folds(y, groups, seed)
    k = len(folds)
    n_it = n_iter
    if all(isinstance(v, list) for v in m.SEARCH.values()):      # конечная сетка
        n_it = min(n_iter, math.prod(len(v) for v in m.SEARCH.values()))
    state.update(stage="search", n_iter=n_it, iteration=0)
    aucs, history = [], []

    def scorer(est, Xt, yt):
        d = pd.DataFrame({"g": groups[Xt.index.to_numpy()], "s": est.anomaly_score(Xt), "y": np.asarray(yt)})
        d = d.groupby("g").agg(s=("s", "mean"), y=("y", "first"))
        auc = float(roc_auc_score(d["y"], d["s"]))
        aucs.append(auc)
        it = (len(aucs) - 1) // k + 1
        state.update(iteration=it, fold=(len(aucs) - 1) % k + 1)
        if len(aucs) % k == 0:                                   # итерация завершена
            params = {p: py(v) for p, v in est.get_params().items() if p != "random_state"}
            mean = float(np.mean(aucs[-k:]))
            history.append({"iteration": it, "params": params, "roc_auc": mean})
            state.update(last_roc_auc=mean)
            log.debug("Итерация %d/%d: %s, roc_auc=%.3f", it, n_it, params, mean)
        return auc

    rs = RandomizedSearchCV(m.Model(random_state=seed), m.SEARCH, n_iter=n_it, scoring=scorer, cv=folds,
                            refit=False, random_state=seed, error_score="raise", n_jobs=1)
    rs.fit(X, y)
    best = {p: py(v) for p, v in rs.best_params_.items()}
    cv = {"best_roc_auc": float(rs.best_score_), "n_iter": n_it, "n_splits": k, "history": history}
    return best, cv


def evaluate(est, th, items, file_share):
    """Метрики на выборке: ROC-AUC по файлам, матрица ошибок по файлам, FPR по строкам контроля."""
    if not items:
        return {"n_files": 0}
    files, ctrl_classes = [], []
    for f in items:
        s = est.anomaly_score(f["X"])
        c = classify(s, th)
        share = float(np.mean(c == "anomaly"))
        files.append({"file_id": f["id"], "signal_type": f["signal_type"], "mean_score": float(s.mean()),
                      "anomaly_share": share, "border_share": float(np.mean(c == "border")),
                      "predicted": "ARRH" if share > file_share else "CTRL"})
        if f["signal_type"] == "CTRL":
            ctrl_classes.append(c)
    y = np.array([int(r["signal_type"] == "ARRH") for r in files])
    pred = np.array([r["predicted"] == "ARRH" for r in files])
    auc = float(roc_auc_score(y, [r["mean_score"] for r in files])) if len(np.unique(y)) == 2 else None
    out = {"n_files": len(files), "roc_auc": auc, "files": files,
           "confusion_matrix": {"tn": int(((y == 0) & ~pred).sum()), "fp": int(((y == 0) & pred).sum()),
                                "fn": int(((y == 1) & ~pred).sum()), "tp": int(((y == 1) & pred).sum())}}
    if ctrl_classes:
        c = np.concatenate(ctrl_classes)
        out["fpr_rows_anomaly"] = float(np.mean(c == "anomaly"))
        out["fpr_rows_border_or_above"] = float(np.mean(c != "normal"))
    return out


def run_training(m, req, state, log, store):
    """Фоновая задача. req: model_id, seed, n_iter, params, percentiles, file_share,
    files=[{id, signal_type, split, X}]. Ход и результат - в state."""
    try:
        _run(m, req, state, log, store)
    except Exception as e:
        log.error("Ошибка обучения model_id=%s: %s", req["model_id"], e, exc_info=True)
        state.update(status="failed", error=str(e))
    with open(os.path.join(store, "last_training.json"), "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, default=str)


def _run(m, req, state, log, store):
    t0 = time.time()
    mid, seed, files = req["model_id"], req["seed"], req["files"]
    log.info("Запуск обучения: model_id=%d, seed=%d, файлов=%d", mid, seed, len(files))

    def pick(split, typ=None):
        return [f for f in files if f["split"] == split and (typ is None or f["signal_type"] == typ)]

    def stack(items):
        return np.vstack([f["X"] for f in items])

    def labels(items):
        return np.concatenate([np.full(len(f["X"]), int(f["signal_type"] == "ARRH")) for f in items])

    train, valid_ctrl = pick("train"), pick("valid", "CTRL")
    if not pick("train", "CTRL") or not valid_ctrl:
        raise ValueError("Нужны контрольные файлы в train и valid")

    if req["params"]:
        best, cv = dict(req["params"]), None
        log.info("Заданы фиксированные параметры %s, подбор пропущен", best)
    else:
        best, cv = search(m, pick("train") + pick("valid"), seed, req["n_iter"], state, log)

    state.update(stage="final_fit")
    X_tr, y_tr = stack(train), labels(train)
    est = m.Model(**best, random_state=seed).fit(X_tr, y_tr)      # учится только на контроле

    p_b, p_a = req["percentiles"]
    sv = est.anomaly_score(stack(valid_ctrl))
    th = {"border": float(np.percentile(sv, p_b)), "anomaly": float(np.percentile(sv, p_a))}
    Xc = control_rows(X_tr, y_tr)
    med = np.median(Xc, axis=0)
    mad = np.median(np.abs(Xc - med), axis=0)

    state.update(stage="evaluation")
    metrics = {s: evaluate(est, th, pick(s), req["file_share"]) for s in ("valid", "test")}

    state.update(stage="saving")
    path = os.path.join(store, f"model_{mid}")
    joblib.dump(est, path + ".joblib")
    meta = {"name": m.NAME, "model_id": mid, "seed": seed, "params": best, "thresholds": th,
            "percentiles": [p_b, p_a], "file_share": req["file_share"], "n_features": N_FEATURES,
            "split": {str(f["id"]): f["split"] for f in files},
            "median": med.tolist(), "mad": mad.tolist(), "cv": cv, "metrics": metrics,
            "sklearn_version": sklearn.__version__, "joblib_sha256": sha256(path + ".joblib"),
            "created_at": datetime.now().isoformat(timespec="seconds")}
    with open(path + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)

    state.update(status="finished", stage="done", params=best, thresholds=th, cv=cv, metrics=metrics,
                 seconds=round(time.time() - t0, 1))
    t = metrics["test"]
    log.info("Обучение завершено: model_id=%d, cv_roc_auc=%s, test_roc_auc=%s, fpr_rows_anomaly=%s",
             mid, cv and round(cv["best_roc_auc"], 3), t.get("roc_auc"), t.get("fpr_rows_anomaly"))


def load(m, store, model_id):
    """Загрузка модели с проверкой консистентности.
    FileNotFoundError - модели нет; ValueError - файлы неконсистентны."""
    base = os.path.join(store, f"model_{model_id}")
    if not (os.path.exists(base + ".json") and os.path.exists(base + ".joblib")):
        raise FileNotFoundError(base)
    with open(base + ".json", encoding="utf-8") as f:
        meta = json.load(f)
    need = ("name", "n_features", "thresholds", "median", "mad", "joblib_sha256",
            "sklearn_version", "seed", "params", "split")
    if any(k not in meta for k in need):
        raise ValueError("в описании модели не хватает полей")
    if meta["name"] != m.NAME:
        raise ValueError(f"модель принадлежит {meta['name']}, а не {m.NAME}")
    if meta["n_features"] != N_FEATURES:
        raise ValueError("число признаков не совпадает")
    if sha256(base + ".joblib") != meta["joblib_sha256"]:
        raise ValueError("контрольная сумма весов не совпала")
    if meta["sklearn_version"] != sklearn.__version__:
        raise ValueError(f"версия sklearn {meta['sklearn_version']} != {sklearn.__version__}")
    est = joblib.load(base + ".joblib")
    if not isinstance(est, m.Model) or not hasattr(est, "scaler_"):
        raise ValueError("файл весов не содержит обученной модели")
    return est, meta
