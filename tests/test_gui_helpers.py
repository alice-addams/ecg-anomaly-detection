from src.gui import helpers as h


def test_colors_and_progress():
    assert h.cell_color("normal", None, 1) is None
    z = [0.5, 4.0, 1.0, 0.0, 0.2, 0.1]
    assert h.cell_color("anomaly", z, 2) == h.STRONG["anomaly"]      # максимальный вклад - насыщенный цвет
    assert h.cell_color("anomaly", z, 4) == h.BASE["anomaly"]
    assert h.cell_color("border", z, 0) == h.BASE["border"]
    assert h.progress_pct({"stage": "search", "iteration": 15, "n_iter": 30}) == 45
    assert h.progress_pct({"stage": "saving"}) == 98 and h.progress_pct(None) == 0


def test_texts():
    s = {"rows": 10, "normal": 5, "border": 1, "anomaly": 4, "anomaly_share": 0.4,
         "series_count": 2, "series_lengths": [3, 1]}
    assert "серий аномалий: 2" in h.summary_text(s)
    m = {"id": 1, "name": "gmm", "params": {"status": "finished", "seed": 42, "cv": {"best_roc_auc": 0.9},
         "metrics": {"valid": {"roc_auc": 0.88}, "test": {"roc_auc": 0.85, "fpr_rows_anomaly": 0.011,
         "confusion_matrix": {"tn": 7, "fp": 0, "fn": 2, "tp": 17}}}}}
    row = h.model_row(m)
    assert len(row) == 7 and row[4:7] == ["0.900", "0.880", "0.850"]


def test_confusion_metrics():
    c = h.confusion_metrics({"tn": 7, "fp": 0, "fn": 2, "tp": 17})
    assert round(c["accuracy"], 3) == 0.923 and c["fpr"] == 0 and c["precision"] == 1
    assert round(c["recall"], 3) == 0.895 and round(c["f1"], 3) == 0.944
    assert h.confusion_metrics({"tn": 0, "fp": 0, "fn": 0, "tp": 0})["f1"] is None


def _model(files=True):
    p = {"status": "finished", "seed": 42, "hyperparams": {"n_components": 3},
         "cv": {"best_roc_auc": 0.9, "n_iter": 30, "n_splits": 5, "history": []}, "percentiles": [95, 99],
         "metrics": {"valid": {"roc_auc": 0.88, "files": [{"file_id": 2}]},
                     "test": {"roc_auc": 0.85, "fpr_rows_anomaly": 0.011, "files": [{"file_id": 3}],
                              "confusion_matrix": {"tn": 7, "fp": 0, "fn": 2, "tp": 17}}}}
    if files:
        p["files"] = {"train": ["CTRL_1.csv"], "valid": ["CTRL_2.csv", "ARRH_1.csv"], "test": ["CTRL_3.csv"]}
    return {"id": 5, "name": "gmm", "params": p, "thresholds": {"border": 0.5, "anomaly": 0.7}}


def test_model_summary():
    s = h.model_summary(_model())
    for part in ("Train (1)", "Valid (2)", "Test (1)", "ARRH_1.csv", "n_components = 3", "95-й процентиль",
                 "TN = 7", "Accuracy (", "Recall (", "Precision (", "F1 (", "FPR файлов (", "FPR строк (", "0.923"):
        assert part in s, part
    old = h.model_summary(_model(files=False), {2: "CTRL_2.csv"})        # модель без списков файлов
    assert "CTRL_2.csv" in old and "id=3" in old and "Список train недоступен" in old
    assert "Ошибка: boom" in h.model_summary({"id": 1, "name": "gmm", "params": {"status": "failed", "error": "boom"}})
