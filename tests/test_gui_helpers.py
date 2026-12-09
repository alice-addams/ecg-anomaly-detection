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
    assert h.model_row(m)[4:7] == ["0.900", "0.880", "0.850"]
