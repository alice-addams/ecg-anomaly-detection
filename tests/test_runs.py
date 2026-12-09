from src.backend.series import series_lengths, summary


def test_series():
    c = ["normal", "anomaly", "anomaly", "border", "anomaly", "normal", "anomaly", "anomaly", "anomaly"]
    assert series_lengths(c) == [2, 1, 3]
    s = summary(c)
    assert s["series_count"] == 3 and s["anomaly"] == 6 and s["border"] == 1 and s["rows"] == 9
    assert summary([])["series_count"] == 0
