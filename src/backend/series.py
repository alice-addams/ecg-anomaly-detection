"""Серии аномалий (п. 5.1, 5.2): серия = подряд идущие строки класса anomaly."""


def series_lengths(classes):
    out, n = [], 0
    for c in classes:
        if c == "anomaly":
            n += 1
        elif n:
            out.append(n)
            n = 0
    if n:
        out.append(n)
    return out


def summary(classes):
    classes = list(classes)
    n = len(classes)
    s = series_lengths(classes)
    cnt = {k: classes.count(k) for k in ("normal", "border", "anomaly")}
    return {"rows": n, **cnt, "anomaly_share": round(cnt["anomaly"] / n, 4) if n else 0.0,
            "series_count": len(s), "series_lengths": s}
