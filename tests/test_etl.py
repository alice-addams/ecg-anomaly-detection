import io
from src.data import etl

CSV = "a,b,c,d,e,f\n" + "\n".join([
    "1,2,3,4,5,6",      # 1 ок
    "1,2,3,4,5,6",      # 2 дубликат
    "1,,3,4,5,6",       # 3 пустое
    "0,2,3,4,5,6",      # 4 ноль
    "7,8,9,10,11,12",   # 5 ок
])


def test_clean():
    df, rm = etl.clean(etl.read_csv(io.StringIO(CSV)))
    assert rm == {"пустые": [3], "нули": [4], "дубликаты": [2]}
    assert len(df) == 2 and list(df.index) == [0, 1]


def test_prefix():
    assert etl.signal_type("CTRL_01.csv") == "CTRL" and etl.signal_type("ARRH_9.csv") == "ARRH"
    assert etl.signal_type("ctrl_01.csv") is None and etl.signal_type("x.csv") is None


def test_reject_ignore_invalid():
    assert etl.process(io.StringIO(CSV), "CTRL_x.csv", 0.2)["status"] == "rejected"     # удалено 60% > 20%
    assert etl.process(io.StringIO(CSV), "other.csv")["status"] == "ignored"
    assert etl.process(io.StringIO(""), "ARRH_e.csv")["status"] == "rejected"
    assert etl.process(io.StringIO("a,b\n1,2\n"), "ARRH_b.csv")["status"] == "invalid"
    assert etl.process(io.StringIO("a,b,c,d,e,f\n1,x,3,4,5,6\n"), "ARRH_t.csv")["status"] == "invalid"
