import json, os
from sqlalchemy import create_engine, text
from src.utils.logging_setup import setup_logging

log = setup_logging("backend")

URL = "postgresql+psycopg2://{u}:{p}@{h}:{port}/{d}".format(
    u=os.getenv("POSTGRES_USER"), p=os.getenv("POSTGRES_PASSWORD"),
    h=os.getenv("POSTGRES_HOST", "localhost"), port=os.getenv("POSTGRES_PORT", "5432"),
    d=os.getenv("POSTGRES_DB"))
engine = create_engine(URL, pool_pre_ping=True)

def q(sql, **p):
    log.debug("SQL: %s %s", " ".join(sql.split()), p)
    with engine.connect() as c:
        return [dict(r) for r in c.execute(text(sql), p).mappings()]

def q1(sql, **p):
    rows = q(sql, **p)
    return rows[0] if rows else None

def ex(sql, many=None, **p):
    """INSERT/UPDATE/DELETE. many=список словарей -> executemany. Возвращает число строк."""
    log.debug("SQL: %s", " ".join(sql.split()))
    with engine.begin() as c:
        return c.execute(text(sql), many if many else p).rowcount

def insert_id(sql, **p):
    log.debug("SQL: %s %s", " ".join(sql.split()), p)
    with engine.begin() as c:
        return c.execute(text(sql + " RETURNING id"), p).scalar()

def ping():
    with engine.connect() as c:
        c.execute(text("SELECT 1"))

# files
def add_file(filename, signal_type, split=None):
    return insert_id("INSERT INTO files (filename, signal_type, split) VALUES (:f, :t, :s)",
                     f=filename, t=signal_type, s=split)

FILE_SQL = """SELECT f.*, COUNT(r.id) AS row_count FROM files f
              LEFT JOIN signal_rows r ON r.file_id = f.id {where} GROUP BY f.id ORDER BY f.id"""
def list_files():
    return q(FILE_SQL.format(where=""))

def get_file(file_id):
    return q1(FILE_SQL.format(where="WHERE f.id = :id"), id=file_id)

def delete_file(file_id):
    return ex("DELETE FROM files WHERE id = :id", id=file_id)

# signal_rows
def add_rows(file_id, signal_type, rows):
    data = [dict(f=file_id, n=i, p1=r[0], p2=r[1], p3=r[2], p4=r[3], p5=r[4], p6=r[5], t=signal_type)
            for i, r in enumerate(rows, 1)]
    ex("INSERT INTO signal_rows (file_id,row_num,p1,p2,p3,p4,p5,p6,signal_type) "
       "VALUES (:f,:n,:p1,:p2,:p3,:p4,:p5,:p6,:t)", many=data)

def get_rows(file_id):
    return q("SELECT row_num,p1,p2,p3,p4,p5,p6 FROM signal_rows WHERE file_id=:id ORDER BY row_num", id=file_id)

# models
def add_model(name, params, thresholds):
    return insert_id("INSERT INTO models (name, params, thresholds) "
                     "VALUES (:n, CAST(:p AS jsonb), CAST(:t AS jsonb))",
                     n=name, p=json.dumps(params), t=json.dumps(thresholds))

def list_models():
    return q("SELECT * FROM models ORDER BY id")

def get_model(model_id):
    return q1("SELECT * FROM models WHERE id=:id", id=model_id)

def delete_model(model_id):
    return ex("DELETE FROM models WHERE id=:id", id=model_id)

# runs
def add_run(model_id, file_id, mode):
    return insert_id("INSERT INTO runs (model_id,file_id,mode) VALUES (:m,:f,:mode)",
                     m=model_id, f=file_id, mode=mode)

def finish_run(run_id, status):
    return ex("UPDATE runs SET status=:s, finished_at=now() WHERE id=:id", s=status, id=run_id)

def list_runs():
    return q("SELECT * FROM runs ORDER BY id DESC")

def get_run(run_id):
    return q1("SELECT * FROM runs WHERE id=:id", id=run_id)

# run_results
def add_results(run_id, results):
    data = [dict(r=run_id, n=x[0], p1=x[1], p2=x[2], p3=x[3], p4=x[4], p5=x[5], p6=x[6], c=x[7], s=x[8])
            for x in results]
    ex("INSERT INTO run_results (run_id,row_num,p1,p2,p3,p4,p5,p6,class,score) "
       "VALUES (:r,:n,:p1,:p2,:p3,:p4,:p5,:p6,:c,:s)", many=data)

def get_results(run_id, limit=100, offset=0):
    return q("""SELECT row_num,p1,p2,p3,p4,p5,p6,class,score FROM run_results
                WHERE run_id=:id ORDER BY row_num LIMIT :l OFFSET :o""", id=run_id, l=limit, o=offset)
