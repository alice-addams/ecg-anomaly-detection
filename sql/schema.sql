-- Этап 2. Схема БД (п. 6.2). Все id = SERIAL.
-- Выполняется при первом старте postgres (docker-entrypoint-initdb.d).

CREATE TABLE IF NOT EXISTS files (
    id          SERIAL PRIMARY KEY,
    filename    TEXT NOT NULL,
    signal_type TEXT NOT NULL CHECK (signal_type IN ('CTRL', 'ARRH')),
    split       TEXT CHECK (split IN ('train', 'valid', 'test'))
);

CREATE TABLE IF NOT EXISTS signal_rows (
    id          SERIAL PRIMARY KEY,
    file_id     INT NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    row_num     INT NOT NULL,
    p1 FLOAT, p2 FLOAT, p3 FLOAT, p4 FLOAT, p5 FLOAT, p6 FLOAT,
    signal_type TEXT
);

CREATE TABLE IF NOT EXISTS models (
    id         SERIAL PRIMARY KEY,
    name       TEXT NOT NULL,
    params     JSONB,
    thresholds JSONB,
    created_at TIMESTAMP DEFAULT now()
);

CREATE TABLE IF NOT EXISTS runs (
    id          SERIAL PRIMARY KEY,
    model_id    INT NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    file_id     INT NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    mode        TEXT NOT NULL CHECK (mode IN ('full', 'stream')),
    status      TEXT NOT NULL DEFAULT 'running',
    started_at  TIMESTAMP DEFAULT now(),
    finished_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS run_results (
    id      SERIAL PRIMARY KEY,
    run_id  INT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    row_num INT NOT NULL,
    p1 FLOAT, p2 FLOAT, p3 FLOAT, p4 FLOAT, p5 FLOAT, p6 FLOAT,
    class   TEXT CHECK (class IN ('normal', 'border', 'anomaly')),
    score   FLOAT
);

CREATE INDEX IF NOT EXISTS idx_signal_rows_file_id ON signal_rows(file_id);
CREATE INDEX IF NOT EXISTS idx_run_results_run_id  ON run_results(run_id);
