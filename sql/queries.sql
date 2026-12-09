-- Типовые запросы (параметры в стиле psycopg2: %s)

-- files
INSERT INTO files (filename, signal_type, split) VALUES (%s, %s, %s) RETURNING id;
SELECT f.id, f.filename, f.signal_type, f.split, COUNT(r.id) AS row_count
  FROM files f LEFT JOIN signal_rows r ON r.file_id = f.id
 GROUP BY f.id ORDER BY f.id;
SELECT f.id, f.filename, f.signal_type, f.split, COUNT(r.id) AS row_count
  FROM files f LEFT JOIN signal_rows r ON r.file_id = f.id
 WHERE f.id = %s GROUP BY f.id;
UPDATE files SET split = %s WHERE id = %s;
DELETE FROM files WHERE id = %s;

-- signal_rows
INSERT INTO signal_rows (file_id, row_num, p1, p2, p3, p4, p5, p6, signal_type)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
SELECT row_num, p1, p2, p3, p4, p5, p6 FROM signal_rows
 WHERE file_id = %s ORDER BY row_num;
SELECT f.split, f.signal_type, COUNT(*) AS files
  FROM files f GROUP BY f.split, f.signal_type ORDER BY 1, 2;

-- models
INSERT INTO models (name, params, thresholds) VALUES (%s, %s, %s) RETURNING id;
SELECT * FROM models ORDER BY id;
SELECT * FROM models WHERE id = %s;
DELETE FROM models WHERE id = %s;

-- runs
INSERT INTO runs (model_id, file_id, mode) VALUES (%s, %s, %s) RETURNING id;
UPDATE runs SET status = %s, finished_at = now() WHERE id = %s;
SELECT * FROM runs ORDER BY id DESC;
SELECT * FROM runs WHERE id = %s;

-- run_results
INSERT INTO run_results (run_id, row_num, p1, p2, p3, p4, p5, p6, class, score)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
SELECT row_num, p1, p2, p3, p4, p5, p6, class, score FROM run_results
 WHERE run_id = %s ORDER BY row_num LIMIT %s OFFSET %s;

-- сводка по запуску: число строк по классам
SELECT class, COUNT(*) AS n FROM run_results WHERE run_id = %s GROUP BY class;
