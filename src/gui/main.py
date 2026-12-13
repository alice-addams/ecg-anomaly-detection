"""GUI (п. 7):  python -m src.gui.main   (адрес backend: переменная BACKEND_URL)"""
import glob
import json
import os
import sys

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontDatabase
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox,
                               QFileDialog, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QSplitter, QTableWidget,
                               QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from src.gui import api, helpers
from src.gui.worker import run_async

MODEL_NAMES = ["isolation_forest", "gmm", "mahalanobis"]


def hbox(*items):
    lay = QHBoxLayout()
    for it in items:
        lay.addStretch() if it is None else lay.addWidget(it)
    return lay


def make_table(headers):
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    t.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    t.horizontalHeader().setStretchLastSection(True)
    return t


def fill_table(t, rows):
    t.setRowCount(len(rows))
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            t.setItem(i, j, QTableWidgetItem(str(v)))
    t.resizeColumnsToContents()


def selected_id(t):
    r = t.currentRow()
    return int(t.item(r, 0).text()) if r >= 0 else None


# ---------------------------------------------------------------- Данные
class DataTab(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.names = {}                                  # {file_id: имя файла}
        self.thr = QDoubleSpinBox()
        self.thr.setRange(0, 100)
        self.thr.setValue(20)
        self.thr.setSuffix(" %")
        b_files, b_dir = QPushButton("Загрузить CSV..."), QPushButton("Загрузить папку...")
        b_del, b_ref = QPushButton("Удалить выбранный"), QPushButton("Обновить")
        b_files.clicked.connect(self.pick_files)
        b_dir.clicked.connect(self.pick_dir)
        b_del.clicked.connect(self.delete)
        b_ref.clicked.connect(self.refresh)
        self.table = make_table(["ID", "Файл", "Тип", "Выборка", "Строк"])
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setMaximumHeight(130)
        lay = QVBoxLayout(self)
        lay.addLayout(hbox(QLabel("Порог отбраковки файла (доля удалённых строк):"), self.thr,
                           b_files, b_dir, b_del, b_ref, None))
        lay.addWidget(self.table)
        lay.addWidget(QLabel("Отчёт о загрузке:"))
        lay.addWidget(self.report)

    def pick_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "CSV-файлы", "", "CSV (*.csv)")
        if paths:
            self.upload(paths)

    def pick_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Папка с CSV")
        if d:
            self.upload(sorted(glob.glob(os.path.join(d, "*.csv"))))

    def upload(self, paths):
        thr = self.thr.value() / 100

        def job():
            out = []
            for p in paths:
                name = os.path.basename(p)
                try:
                    r = api.upload(p, thr)
                    if r["status"] == "ignored":
                        out.append(f"{name}: пропущен (нет префикса CTRL/ARRH)")
                    else:
                        out.append(f"{name}: загружен ({r['signal_type']}), строк={r['row_count']}, "
                                   f"удалено={sum(r['removed'].values())}")
                except api.ApiError as e:
                    out.append(f"{name}: ОТКЛОНЁН - {e}")
            return out

        self.report.setPlainText("Загрузка...")
        run_async(job, on_ok=self.uploaded, on_fail=self.win.error)

    def uploaded(self, lines):
        self.report.setPlainText("\n".join(lines))
        self.refresh()

    def refresh(self):
        run_async(api.files, on_ok=self.fill, on_fail=self.win.status_error)

    def fill(self, files):
        self.names = {f["id"]: f["filename"] for f in files}
        fill_table(self.table, [[f["id"], f["filename"], f["signal_type"], f["split"] or "-", f["row_count"]]
                                for f in files])
        self.win.calc.set_files(files)

    def delete(self):
        i = selected_id(self.table)
        if i and QMessageBox.question(self, "Удаление", f"Удалить файл {i} из БД?") == QMessageBox.StandardButton.Yes:
            run_async(api.delete_file, i, on_ok=lambda _: self.refresh(), on_fail=self.win.error)


# ---------------------------------------------------------------- Обучение
class TrainTab(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.model_id = None
        self.busy = False
        self.models = []
        self.name = QComboBox()
        self.name.addItems(MODEL_NAMES)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2**31 - 1)
        self.seed.setValue(42)
        self.n_iter = QSpinBox()
        self.n_iter.setRange(1, 100)
        self.n_iter.setValue(30)
        self.p_border, self.p_anom = QDoubleSpinBox(), QDoubleSpinBox()
        for s, v in ((self.p_border, 95), (self.p_anom, 99)):
            s.setRange(1, 99.99)
            s.setValue(v)
        self.params = QLineEdit()
        self.params.setPlaceholderText('фиксированные параметры JSON, например {"n_components": 3}; пусто = подбор')
        self.btn = QPushButton("Обучить")
        self.btn.clicked.connect(self.start)
        self.bar = QProgressBar()
        self.status = QLabel("Готово к обучению")
        self.table = make_table(["ID", "Модель", "Статус", "Seed", "CV ROC-AUC", "Valid ROC-AUC", "Test ROC-AUC"])
        self.table.itemSelectionChanged.connect(self.show_detail)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.summary = QPlainTextEdit()                  # резюме обучения выбранной модели (справа от таблицы)
        self.summary.setReadOnly(True)
        self.summary.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.summary.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse
                                             | Qt.TextInteractionFlag.TextSelectableByKeyboard)
        self.summary.setPlaceholderText("Выберите модель в таблице слева")
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.table)
        splitter.addWidget(self.summary)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        b_ref, b_del, b_save = QPushButton("Обновить"), QPushButton("Удалить"), QPushButton("Сохранить описание...")
        b_copy = QPushButton("Копировать резюме")
        b_copy.clicked.connect(self.copy_summary)
        b_ref.clicked.connect(self.refresh)
        b_del.clicked.connect(self.delete)
        b_save.clicked.connect(self.save)
        lay = QVBoxLayout(self)
        lay.addLayout(hbox(QLabel("Модель:"), self.name, QLabel("Seed:"), self.seed, QLabel("Итераций:"),
                           self.n_iter, QLabel("Порог границы, %:"), self.p_border,
                           QLabel("Порог аномалии, %:"), self.p_anom, None))
        lay.addWidget(self.params)
        lay.addLayout(hbox(self.btn, self.bar))
        lay.addWidget(self.status)
        lay.addLayout(hbox(QLabel("Модели и метрики:"), None, b_copy, b_ref, b_del, b_save))
        lay.addWidget(splitter, 3)
        lay.addWidget(self.detail, 1)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)

    def start(self):
        try:
            params = json.loads(self.params.text()) if self.params.text().strip() else {}
        except ValueError:
            return self.win.error("Параметры: некорректный JSON")
        body = {"model_name": self.name.currentText(), "seed": self.seed.value(), "params": params,
                "n_iter": self.n_iter.value(), "percentiles": [self.p_border.value(), self.p_anom.value()]}
        self.btn.setEnabled(False)
        self.status.setText("Подготовка данных и запуск...")
        run_async(api.train, body, on_ok=self.started, on_fail=self.failed)

    def started(self, r):
        self.model_id = r["model_id"]
        self.bar.setValue(0)
        self.timer.start(1500)                       # polling раз в 1,5 с (п. 6.1)
        self.refresh()

    def failed(self, msg):
        self.btn.setEnabled(True)
        self.status.setText("Ошибка")
        self.win.error(msg)

    def poll(self):
        if self.busy:
            return
        self.busy = True
        run_async(api.model, self.model_id, on_ok=self.polled, on_fail=self.poll_failed)

    def poll_failed(self, msg):
        self.busy = False
        self.win.status_error(msg)

    def polled(self, m):
        self.busy = False
        p = m.get("params") or {}
        if p.get("status") == "training":
            prog = m.get("progress")
            self.bar.setValue(helpers.progress_pct(prog))
            self.status.setText(f"Модель #{m['id']}: " + helpers.progress_text(prog))
            return
        self.timer.stop()
        self.btn.setEnabled(True)
        if p.get("status") == "finished":
            self.bar.setValue(100)
            self.status.setText(f"Модель #{m['id']} обучена")
        else:
            self.status.setText(f"Модель #{m['id']}: ошибка обучения - {p.get('error', '?')}")
        self.refresh()

    def refresh(self):
        run_async(api.models, on_ok=self.fill, on_fail=self.win.status_error)

    def fill(self, models):
        self.models = models
        sel = selected_id(self.table)                    # запомнить выбор, чтобы резюме не пропадало при обновлении
        fill_table(self.table, [helpers.model_row(m) for m in models])
        for r in range(self.table.rowCount()):
            if sel is not None and int(self.table.item(r, 0).text()) == sel:
                self.table.selectRow(r)
                break
        self.win.calc.set_models(models)
        if models and any((m.get("params") or {}).get("status") == "training" for m in models) and not self.timer.isActive():
            self.model_id = [m["id"] for m in models if (m.get("params") or {}).get("status") == "training"][-1]
            self.btn.setEnabled(False)
            self.timer.start(1500)

    def copy_summary(self):
        QApplication.clipboard().setText(self.summary.toPlainText())
        self.win.statusBar().showMessage("Резюме скопировано в буфер обмена", 3000)

    def current(self):
        i = selected_id(self.table)
        return next((m for m in self.models if m["id"] == i), None)

    def show_detail(self):
        m = self.current()
        self.detail.setPlainText(json.dumps(m, indent=1, ensure_ascii=False, default=str) if m else "")
        self.summary.setPlainText(helpers.model_summary(m, self.win.data.names) if m else "")

    def delete(self):
        m = self.current()
        if m and QMessageBox.question(self, "Удаление", f"Удалить модель {m['id']}?") == QMessageBox.StandardButton.Yes:
            run_async(api.delete_model, m["id"], on_ok=lambda _: self.refresh(), on_fail=self.win.error)

    def save(self):
        m = self.current()
        if not m:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить описание модели", f"model_{m['id']}.json", "JSON (*.json)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(m, f, indent=1, ensure_ascii=False, default=str)


# ---------------------------------------------------------------- Расчёт
class CalcTab(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.run_id = None
        self.after = 0
        self.busy = False
        self.model = QComboBox()
        self.file = QComboBox()
        self.pause_ms = QSpinBox()
        self.pause_ms.setRange(0, 10000)
        self.pause_ms.setValue(500)
        self.pause_ms.setSuffix(" мс")
        self.b_full, self.b_stream = QPushButton("Весь сигнал"), QPushButton("Имитация")
        self.b_pause, self.b_stop = QPushButton("ПАУЗА"), QPushButton("СТОП")
        self.b_export = QPushButton("Экспорт CSV...")
        self.b_full.clicked.connect(self.run_full)
        self.b_stream.clicked.connect(self.run_stream)
        self.b_pause.clicked.connect(self.pause)
        self.b_stop.clicked.connect(self.stop)
        self.b_export.clicked.connect(self.export)
        self.summary = QLabel("нет данных")
        self.summary.setWordWrap(True)
        self.table = make_table(["№", "K_p", "K_n", "B", "std_K_p", "std_K_n", "std_B", "Класс", "Score"])
        lay = QVBoxLayout(self)
        lay.addLayout(hbox(QLabel("Модель:"), self.model, QLabel("Файл:"), self.file,
                           QLabel("Пауза:"), self.pause_ms, None))
        lay.addLayout(hbox(self.b_full, self.b_stream, self.b_pause, self.b_stop, None, self.b_export))
        lay.addWidget(self.summary)
        lay.addWidget(self.table)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.set_running(False)

    def _fill_combo(self, combo, items):
        cur = combo.currentData()
        combo.clear()
        for text, data in items:
            combo.addItem(text, data)
        if combo.findData(cur) >= 0:
            combo.setCurrentIndex(combo.findData(cur))

    def set_models(self, models):                      # выбор модели - за пользователем (п. 4.6)
        self._fill_combo(self.model, [
            (f"#{m['id']} {m['name']} (seed {m['params'].get('seed')}, test AUC "
             f"{helpers.fmt(((m['params'].get('metrics') or {}).get('test') or {}).get('roc_auc'))})", m["id"])
            for m in models if (m.get("params") or {}).get("status") == "finished"])

    def set_files(self, files):
        self._fill_combo(self.file, [(f"#{f['id']} {f['filename']}", f["id"]) for f in files])

    def body(self):
        if self.model.currentData() is None or self.file.currentData() is None:
            self.win.error("Выберите обученную модель и файл")
            return None
        return {"model_id": self.model.currentData(), "file_id": self.file.currentData(),
                "pause_ms": self.pause_ms.value()}

    def set_running(self, running):
        for b in (self.b_full, self.b_stream, self.b_export):
            b.setEnabled(not running)
        for b in (self.b_pause, self.b_stop):
            b.setEnabled(running)
        if not running:
            self.b_pause.setText("ПАУЗА")

    # --- весь сигнал
    def run_full(self):
        body = self.body()
        if not body:
            return
        self.set_running(True)
        self.b_pause.setEnabled(False)
        self.b_stop.setEnabled(False)
        self.summary.setText("Расчёт...")

        def job():
            r = api.run_full(body)
            rows, off = [], 0
            while True:
                page = api.results(r["run_id"], 500, off)
                rows += page
                if len(page) < 500:
                    return r, rows
                off += 500

        run_async(job, on_ok=self.full_done, on_fail=self.fail)

    def full_done(self, res):
        r, rows = res
        self.run_id = r["run_id"]
        self.table.setRowCount(0)
        self.table.setUpdatesEnabled(False)
        for x in rows:
            self.add_row(x)
        self.table.setUpdatesEnabled(True)
        self.table.resizeColumnsToContents()
        self.summary.setText(f"Запуск #{self.run_id} (весь сигнал). " + helpers.summary_text(r["summary"]))
        self.set_running(False)

    # --- имитация
    def run_stream(self):
        body = self.body()
        if not body:
            return
        self.table.setRowCount(0)
        self.after = 0
        self.set_running(True)
        run_async(api.run_stream, body, on_ok=self.stream_started, on_fail=self.fail)

    def stream_started(self, r):
        self.run_id = r["run_id"]
        self.timer.start(500)

    def poll(self):
        if self.busy:
            return
        self.busy = True
        run_async(api.live, self.run_id, self.after, on_ok=self.live_got, on_fail=self.poll_failed)

    def poll_failed(self, msg):
        self.busy = False
        self.win.status_error(msg)

    def live_got(self, d):
        self.busy = False
        for x in d["rows"]:
            self.add_row(x)
        if d["rows"]:
            self.table.scrollToBottom()
        self.after = d["total"]
        self.b_pause.setText("ПРОДОЛЖИТЬ" if d["status"] == "paused" else "ПАУЗА")
        text = f"Запуск #{self.run_id} (имитация, {d['status']}). " + helpers.summary_text(d["summary"])
        self.summary.setText(text)
        if d["status"] in ("finished", "stopped", "failed"):
            self.timer.stop()
            self.set_running(False)
            self.table.resizeColumnsToContents()

    def pause(self):
        run_async(api.pause, self.run_id, on_fail=self.win.error)

    def stop(self):
        run_async(api.stop, self.run_id, on_fail=self.win.error)

    def fail(self, msg):
        self.set_running(False)
        self.summary.setText("Ошибка расчёта")
        self.win.error(msg)

    def export(self):
        if not self.run_id:
            return self.win.error("Нет запуска для выгрузки")
        path, _ = QFileDialog.getSaveFileName(self, "Выгрузка CSV", f"run_{self.run_id}.csv", "CSV (*.csv)")
        if path:
            run_async(api.export_csv, self.run_id, path,
                      on_ok=lambda _: self.win.statusBar().showMessage(f"Сохранено: {path}", 5000),
                      on_fail=self.win.error)

    # --- таблица с подсветкой (п. 7.2)
    def add_row(self, x):
        i = self.table.rowCount()
        self.table.insertRow(i)
        vals = [x["row_num"]] + [f"{x[f'p{k}']:.4g}" for k in range(1, 7)] + [x["class"], f"{x['score']:.4g}"]
        for j, v in enumerate(vals):
            item = QTableWidgetItem(str(v))
            color = helpers.cell_color(x["class"], x.get("contributions"), j)
            if color:
                item.setBackground(QColor(*color))
                item.setForeground(QColor(0, 0, 0))
            self.table.setItem(i, j, item)


# ---------------------------------------------------------------- Логи
class LogTab(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.level = QComboBox()
        self.level.addItems(["DEBUG", "INFO", "WARNING", "ERROR", "OFF"])
        self.level.setCurrentText("INFO")
        b_level = QPushButton("Применить уровень")
        b_level.clicked.connect(self.apply_level)
        self.comp = QComboBox()
        self.comp.addItems(["backend"] + MODEL_NAMES)
        self.lines = QSpinBox()
        self.lines.setRange(10, 5000)
        self.lines.setValue(300)
        b_ref = QPushButton("Обновить")
        b_ref.clicked.connect(self.refresh)
        self.auto = QCheckBox("Автообновление (2 с)")
        self.auto.toggled.connect(lambda on: self.timer.start(2000) if on else self.timer.stop())
        self.view = QPlainTextEdit()
        self.view.setReadOnly(True)
        self.view.setFont(QFont("Monospace"))
        self.view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        lay = QVBoxLayout(self)
        lay.addLayout(hbox(QLabel("Уровень логирования:"), self.level, b_level, None))
        lay.addLayout(hbox(QLabel("Компонент:"), self.comp, QLabel("Строк:"), self.lines, b_ref, self.auto, None))
        lay.addWidget(self.view)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.comp.currentIndexChanged.connect(self.refresh)

    def apply_level(self):
        run_async(api.set_level, self.level.currentText(),
                  on_ok=lambda r: self.win.statusBar().showMessage(f"Уровень логов: {r['level']}", 5000),
                  on_fail=self.win.error)

    def refresh(self):
        run_async(api.logs, self.comp.currentText(), self.lines.value(), on_ok=self.show,
                  on_fail=lambda m: self.view.setPlainText(m))

    def show(self, d):
        self.view.setPlainText("\n".join(d["lines"]))
        self.view.verticalScrollBar().setValue(self.view.verticalScrollBar().maximum())


# ---------------------------------------------------------------- Окно
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Обнаружение аномалий в ЭКГ (исследовательское ПО, не диагностика)")
        self.resize(1250, 780)
        self.data, self.train, self.calc, self.logs = DataTab(self), TrainTab(self), CalcTab(self), LogTab(self)
        tabs = QTabWidget()
        for w, title in ((self.data, "Данные"), (self.train, "Обучение"), (self.calc, "Расчёт"), (self.logs, "Логи")):
            tabs.addTab(w, title)
        self.setCentralWidget(tabs)
        self.health = QLabel("backend: ...")
        self.statusBar().addPermanentWidget(self.health)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll_health)
        self.timer.start(5000)
        self.poll_health()
        self.data.refresh()
        self.train.refresh()

    def poll_health(self):
        run_async(api.health, on_ok=self.show_health,
                  on_fail=lambda m: self.health.setText('<span style="color:red">backend недоступен</span>'))

    def show_health(self, h):
        self.health.setText("  ".join(f'{k} <span style="color:{"green" if v == "ok" else "red"}">●</span>'
                                      for k, v in h.items()))

    def error(self, msg):
        QMessageBox.warning(self, "Ошибка", msg)

    def status_error(self, msg):
        self.statusBar().showMessage(msg, 5000)


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
