"""Долгие операции - в рабочих потоках; результат возвращается в главный поток через Relay."""
import threading
from PySide6.QtCore import QObject, Signal


class Relay(QObject):
    call = Signal(object, object)           # (функция, аргумент) -> выполнить в потоке GUI

    def __init__(self):
        super().__init__()
        self.call.connect(self._run)

    def _run(self, fn, arg):
        fn(arg)


_relay = None


def run_async(fn, *args, on_ok=None, on_fail=None):
    """Выполнить fn(*args) в потоке; on_ok(результат) или on_fail(текст ошибки) вызовутся в потоке GUI."""
    global _relay
    if _relay is None:
        _relay = Relay()

    def job():
        try:
            res = fn(*args)
        except Exception as e:
            if on_fail:
                _relay.call.emit(on_fail, str(e))
            return
        if on_ok:
            _relay.call.emit(on_ok, res)

    threading.Thread(target=job, daemon=True).start()
