import logging, os
from logging.handlers import RotatingFileHandler

OFF = logging.CRITICAL + 10
LEVELS = {"DEBUG": logging.DEBUG, "INFO": logging.INFO, "WARNING": logging.WARNING,
          "ERROR": logging.ERROR, "OFF": OFF}
_loggers = {}

def setup_logging(component):
    if component in _loggers:
        return _loggers[component]
    log_dir = os.getenv("LOG_DIR", "logs")
    os.makedirs(log_dir, exist_ok=True)
    log = logging.getLogger(component)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)-5s [%(name)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = RotatingFileHandler(os.path.join(log_dir, f"{component}.log"),
                             maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8")
    sh = logging.StreamHandler()
    for h in (fh, sh):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.propagate = False
    log.setLevel(LEVELS.get(os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO))
    _loggers[component] = log
    return log

def set_level(level):
    """Применить уровень ко всем логгерам процесса."""
    for log in _loggers.values():
        log.setLevel(LEVELS[level.upper()])
