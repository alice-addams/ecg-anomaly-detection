import os
import tempfile

os.environ.setdefault("LOG_DIR", tempfile.mkdtemp())       # логи и модели тестов - во временные папки
os.environ.setdefault("STORAGE_DIR", tempfile.mkdtemp())
