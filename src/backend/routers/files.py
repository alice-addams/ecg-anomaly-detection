from fastapi import APIRouter, UploadFile, HTTPException
from src.backend import db
from src.data import etl
from src.utils.logging_setup import setup_logging

log = setup_logging("backend")
router = APIRouter(prefix="/api/v1/files", tags=["files"])

@router.post("/upload")
def upload(file: UploadFile, max_removed: float = 0.2):
    """max_removed - порог отбраковки по доле удалённых строк (из GUI, дефолт 20%)."""
    res = etl.process(file.file, file.filename or "", max_removed)
    if res["status"] in ("rejected", "invalid"):
        raise HTTPException(422, res)
    return res

@router.get("")
def list_files():
    return db.list_files()

@router.get("/{file_id}")
def get_file(file_id: int):
    f = db.get_file(file_id)
    if not f:
        raise HTTPException(404, "Файл не найден")
    return f

@router.delete("/{file_id}")
def delete_file(file_id: int):
    if not db.delete_file(file_id):
        raise HTTPException(404, "Файл не найден")
    log.info("Файл %d удалён", file_id)
    return {"deleted": file_id}
