"""REST-клиент backend. GUI общается только с backend (п. 6.1)."""
import os
import requests

BASE = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/") + "/api/v1"


class ApiError(Exception):
    pass


def _call(method, path, timeout=30, **kw):
    try:
        r = requests.request(method, BASE + path, timeout=timeout, **kw)
    except requests.RequestException as e:
        raise ApiError(f"Backend недоступен: {e}")
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:
            detail = r.text
        raise ApiError(f"{r.status_code}: {detail}")
    return r


def health():           return _call("GET", "/health", timeout=10).json()
def files():            return _call("GET", "/files").json()
def delete_file(i):     return _call("DELETE", f"/files/{i}").json()
def models():           return _call("GET", "/models").json()
def model(i):           return _call("GET", f"/models/{i}", timeout=10).json()
def delete_model(i):    return _call("DELETE", f"/models/{i}").json()
def train(body):        return _call("POST", "/models/train", timeout=600, json=body).json()
def run_full(body):     return _call("POST", "/runs/full", timeout=300, json=body).json()
def run_stream(body):   return _call("POST", "/runs/stream", json=body).json()
def pause(i):           return _call("POST", f"/runs/{i}/pause").json()
def stop(i):            return _call("POST", f"/runs/{i}/stop").json()
def live(i, after):     return _call("GET", f"/runs/{i}/live", timeout=10, params={"after": after}).json()
def results(i, limit, offset):
    return _call("GET", f"/runs/{i}/results", params={"limit": limit, "offset": offset}).json()
def logs(component, lines): return _call("GET", "/logs", params={"component": component, "lines": lines}).json()
def set_level(level):   return _call("PUT", "/logs/level", params={"level": level}).json()


def upload(path, max_removed):
    with open(path, "rb") as f:
        return _call("POST", "/files/upload", timeout=120, params={"max_removed": max_removed},
                     files={"file": (os.path.basename(path), f)}).json()


def export_csv(run_id, dest):
    data = _call("GET", f"/runs/{run_id}/export", timeout=120).content
    with open(dest, "wb") as f:
        f.write(data)
