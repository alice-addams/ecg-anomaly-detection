import numpy as np
from src.backend.split import split_files


def make_files(seed=0, n_ctrl=14, n_arrh=10, n_rows=300):
    """Синтетические файлы: контроль ~ N(1,1); у аритмии 30% строк сдвинуты."""
    rng = np.random.default_rng(seed)
    ctrl, arrh = list(range(1, n_ctrl + 1)), list(range(100, 100 + n_arrh))
    split = split_files(ctrl, arrh, seed)
    files = []
    for i in ctrl:
        files.append(dict(id=i, signal_type="CTRL", split=split[i], X=rng.normal(0, 1, (n_rows, 6)) + 1))
    for i in arrh:
        X = rng.normal(0, 1, (n_rows, 6)) + 1
        bad = rng.random(n_rows) < 0.3
        X[bad] += rng.normal(5, 1, (bad.sum(), 6))
        files.append(dict(id=i, signal_type="ARRH", split=split[i], X=X))
    return files
