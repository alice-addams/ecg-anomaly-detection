import random


def split_files(ctrl_ids, arrh_ids, seed):
    """Разбиение по файлам (п. 4.2): контроль 20/7/7 из 34, аритмия 0/19/19 из 38 (пропорционально).
    Возвращает {file_id: 'train'|'valid'|'test'}; при одинаковом seed результат тот же."""
    rnd = random.Random(seed)
    out = {}
    c = sorted(ctrl_ids)
    rnd.shuffle(c)
    n_train = round(len(c) * 20 / 34)
    n_valid = (len(c) - n_train) - (len(c) - n_train) // 2
    for i, fid in enumerate(c):
        out[fid] = "train" if i < n_train else "valid" if i < n_train + n_valid else "test"
    a = sorted(arrh_ids)
    rnd.shuffle(a)
    n_valid = len(a) - len(a) // 2
    for i, fid in enumerate(a):
        out[fid] = "valid" if i < n_valid else "test"
    return out
