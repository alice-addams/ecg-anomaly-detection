"""Пакетная загрузка папки с CSV:  python -m src.etl_pipeline data/raw [--max-removed 0.2]"""
import argparse
import glob
import os
from src.data import etl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--max-removed", type=float, default=0.2)
    a = ap.parse_args()
    counts = {}
    for path in sorted(glob.glob(os.path.join(a.folder, "*.csv"))):
        with open(path, "rb") as f:
            res = etl.process(f, os.path.basename(path), a.max_removed)
        counts[res["status"]] = counts.get(res["status"], 0) + 1
    print(counts)


if __name__ == "__main__":
    main()
