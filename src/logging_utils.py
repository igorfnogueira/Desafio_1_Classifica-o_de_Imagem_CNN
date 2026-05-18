"""Logging estruturado para experimentos."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any


def setup_run_logging(run_dir: Path, name: str = "automl") -> logging.Logger:
    run_dir.mkdir(parents=True, exist_ok=True)
    log_dir = run_dir / "logs"
    log_dir.mkdir(exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(log_dir / "train.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


class ResultsLogger:
    """Append de resultados em CSV e JSON."""

    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.csv_path = run_dir / "results.csv"
        self.rows: list[dict[str, Any]] = []
        self._fieldnames: list[str] | None = None

    def log(self, record: dict[str, Any]) -> None:
        flat = _flatten(record)
        self.rows.append(flat)
        self._append_csv(flat)

    def _append_csv(self, row: dict) -> None:
        if self._fieldnames is None:
            self._fieldnames = list(row.keys())
        write_header = not self.csv_path.exists()
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self._fieldnames, extrasaction="ignore")
            if write_header:
                w.writeheader()
            w.writerow(row)

    def save_summary(self) -> Path:
        path = self.run_dir / "results_all.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.rows, f, indent=2, ensure_ascii=False)
        return path

    def to_dataframe(self):
        import pandas as pd
        return pd.DataFrame(self.rows)


def _flatten(d: dict, parent: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{parent}{k}" if not parent else f"{parent}_{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "_"))
        elif isinstance(v, (list, tuple)) and not isinstance(v, str):
            out[key] = str(v)
        else:
            out[key] = v
    return out
