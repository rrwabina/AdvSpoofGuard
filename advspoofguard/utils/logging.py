"""Training log helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


class MetricLogger:
    def __init__(self, log_dir: str | Path) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.log_dir / "metrics.jsonl"
        self.csv_path = self.log_dir / "metrics.csv"
        self._csv_initialized = False

    def log(self, split: str, epoch: int, metrics: dict[str, float]) -> None:
        record: dict[str, Any] = {"split": split, "epoch": epoch, **metrics}
        with open(self.history_path, "a") as f:
            f.write(json.dumps(record) + "\n")

        row = {"split": split, "epoch": epoch, **metrics}
        write_header = not self._csv_initialized and not self.csv_path.exists()
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
                self._csv_initialized = True
            writer.writerow(row)
