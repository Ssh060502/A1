import csv
import json
import os
import time
from dataclasses import dataclass, asdict
from typing import Any

@dataclass
class LogRecord:
    step: int
    wall_time_sec: float
    split: str            # "train" or "valid"
    loss: float
    lr: float
    tokens_seen: int | None = None
    extra: dict[str, Any] | None = None

class ExperimentLogger:
    def __init__(self, out_dir: str, run_name: str, config: dict[str, Any]):
        self.start_time = time.time()
        self.run_dir = os.path.join(out_dir, run_name)
        os.makedirs(self.run_dir, exist_ok=True)

        self.jsonl_path = os.path.join(self.run_dir, "metrics.jsonl")
        self.csv_path = os.path.join(self.run_dir, "metrics.csv")
        self.summary_path = os.path.join(self.run_dir, "summary.json")

        self._csv_fields = [
            "step", "wall_time_sec", "split", "loss", "lr", "tokens_seen"
        ]
        self._csv_inited = False

        self.summary = {
            "run_name": run_name,
            "config": config,
            "start_unix_time": self.start_time,
            "best_valid_loss": None,
            "best_valid_step": None,
            "final_step": None,
            "end_unix_time": None,
            "duration_sec": None,
        }
        self._flush_summary()

    def _flush_summary(self) -> None:
        with open(self.summary_path, "w", encoding="utf-8") as f:
            json.dump(self.summary, f, ensure_ascii=False, indent=2)

    def _init_csv_if_needed(self) -> None:
        if self._csv_inited:
            return
        need_header = not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._csv_fields)
            if need_header:
                writer.writeheader()
        self._csv_inited = True

    def log(self, step: int, split: str, loss: float, lr: float, tokens_seen: int | None = None, extra: dict[str, Any] | None = None) -> None:
        wall = time.time() - self.start_time
        rec = LogRecord(
            step=step,
            wall_time_sec=wall,
            split=split,
            loss=float(loss),
            lr=float(lr),
            tokens_seen=tokens_seen,
            extra=extra,
        )

        # jsonl
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")

        # csv (core columns)
        self._init_csv_if_needed()
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._csv_fields)
            writer.writerow({
                "step": rec.step,
                "wall_time_sec": rec.wall_time_sec,
                "split": rec.split,
                "loss": rec.loss,
                "lr": rec.lr,
                "tokens_seen": rec.tokens_seen,
            })

        # summary update
        if split == "valid":
            best = self.summary["best_valid_loss"]
            if best is None or rec.loss < best:
                self.summary["best_valid_loss"] = rec.loss
                self.summary["best_valid_step"] = rec.step
                self._flush_summary()

    def finalize(self, final_step: int) -> None:
        end = time.time()
        self.summary["final_step"] = final_step
        self.summary["end_unix_time"] = end
        self.summary["duration_sec"] = end - self.start_time
        self._flush_summary()