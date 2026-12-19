from __future__ import annotations

import csv
import logging
import os
import platform
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import yaml

from .config import PHASE1_DIR, Phase1Config
from .hashing import canonical_json, sha256_file, sha256_text


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json(payload), encoding="utf-8")


def write_yaml(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def setup_logger(name: str, log_path: Path, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def code_fingerprints() -> dict[str, str]:
    files = [
        PHASE1_DIR / "run_phase1.py",
        PHASE1_DIR / "config.yaml",
        PHASE1_DIR / "PROTOCOL.md",
    ]
    package = PHASE1_DIR / "b5_phase1"
    files.extend(sorted(package.glob("*.py")))
    payload = {}
    for path in files:
        if path.is_file():
            payload[str(path.relative_to(PHASE1_DIR))] = sha256_file(path)
    return payload


def collect_environment(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    env: dict[str, Any] = {
        "timestamp": utc_now(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "executable": sys.executable,
        "cwd": os.getcwd(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "code_sha256": code_fingerprints(),
        "expert_bank_loaded": False,
    }
    try:
        import torch
        import diffusers
        import transformers

        env.update({
            "torch": torch.__version__,
            "diffusers": diffusers.__version__,
            "transformers": transformers.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
        })
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            env.update({
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_total_memory_gb": round(props.total_memory / (1024 ** 3), 3),
                "gpu_capability": f"{props.major}.{props.minor}",
            })
    except Exception as exc:
        env["import_error"] = f"{type(exc).__name__}: {exc}"
    if extra:
        env.update(extra)
    return env


TRAIN_LOG_FIELDS = [
    "step",
    "support_index",
    "support_stem",
    "timestep",
    "sigma",
    "loss",
    "lr",
    "grad_norm",
    "peak_vram_gb",
    "step_time_sec",
    "skipped",
    "skip_reason",
]


def write_train_log_header(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.DictWriter(handle, fieldnames=TRAIN_LOG_FIELDS).writeheader()


def append_train_log_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRAIN_LOG_FIELDS, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in TRAIN_LOG_FIELDS})


SUMMARY_FIELDS = [
    "fold_id",
    "target_class",
    "status",
    "steps",
    "final_loss",
    "mean_last10_loss",
    "adaptation_time_sec",
    "train_peak_vram_gb",
    "lora_sha256",
    "seed",
    "n_skipped_grad",
    "error",
]


def write_summary_row(path: Path, row: dict[str, Any]) -> None:
    existing: list[dict[str, str]] = []
    if path.is_file():
        with path.open("r", encoding="utf-8", newline="") as handle:
            existing = [old for old in csv.DictReader(handle) if old.get("fold_id") != row.get("fold_id")]
    existing.append({k: row.get(k, "") for k in SUMMARY_FIELDS})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(existing)


def dump_run_config(cfg: Phase1Config, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = cfg.to_dict()
    payload["config_sha256"] = cfg.fingerprint()
    payload["expert_bank_loaded"] = False
    if extra:
        payload.update(extra)
    return payload


def negative_prompt_sha256(cfg: Phase1Config) -> str:
    text = str((cfg.phase2_record_only or {}).get("negative_prompt", ""))
    return sha256_text(text)


def mean_last_n(values: Sequence[float], n: int = 10) -> float | None:
    nums = [float(v) for v in values if v is not None]
    if not nums:
        return None
    window = nums[-n:]
    return float(sum(window) / len(window))
