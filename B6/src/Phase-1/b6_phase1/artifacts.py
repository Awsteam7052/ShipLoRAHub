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


NA = "N/A"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json(payload), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_yaml(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def write_weights_sha256(weights_path: Path) -> str:
    digest = sha256_file(weights_path)
    write_text(weights_path.parent / "weights.sha256", digest + "\n")
    return digest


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


def say(message: str) -> None:
    print(message, flush=True)


def confirm(message: str, yes: bool = False) -> bool:
    if yes:
        say(f"✅ 已用 --yes 跳过确认：{message}")
        return True
    if not sys.stdin.isatty():
        say(f"🤖 非交互环境，自动继续：{message}")
        return True
    try:
        answer = input(f"❓ {message}  [y/N] ").strip().lower()
    except EOFError:
        return False
    return answer in {"y", "yes", "是"}


def format_loss(value: Any) -> str:
    if value is None or value == "":
        return ""
    try:
        return f"{float(value):.10g}"
    except (TypeError, ValueError):
        return str(value)


def code_fingerprints() -> dict[str, str]:
    files = [
        PHASE1_DIR / "run_phase1.py",
        PHASE1_DIR / "run_calibrate.py",
        PHASE1_DIR / "config.yaml",
    ]
    package = PHASE1_DIR / "b6_phase1"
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
    }
    try:
        import torch
        import diffusers
        import transformers
        import peft

        env.update({
            "torch": torch.__version__,
            "diffusers": diffusers.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
        })
        try:
            import nevergrad
            env["nevergrad"] = nevergrad.__version__
        except Exception:
            env["nevergrad"] = "missing"
        try:
            import cma
            env["cma"] = getattr(cma, "__version__", "unknown")
        except Exception:
            env["cma"] = "missing"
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


CANDIDATE_FIELDS = [
    "fold_id",
    "target_class",
    "expert_id",
    "candidate_class",
    "file",
    "sha256",
    "loss",
    "rank",
    "status",
    "error",
    "elapsed_sec",
]


def write_csv(path: Path, fields: Sequence[str], rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def upsert_csv(path: Path, fields: Sequence[str], key: str, key_value: str, new_rows: Sequence[dict[str, Any]]) -> None:
    existing: list[dict[str, str]] = []
    if path.is_file():
        with path.open("r", encoding="utf-8", newline="") as handle:
            existing = [row for row in csv.DictReader(handle) if row.get(key) != key_value]
    merged = existing + [{k: row.get(k, "") for k in fields} for row in new_rows]
    write_csv(path, fields, merged)


def write_candidate_scores_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    write_csv(path, CANDIDATE_FIELDS, rows)


CMA_TRACE_BASE_FIELDS = [
    "eval_id",
    "generation",
    "mse",
    "best_mse_so_far",
    "sigma",
    "peak_vram_gb",
    "eval_time_sec",
    "status",
    "error",
]


def cma_trace_fields(m: int) -> list[str]:
    return CMA_TRACE_BASE_FIELDS[:5] + [f"w_{i}" for i in range(m)] + CMA_TRACE_BASE_FIELDS[5:]


GEN_SNAPSHOT_FIELDS = [
    "fold_id",
    "n_gen",
    "n_eval",
    "M",
    "mse_rec",
    "mse_best_seen",
    "mse_at_zero",
    "mse_top1",
    "mse_equal",
    "sigma",
    "top1",
    "top1_w",
    "top2",
    "top2_w",
    "top3",
    "top3_w",
    "adaptation_time_sec",
    "adapt_peak_vram_gb",
]


ADAPT_SUMMARY_FIELDS = [
    "fold_id",
    "target_class",
    "status",
    "M",
    "top1",
    "top2",
    "top3",
    "n_eval",
    "mse",
    "mse_at_zero",
    "mse_top1",
    "mse_equal",
    "gap",
    "retrieve_time_sec",
    "cma_time_sec",
    "adapt_peak_vram_gb",
    "cma_seed",
    "w_sha256",
]


SEED_MAP_FIELDS = [
    "fold_id",
    "target_class",
    "class_id",
    "prompt_index",
    "prompt_file",
    "prompt_sha256",
    "seed",
]


def write_summary_row(path: Path, row: dict[str, Any]) -> None:
    upsert_csv(path, ADAPT_SUMMARY_FIELDS, "fold_id", str(row.get("fold_id", "")), [row])


def dump_run_config(cfg: Phase1Config, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = cfg.to_dict()
    payload["config_sha256"] = cfg.fingerprint()
    if extra:
        payload.update(extra)
    return payload


def negative_prompt_sha256(cfg: Phase1Config) -> str:
    text = str((cfg.phase2_record_only or {}).get("negative_prompt", ""))
    return sha256_text(text)


def write_square_matrix_csv(
    path: Path,
    class_names: Sequence[str],
    cells: dict[tuple[str, str], Any],
) -> None:
    """行=目标折，列=候选类。未填或未入选写 N/A，禁止把缺省填成 0。"""
    names = list(class_names)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["target_class", *names])
        for row_name in names:
            line = [row_name]
            for col_name in names:
                if row_name == col_name:
                    line.append(NA)
                    continue
                value = cells.get((row_name, col_name), NA)
                if value is None or value == "":
                    line.append(NA)
                else:
                    line.append(value)
            writer.writerow(line)


def load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    import json
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None
