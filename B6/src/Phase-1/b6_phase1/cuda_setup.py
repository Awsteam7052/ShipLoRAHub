"""CUDA 可见性必须在 import torch 之前配置。逻辑对齐 v3 推理脚本。"""

from __future__ import annotations

import os
import subprocess
import sys
import warnings

MIN_CUDA_CAPABILITY = (7, 5)

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=r"(?s).*(which is of cuda capability|is not compatible with the current PyTorch installation).*",
)


def parse_gpu_index(value: str) -> int | None:
    value = (value or "").strip()
    if value.lower().startswith("cuda:"):
        value = value.split(":", 1)[1]
    return int(value) if value.isdigit() else None


def requested_gpu_index(argv: list[str] | None = None) -> int | None:
    argv = sys.argv[1:] if argv is None else argv
    for i, arg in enumerate(argv):
        if arg == "--device" and i + 1 < len(argv):
            return parse_gpu_index(argv[i + 1])
        if arg.startswith("--device="):
            return parse_gpu_index(arg.split("=", 1)[1])
    return None


def query_supported_gpus() -> list[int] | None:
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None

    supported: list[int] = []
    for line in output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            continue
        try:
            index = int(parts[0])
            capability = tuple(int(x) for x in parts[1].split("."))
        except ValueError:
            continue
        if capability >= MIN_CUDA_CAPABILITY:
            supported.append(index)
    return supported or None


def setup_cuda_visibility(argv: list[str] | None = None) -> tuple[int, str]:
    """限制本进程可见 GPU，返回 (进程内设备序号, 说明)。"""
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
        return requested_gpu_index(argv) or 0, os.environ["CUDA_VISIBLE_DEVICES"]

    requested = requested_gpu_index(argv)
    supported = query_supported_gpus()

    if supported is None:
        visible = [requested if requested is not None else 0]
        note = "按 CUDA 默认序号"
    else:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        visible = [requested] if requested in supported else [supported[0]]
        note = f"按算力 >= {MIN_CUDA_CAPABILITY[0]}.{MIN_CUDA_CAPABILITY[1]} 筛选"

    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in visible)
    return 0, f"{note}，可见 PCI 序号 {visible}"
