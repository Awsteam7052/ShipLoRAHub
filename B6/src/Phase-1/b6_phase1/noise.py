"""与 B4 同一套噪声种子：seed(j, t) = base + j * 10000 + t。"""

from __future__ import annotations

from typing import Sequence

import torch


def noise_seed(noise_seed_base: int, support_index: int, timestep: int) -> int:
    return int(noise_seed_base) + int(support_index) * 10000 + int(timestep)


def make_noise(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(shape, generator=generator, dtype=torch.float32)


def clip_box(values: Sequence[float], lower: float, upper: float) -> list[float]:
    lo, hi = float(lower), float(upper)
    if hi < lo:
        raise ValueError(f"盒约束非法: [{lo}, {hi}]")
    return [min(hi, max(lo, float(v))) for v in values]


def cma_seed(cma_seed_base: int, class_id: int) -> int:
    return int(cma_seed_base) + int(class_id)


def gen_seed(class_id: int, prompt_index: int) -> int:
    """阶段二共享种子，阶段一只写 seed_map.csv。"""
    return (20261110 * 1000 + int(class_id) * 50 + int(prompt_index)) % 65536
