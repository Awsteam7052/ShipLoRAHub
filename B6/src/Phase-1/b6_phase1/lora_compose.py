"""仅对 Top-M 调用 set_adapters(S_k, w)。未入选专家保持 disable。"""

from __future__ import annotations

from typing import Sequence

from .data import LoRAExpert
from .engine import RetrievalEngine
from .noise import clip_box


def initial_weights(m: int, champion: float, others: float) -> list[float]:
    if m < 1:
        raise ValueError("组合维数至少为 1")
    return [float(champion)] + [float(others)] * (int(m) - 1)


def rank_harmonic_weights(m: int, total_scale: float) -> list[float]:
    """按检索名次 1/rank 分摊总强度，合计 = total_scale。"""
    if m < 1:
        raise ValueError("组合维数至少为 1")
    inv = [1.0 / float(i + 1) for i in range(int(m))]
    denom = sum(inv)
    return [float(total_scale) * v / denom for v in inv]


def champion_rest_weights(m: int, total_scale: float) -> list[float]:
    """冠军拿一半预算，其余均分另一半。"""
    if m < 1:
        raise ValueError("组合维数至少为 1")
    if m == 1:
        return [float(total_scale)]
    champion = 0.5 * float(total_scale)
    rest = (0.5 * float(total_scale)) / float(m - 1)
    return [champion] + [rest] * (int(m) - 1)


def unit_champion_weights(m: int, unit_scale: float = 1.0) -> list[float]:
    """CMA 以 scale=1 为基准：冠军 1.0，其余 0.5。"""
    if m < 1:
        raise ValueError("组合维数至少为 1")
    unit = float(unit_scale)
    if m == 1:
        return [unit]
    return [unit] + [0.5 * unit] * (int(m) - 1)


def mix_init_weights(m: int, total_scale: float, mode: str = "rank_harmonic") -> list[float]:
    if mode == "rank_harmonic":
        return rank_harmonic_weights(m, total_scale)
    if mode == "champion_rest":
        return champion_rest_weights(m, total_scale)
    if mode == "unit_champion":
        return unit_champion_weights(m, total_scale)
    raise ValueError(f"未知 mix_mode: {mode}")


def equal_weights(m: int, value: float) -> list[float]:
    return [float(value)] * int(m)


def equal_budget_weights(m: int, total_scale: float) -> list[float]:
    if m < 1:
        raise ValueError("组合维数至少为 1")
    return [float(total_scale) / float(m)] * int(m)


def compose_selected(
    engine: RetrievalEngine,
    selected: Sequence[LoRAExpert],
    weights: Sequence[float],
    box: tuple[float, float],
) -> list[str]:
    if len(selected) != len(weights):
        raise ValueError("入选专家数与权重维数不一致")
    clipped = clip_box(weights, box[0], box[1])
    names = [expert.class_name for expert in selected]
    return engine.set_adapters(names, clipped)


def compose_top1(engine: RetrievalEngine, champion: LoRAExpert, scale: float) -> list[str]:
    return engine.set_adapters([champion.class_name], [float(scale)])


def compose_disabled(engine: RetrievalEngine) -> None:
    engine.disable_all_loras()
