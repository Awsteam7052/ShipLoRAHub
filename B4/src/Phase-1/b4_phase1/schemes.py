"""检索时间步方案、噪声种子，以及敏感性分析的选参规则。"""

from __future__ import annotations

from typing import Any, Iterable, Sequence


PAPER_T4 = (150, 350, 600, 850)
T_MIN = 150
T_MAX = 850
DEFAULT_SCALE_GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
DEFAULT_TIMESTEP_COUNTS = (4, 6, 8, 10)
REFERENCE_SCALE = 0.75


def even_timesteps(n: int, t_min: int = T_MIN, t_max: int = T_MAX) -> tuple[int, ...]:
    if n < 2:
        raise ValueError("时间步数量至少为 2")
    values = [int(round(t_min + i * (t_max - t_min) / (n - 1))) for i in range(n)]
    return tuple(values)


def timestep_scheme(n: int, t_min: int = T_MIN, t_max: int = T_MAX) -> tuple[int, ...]:
    """n=4 使用论文冻结表；6/8/10 在同一区间上等间隔。"""
    if int(n) == 4:
        return PAPER_T4
    return even_timesteps(int(n), t_min=t_min, t_max=t_max)


def scheme_name(n: int) -> str:
    return "t4_paper" if int(n) == 4 else f"t{int(n)}_even"


def build_timestep_schemes(
    counts: Sequence[int] = DEFAULT_TIMESTEP_COUNTS,
    t_min: int = T_MIN,
    t_max: int = T_MAX,
) -> dict[str, tuple[int, ...]]:
    schemes: dict[str, tuple[int, ...]] = {}
    for n in counts:
        schemes[scheme_name(n)] = timestep_scheme(int(n), t_min=t_min, t_max=t_max)
    return schemes


def union_timesteps(schemes: dict[str, Sequence[int]]) -> tuple[int, ...]:
    values: set[int] = set()
    for ts in schemes.values():
        values.update(int(t) for t in ts)
    return tuple(sorted(values))


def noise_seed(noise_seed_base: int, support_index: int, timestep: int) -> int:
    """同一 (support, t) 在不同方案中复用同一噪声。"""
    return int(noise_seed_base) + int(support_index) * 10000 + int(timestep)


def mean_items(
    items: Sequence[dict[str, Any]],
    stems: Iterable[str] | None = None,
    timesteps: Iterable[int] | None = None,
) -> float | None:
    stem_set = None if stems is None else set(stems)
    t_set = None if timesteps is None else {int(t) for t in timesteps}
    values: list[float] = []
    for row in items:
        if stem_set is not None and row.get("support_stem") not in stem_set:
            continue
        if t_set is not None and int(row.get("timestep", -1)) not in t_set:
            continue
        if row.get("loss") is None:
            return None
        values.append(float(row["loss"]))
    if not values:
        return None
    return float(sum(values) / len(values))


def kendall_tau(rank_a: dict[str, int], rank_b: dict[str, int]) -> float | None:
    names = [n for n in rank_a if n in rank_b]
    conc = disc = 0
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            sa = rank_a[left] - rank_a[right]
            sb = rank_b[left] - rank_b[right]
            prod = sa * sb
            if prod > 0:
                conc += 1
            elif prod < 0:
                disc += 1
    denom = conc + disc
    if denom == 0:
        return None
    return (conc - disc) / denom


def recommend_hyperparams(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """用 Support 嵌套留一损失选超参，不用测试集指标。

    主指标：nested_holdout_loss_mean（越低越好）。
    相对最优 1% 以内再比 mean_relative_gap、时间步更少、更接近 0.75。
    明确不使用 in_sample_best_loss / CLIP / FID / Test Prompt。
    """
    valid = [r for r in rows if r.get("status") == "ok" and r.get("nested_holdout_loss_mean") is not None]
    if not valid:
        return {
            "status": "incomplete",
            "selected": None,
            "rule": "nested_holdout_loss_mean",
            "reason": "没有完整的敏感性网格结果",
        }

    best_holdout = min(float(r["nested_holdout_loss_mean"]) for r in valid)
    near = [
        r for r in valid
        if float(r["nested_holdout_loss_mean"]) <= best_holdout * 1.01
    ]

    def sort_key(row: dict[str, Any]) -> tuple:
        gap = float(row.get("mean_relative_gap") or 0.0)
        n_t = int(row.get("n_timesteps") or 99)
        scale = float(row.get("lora_scale") or 0.0)
        return (-gap, n_t, abs(scale - REFERENCE_SCALE), scale)

    chosen = sorted(near, key=sort_key)[0]
    in_sample_winner = min(valid, key=lambda r: float(r.get("in_sample_best_loss_mean") or 1e9))
    return {
        "status": "ok",
        "rule": {
            "primary": "nested_holdout_loss_mean",
            "near_best_relative_tol": 0.01,
            "tie_break": [
                "mean_relative_gap_desc",
                "fewer_timesteps",
                "scale_closer_to_0.75",
            ],
            "forbidden": [
                "test_prompts",
                "ground_truth_images",
                "CLIP-I",
                "DINOv2",
                "Clean-FID",
                "in_sample_best_loss as primary",
            ],
        },
        "selected": {
            "timestep_scheme": chosen["timestep_scheme"],
            "n_timesteps": chosen["n_timesteps"],
            "timesteps": chosen["timesteps"],
            "lora_scale": chosen["lora_scale"],
            "nested_holdout_loss_mean": chosen["nested_holdout_loss_mean"],
            "mean_relative_gap": chosen.get("mean_relative_gap"),
            "winner_match_vs_t10": chosen.get("winner_match_vs_t10"),
        },
        "in_sample_loss_would_pick": {
            "timestep_scheme": in_sample_winner["timestep_scheme"],
            "lora_scale": in_sample_winner["lora_scale"],
            "in_sample_best_loss_mean": in_sample_winner.get("in_sample_best_loss_mean"),
            "same_as_nested_choice": (
                in_sample_winner["timestep_scheme"] == chosen["timestep_scheme"]
                and float(in_sample_winner["lora_scale"]) == float(chosen["lora_scale"])
            ),
        },
        "near_best_pool": [
            {
                "timestep_scheme": r["timestep_scheme"],
                "lora_scale": r["lora_scale"],
                "nested_holdout_loss_mean": r["nested_holdout_loss_mean"],
            }
            for r in sorted(near, key=sort_key)
        ],
    }
