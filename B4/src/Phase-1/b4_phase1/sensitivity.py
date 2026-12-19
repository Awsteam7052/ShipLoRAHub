"""时间步数量与 LoRA scale 的敏感性分析。

B4 仍是单候选检索：每个候选单独 enable。网格上复用常驻 LoRA 与 Support 缓存。
选参只使用 Support 嵌套留一，不读取 Test Prompt / Ground Truth。
"""

from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from typing import Any

import torch

from .artifacts import (
    collect_environment,
    dump_run_config,
    ensure_dir,
    setup_logger,
    write_json,
    write_yaml,
)
from .config import Phase1Config
from .data import (
    assert_ready_for_loocv,
    build_data_inventory,
    candidates_for_fold,
    discover_classes,
    load_lora_manifest,
    load_support_pairs,
)
from .engine import RetrievalEngine
from .objective import build_support_cache, evaluate_candidate
from .retrieve import rank_rows, select_winner
from .schemes import (
    kendall_tau,
    mean_items,
    recommend_hyperparams,
    scheme_name,
)


def _rows_from_item_losses(
    fold_id: str,
    candidates,
    items_by_class: dict[str, list[dict[str, Any]]],
    timesteps: tuple[int, ...],
    tie_break: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for expert in candidates:
        items = items_by_class.get(expert.class_name, [])
        loss = mean_items(items, timesteps=timesteps)
        failed = loss is None or not items
        rows.append({
            "fold_id": fold_id,
            "target_class": fold_id,
            "candidate_lora": expert.file_name,
            "candidate_class": expert.class_name,
            "candidate_sha256": expert.sha256,
            "expert_id": expert.expert_id,
            "loss": None if failed else loss,
            "denoising_loss": None if failed else loss,
            "rank": "",
            "status": "failed" if failed else "ok",
            "error": "" if not failed else "missing item losses",
        })
    return rank_rows(rows, tie_break)


def nested_holdout_loss(
    items_by_class: dict[str, list[dict[str, Any]]],
    support_stems: list[str],
    timesteps: tuple[int, ...],
    candidates,
    tie_break: str,
) -> float | None:
    values: list[float] = []
    for hold in support_stems:
        train = [stem for stem in support_stems if stem != hold]
        ranked = _rows_from_item_losses(
            "holdout",
            candidates,
            {
                name: [row for row in items if row.get("support_stem") in train]
                for name, items in items_by_class.items()
            },
            timesteps,
            tie_break,
        )
        valid = [row for row in ranked if row["status"] == "ok"]
        if not valid:
            return None
        winner = min(valid, key=lambda r: (float(r["loss"]), int(r["expert_id"])))
        hold_loss = mean_items(
            items_by_class[winner["candidate_class"]],
            stems=[hold],
            timesteps=timesteps,
        )
        if hold_loss is None:
            return None
        values.append(hold_loss)
    return float(sum(values) / len(values))


def _write_grid_csv(path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: Any) -> str:
    if value is None or value == "":
        return ""
    return f"{float(value):.10g}"


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return mean, var ** 0.5


def export_nested_holdout_tables(
    root,
    fold_rows: list[dict[str, Any]],
    schemes: dict[str, tuple[int, ...]],
    scales: tuple[float, ...],
) -> None:
    """论文主表：nested_holdout_loss 的逐折记录、跨折均值矩阵。"""
    by_fold_fields = [
        "fold_id", "timestep_scheme", "n_timesteps", "lora_scale",
        "nested_holdout_loss", "status", "selected_class", "relative_gap",
    ]
    by_fold_rows = []
    for row in fold_rows:
        by_fold_rows.append({
            "fold_id": row["fold_id"],
            "timestep_scheme": row["timestep_scheme"],
            "n_timesteps": row["n_timesteps"],
            "lora_scale": row["lora_scale"],
            "nested_holdout_loss": _fmt(row.get("nested_holdout_loss")),
            "status": row.get("status", ""),
            "selected_class": row.get("selected_class") or "",
            "relative_gap": _fmt(row.get("relative_gap")),
        })
    _write_grid_csv(root / "nested_holdout_loss_by_fold.csv", by_fold_rows, by_fold_fields)

    summary = _aggregate_grid(fold_rows, schemes)
    mean_fields = [
        "timestep_scheme", "n_timesteps", "lora_scale", "n_folds",
        "nested_holdout_loss_mean", "nested_holdout_loss_std",
        "mean_relative_gap", "status", "timesteps",
    ]
    mean_rows = []
    for row in summary:
        mean_rows.append({
            "timestep_scheme": row["timestep_scheme"],
            "n_timesteps": row["n_timesteps"],
            "lora_scale": row["lora_scale"],
            "n_folds": row["n_folds"],
            "nested_holdout_loss_mean": _fmt(row.get("nested_holdout_loss_mean")),
            "nested_holdout_loss_std": _fmt(row.get("nested_holdout_loss_std")),
            "mean_relative_gap": _fmt(row.get("mean_relative_gap")),
            "status": row["status"],
            "timesteps": " ".join(str(t) for t in row.get("timesteps", [])),
        })
    _write_grid_csv(root / "nested_holdout_loss_mean.csv", mean_rows, mean_fields)

    scale_cols = [f"scale_{s:g}" for s in scales]
    matrix_fields = ["timestep_scheme", "n_timesteps", *scale_cols]
    lookup = {
        (row["timestep_scheme"], float(row["lora_scale"])): row.get("nested_holdout_loss_mean")
        for row in summary
    }
    matrix_rows = []
    for scheme, timesteps in schemes.items():
        record = {
            "timestep_scheme": scheme,
            "n_timesteps": len(timesteps),
        }
        for scale, col in zip(scales, scale_cols):
            record[col] = _fmt(lookup.get((scheme, float(scale))))
        matrix_rows.append(record)
    _write_grid_csv(root / "nested_holdout_loss_mean_matrix.csv", matrix_rows, matrix_fields)
    write_json(root / "nested_holdout_loss_mean.json", summary)


def run_sensitivity(
    cfg: Phase1Config,
    folds: list[str] | None = None,
    cuda_note: str = "",
    dry_run: bool = False,
) -> int:
    root = ensure_dir(cfg.sensitivity_root)
    ensure_dir(root / "logs")
    logger = setup_logger("b4.phase1.sensitivity", root / "logs" / "sensitivity.log")

    schemes = {k: v for k, v in cfg.timestep_schemes.items() if k != "main"}
    if not schemes:
        schemes = {scheme_name(4): cfg.timesteps}
    scales = cfg.sensitivity_lora_scales
    union_ts = cfg.sensitivity_union_timesteps or tuple(sorted({t for ts in schemes.values() for t in ts}))

    experts = load_lora_manifest(cfg)
    inventory = build_data_inventory(cfg, experts)
    write_json(root / "data_inventory.json", inventory)
    write_yaml(root / "config.yaml", dump_run_config(cfg, extra={
        "mode": "sensitivity",
        "timestep_schemes": {k: list(v) for k, v in schemes.items()},
        "lora_scales": list(scales),
        "union_timesteps": list(union_ts),
    }))
    write_json(root / "environment.json", collect_environment({"cuda_visible_note": cuda_note}))
    assert_ready_for_loocv(inventory, cfg.expected_candidate_count)

    available = discover_classes(cfg)
    target_folds = available if not folds else folds
    unknown = [name for name in target_folds if name not in available]
    if unknown:
        raise KeyError(f"未知 Fold: {unknown}")

    logger.info(
        "敏感性分析 | schemes=%s | scales=%s | folds=%d | union_t=%d",
        ",".join(schemes),
        ",".join(str(s) for s in scales),
        len(target_folds),
        len(union_ts),
    )
    if dry_run:
        logger.info("dry-run：网格与数据校验完成")
        write_json(root / "grid.json", {
            "timestep_schemes": {k: list(v) for k, v in schemes.items()},
            "lora_scales": list(scales),
            "union_timesteps": list(union_ts),
            "folds": target_folds,
            "selection_rule": "nested_holdout_loss_mean",
        })
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("敏感性分析需要 CUDA")
    device = torch.device("cuda", 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    engine = RetrievalEngine(cfg, device=device, verbose=True)
    engine.cuda_note = cuda_note
    engine.load_base()
    engine.mount_all_loras(experts)

    expected_combos = len(schemes) * len(scales)
    fold_combo_rows: list[dict[str, Any]] = []
    try:
        for fold_index, class_name in enumerate(target_folds, start=1):
            fold_dir = ensure_dir(root / f"fold_{class_name}")
            combo_path = fold_dir / "fold_metrics.json"
            if combo_path.is_file():
                saved = json.loads(combo_path.read_text(encoding="utf-8"))
                if isinstance(saved, list) and len(saved) == expected_combos:
                    logger.info("==== Fold %d/%d %s（读取已完成结果）====", fold_index, len(target_folds), class_name)
                    fold_combo_rows.extend(saved)
                    export_nested_holdout_tables(root, fold_combo_rows, schemes, scales)
                    continue

            logger.info("==== Fold %d/%d %s ====", fold_index, len(target_folds), class_name)
            support = load_support_pairs(cfg, class_name)
            excluded, candidates = candidates_for_fold(experts, class_name)
            engine.disable_all_loras()
            cache = build_support_cache(engine, cfg, support, timesteps=union_ts)
            stems = [item.pair.stem for item in cache.items]

            items_by_scale: dict[float, dict[str, list[dict[str, Any]]]] = {}
            for scale in scales:
                logger.info("  scale=%.2f 评估 %d 个候选（union %d 步）", scale, len(candidates), len(union_ts))
                items_by_class: dict[str, list[dict[str, Any]]] = {}
                for cand_i, expert in enumerate(candidates, start=1):
                    started = time.time()
                    engine.activate_lora(expert, float(scale))
                    result = evaluate_candidate(engine, cache, batch_eval=cfg.batch_eval, chunk_size=16)
                    engine.disable_all_loras()
                    items_by_class[expert.class_name] = result.item_losses if result.status == "ok" else []
                    logger.info(
                        "    [%d/%d] %s status=%s loss=%s %.1fs",
                        cand_i,
                        len(candidates),
                        expert.file_name,
                        result.status,
                        "" if result.loss is None else f"{result.loss:.6g}",
                        time.time() - started,
                    )
                    if result.status != "ok":
                        logger.warning("    %s failed: %s", expert.file_name, result.error)
                items_by_scale[float(scale)] = items_by_class
            write_json(fold_dir / "union_item_losses.json", {
                str(scale): payload for scale, payload in items_by_scale.items()
            })

            fold_rows: list[dict[str, Any]] = []
            for scheme, timesteps in schemes.items():
                for scale in scales:
                    items_by_class = items_by_scale[float(scale)]
                    rows = _rows_from_item_losses(
                        class_name, candidates, items_by_class, timesteps, cfg.tie_break,
                    )
                    decision = select_winner(rows, cfg)
                    nested = nested_holdout_loss(
                        items_by_class, stems, timesteps, candidates, cfg.tie_break,
                    )
                    selected = decision.get("selected")
                    fold_rows.append({
                        "fold_id": class_name,
                        "timestep_scheme": scheme,
                        "n_timesteps": len(timesteps),
                        "timesteps": list(timesteps),
                        "lora_scale": float(scale),
                        "status": decision["status"],
                        "selected_lora": None if selected is None else selected["candidate_lora"],
                        "selected_class": None if selected is None else selected["candidate_class"],
                        "best_loss": decision.get("best_loss"),
                        "runner_up_loss": decision.get("runner_up_loss"),
                        "loss_gap": decision.get("loss_gap"),
                        "relative_gap": decision.get("relative_gap"),
                        "nested_holdout_loss": nested,
                        "ranks": {
                            row["candidate_class"]: row["rank"]
                            for row in rows if row["rank"] != ""
                        },
                    })
            write_json(combo_path, fold_rows)
            fold_combo_rows.extend(fold_rows)
            export_nested_holdout_tables(root, fold_combo_rows, schemes, scales)
            logger.info("  已写入 nested_holdout 表（累计 %d 折）", len({r['fold_id'] for r in fold_combo_rows}))
    finally:
        engine.unload()

    combo_summary = _aggregate_grid(fold_combo_rows, schemes)
    recommendation = recommend_hyperparams(combo_summary)
    write_json(root / "fold_combos.json", fold_combo_rows)
    write_json(root / "grid_summary.json", combo_summary)
    write_json(root / "hyperparam_recommendation.json", recommendation)
    export_nested_holdout_tables(root, fold_combo_rows, schemes, scales)
    _write_grid_csv(
        root / "grid_summary.csv",
        [
            {
                **{k: v for k, v in row.items() if k != "timesteps"},
                "timesteps": " ".join(str(t) for t in row.get("timesteps", [])),
            }
            for row in combo_summary
        ],
        [
            "timestep_scheme", "n_timesteps", "lora_scale", "status",
            "n_folds", "nested_holdout_loss_mean", "nested_holdout_loss_std",
            "mean_relative_gap",
            "in_sample_best_loss_mean", "winner_match_vs_t10", "kendall_tau_vs_t10",
            "winner_flip_rate_adjacent_scale", "timesteps",
        ],
    )
    logger.info("推荐超参: %s", recommendation.get("selected"))
    logger.info("敏感性分析结束: %s", root)
    return 0


def _aggregate_grid(
    fold_rows: list[dict[str, Any]],
    schemes: dict[str, tuple[int, ...]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in fold_rows:
        grouped[(row["timestep_scheme"], float(row["lora_scale"]))].append(row)

    t10_name = next((name for name in schemes if name.startswith("t10")), None)
    summary: list[dict[str, Any]] = []
    for (scheme, scale), rows in sorted(grouped.items()):
        ok_rows = [r for r in rows if r["status"] == "selection_complete"]
        nested_vals = [float(r["nested_holdout_loss"]) for r in ok_rows if r.get("nested_holdout_loss") is not None]
        gap_vals = [float(r["relative_gap"]) for r in ok_rows if r.get("relative_gap") is not None]
        in_sample = [float(r["best_loss"]) for r in ok_rows if r.get("best_loss") is not None]

        match_t10 = []
        tau_t10 = []
        if t10_name is not None:
            ref_map = {
                r["fold_id"]: r
                for r in fold_rows
                if r["timestep_scheme"] == t10_name and float(r["lora_scale"]) == scale
            }
            for row in ok_rows:
                ref = ref_map.get(row["fold_id"])
                if ref is None or ref.get("selected_class") is None:
                    continue
                match_t10.append(int(row.get("selected_class") == ref.get("selected_class")))
                tau = kendall_tau(row.get("ranks") or {}, ref.get("ranks") or {})
                if tau is not None:
                    tau_t10.append(tau)

        flip_vals = []
        neighbor_scales = sorted({s for sch, s in grouped if sch == scheme})
        idx = neighbor_scales.index(scale) if scale in neighbor_scales else -1
        if idx >= 0 and idx + 1 < len(neighbor_scales):
            nxt = neighbor_scales[idx + 1]
            nxt_map = {
                r["fold_id"]: r.get("selected_class")
                for r in grouped[(scheme, nxt)]
            }
            for row in ok_rows:
                other = nxt_map.get(row["fold_id"])
                if other is None or row.get("selected_class") is None:
                    continue
                flip_vals.append(int(row["selected_class"] != other))

        summary.append({
            "timestep_scheme": scheme,
            "n_timesteps": len(schemes[scheme]),
            "timesteps": list(schemes[scheme]),
            "lora_scale": scale,
            "status": "ok" if ok_rows else "incomplete",
            "n_folds": len(ok_rows),
            "nested_holdout_loss_mean": _mean_std(nested_vals)[0],
            "nested_holdout_loss_std": _mean_std(nested_vals)[1],
            "mean_relative_gap": None if not gap_vals else sum(gap_vals) / len(gap_vals),
            "in_sample_best_loss_mean": None if not in_sample else sum(in_sample) / len(in_sample),
            "winner_match_vs_t10": None if not match_t10 else sum(match_t10) / len(match_t10),
            "kendall_tau_vs_t10": None if not tau_t10 else sum(tau_t10) / len(tau_t10),
            "winner_flip_rate_adjacent_scale": None if not flip_vals else sum(flip_vals) / len(flip_vals),
        })
    return summary
