from __future__ import annotations

import json
import time
from typing import Any

import torch

from .artifacts import (
    append_or_replace_all_scores,
    collect_environment,
    dump_run_config,
    ensure_dir,
    negative_prompt_sha256,
    setup_logger,
    utc_now,
    write_candidate_scores_csv,
    write_json,
    write_summary_row,
    write_yaml,
)
from .config import Phase1Config
from .data import (
    LoRAExpert,
    assert_ready_for_loocv,
    build_data_inventory,
    build_fold_input_manifest,
    candidates_for_fold,
    discover_classes,
    load_lora_manifest,
    load_support_pairs,
    support_manifest_sha256,
)
from .engine import RetrievalEngine
from .hashing import sha256_file
from .objective import CandidateLossResult, build_support_cache, evaluate_candidate


def rank_rows(rows: list[dict[str, Any]], tie_break: str) -> list[dict[str, Any]]:
    def sort_key(row: dict[str, Any]) -> tuple:
        ok = row["status"] == "ok" and row["loss"] is not None
        loss = float(row["loss"]) if ok else float("inf")
        expert_id = int(row["expert_id"])
        name = str(row["candidate_lora"])
        if tie_break != "expert_id_asc":
            raise ValueError(f"未知 tie_break 规则: {tie_break}")
        return (0 if ok else 1, loss, expert_id, name)

    ordered = sorted(rows, key=sort_key)
    rank = 1
    for row in ordered:
        if row["status"] == "ok" and row["loss"] is not None:
            row["rank"] = rank
            rank += 1
        else:
            row["rank"] = ""
    return ordered


def select_winner(
    rows: list[dict[str, Any]],
    cfg: Phase1Config,
) -> dict[str, Any]:
    valid = [row for row in rows if row["status"] == "ok" and row["loss"] is not None]
    failed = [row for row in rows if row not in valid]
    complete = (not cfg.require_all_candidates) or (len(valid) >= cfg.expected_candidate_count)

    if not valid or not complete:
        return {
            "status": "selection_incomplete",
            "selected": None,
            "runner_up": None,
            "valid_candidate_count": len(valid),
            "failed_candidates": [row["candidate_lora"] for row in failed],
            "reason": (
                f"有效候选 {len(valid)} < {cfg.expected_candidate_count}"
                if cfg.require_all_candidates
                else "没有有效候选"
            ),
        }

    ranked = [row for row in rows if row.get("rank") != ""]
    ranked = sorted(ranked, key=lambda r: int(r["rank"]))
    best = ranked[0]
    runner = ranked[1] if len(ranked) > 1 else None
    best_loss = float(best["loss"])
    runner_loss = float(runner["loss"]) if runner is not None else None
    loss_gap = None if runner_loss is None else runner_loss - best_loss
    denom = max(abs(runner_loss), cfg.relative_gap_epsilon) if runner_loss is not None else None
    relative_gap = None if loss_gap is None or denom is None else loss_gap / denom
    return {
        "status": "selection_complete",
        "selected": best,
        "runner_up": runner,
        "best_loss": best_loss,
        "runner_up_loss": runner_loss,
        "loss_gap": loss_gap,
        "relative_gap": relative_gap,
        "valid_candidate_count": len(valid),
        "failed_candidates": [row["candidate_lora"] for row in failed],
        "reason": "",
    }


def _format_loss(value: Any) -> str:
    if value is None or value == "":
        return ""
    return f"{float(value):.10g}"


def run_one_fold(
    cfg: Phase1Config,
    engine: RetrievalEngine,
    experts: list[LoRAExpert],
    class_name: str,
    logger,
    base_reused: bool,
) -> dict[str, Any]:
    fold_dir = ensure_dir(cfg.fold_dir(class_name))
    log_dir = ensure_dir(fold_dir / "logs")
    fold_logger = setup_logger(f"b4.phase1.{class_name}", log_dir / "fold.log")
    started = time.time()
    engine.reset_peak_vram()

    support = load_support_pairs(cfg, class_name)
    excluded, candidates = candidates_for_fold(experts, class_name)
    if len(candidates) != cfg.expected_candidate_count:
        raise RuntimeError(
            f"{class_name}: 候选数为 {len(candidates)}，协议要求 {cfg.expected_candidate_count}"
        )

    input_manifest = build_fold_input_manifest(cfg, class_name, support, excluded, candidates)
    write_json(fold_dir / "input_manifest.json", input_manifest)
    run_config = dump_run_config(cfg, extra={
        "fold_id": class_name,
        "negative_prompt_sha256": negative_prompt_sha256(cfg),
        "base_model_index_sha256": sha256_file(cfg.base_model_dir / "model_index.json"),
    })
    write_yaml(fold_dir / "run_config.yaml", run_config)

    fold_logger.info("Fold %s: 排除 %s，候选 %d", class_name, excluded.file_name, len(candidates))
    logger.info("准备 %s 的 Support 缓存（5 图 × %d 时间步）", class_name, len(cfg.timesteps))
    cache = build_support_cache(engine, cfg, support)
    write_json(fold_dir / "support_cache_manifest.json", {
        "n_support": len(cache.items),
        "timesteps": list(cache.timesteps),
        "sigmas": cache.sigmas,
        "noise_seed_base": cache.noise_seed_base,
        "n_chunks": cache.n_chunks,
        "vae_scaling_factor": cache.vae_scaling_factor,
        "vae_shift_factor": cache.vae_shift_factor,
        "latent_shape": list(cache.items[0].z0.shape),
        "stems": [item.pair.stem for item in cache.items],
    })

    item_losses_payload: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for index, expert in enumerate(candidates, start=1):
        cand_started = time.time()
        fold_logger.info("[%d/%d] 评估 %s", index, len(candidates), expert.file_name)
        logger.info("  [%d/%d] %s", index, len(candidates), expert.file_name)
        if expert.class_name == excluded.class_name:
            raise RuntimeError(f"{class_name}: 目标 LoRA 进入了候选评测，违反留一协议")
        try:
            engine.activate_lora(expert, cfg.lora_scale)
            result = evaluate_candidate(engine, cache, batch_eval=cfg.batch_eval)
        except Exception as exc:
            result = CandidateLossResult(None, "failed", f"{type(exc).__name__}: {exc}", [])
        finally:
            try:
                engine.disable_all_loras()
            except Exception as clear_exc:
                fold_logger.warning("disable LoRA 失败: %s", clear_exc)

        elapsed = time.time() - cand_started
        rows.append({
            "fold_id": class_name,
            "target_class": class_name,
            "candidate_lora": expert.file_name,
            "candidate_class": expert.class_name,
            "candidate_sha256": expert.sha256,
            "expert_id": expert.expert_id,
            "loss": result.loss,
            "denoising_loss": result.loss,
            "rank": "",
            "status": result.status,
            "error": result.error,
            "elapsed_sec": round(elapsed, 4),
            "n_items": len(result.item_losses),
        })
        item_losses_payload[expert.file_name] = {
            "status": result.status,
            "mean_loss": result.loss,
            "error": result.error,
            "items": result.item_losses,
        }
        fold_logger.info(
            "    status=%s loss=%s elapsed=%.2fs",
            result.status,
            _format_loss(result.loss),
            elapsed,
        )

    rows = rank_rows(rows, cfg.tie_break)
    csv_rows = []
    for row in rows:
        dumped = dict(row)
        dumped["loss"] = _format_loss(row["loss"])
        dumped["denoising_loss"] = _format_loss(row["denoising_loss"])
        csv_rows.append(dumped)
    write_candidate_scores_csv(fold_dir / "candidate_scores.csv", csv_rows)
    write_json(fold_dir / "item_losses.json", item_losses_payload)

    decision = select_winner(rows, cfg)
    retrieval_time = time.time() - started
    peak_vram = engine.peak_vram_gb()
    selected = decision["selected"]
    runner = decision["runner_up"]

    selection = {
        "protocol": cfg.protocol,
        "phase": cfg.phase,
        "selection_version": cfg.selection_version,
        "fold_id": class_name,
        "target_class": class_name,
        "status": decision["status"],
        "excluded_target_lora": excluded.file_name,
        "excluded_target_lora_sha256": excluded.sha256,
        "selected_lora": None if selected is None else selected["candidate_lora"],
        "selected_lora_class": None if selected is None else selected["candidate_class"],
        "selected_lora_sha256": None if selected is None else selected["candidate_sha256"],
        "selected_loss": None if selected is None else selected["loss"],
        "runner_up_lora": None if runner is None else runner["candidate_lora"],
        "runner_up_loss": decision.get("runner_up_loss"),
        "loss_gap": decision.get("loss_gap"),
        "relative_gap": decision.get("relative_gap"),
        "relative_gap_epsilon": cfg.relative_gap_epsilon,
        "tie_break": cfg.tie_break,
        "candidate_count": len(candidates),
        "valid_candidate_count": decision["valid_candidate_count"],
        "failed_candidates": decision["failed_candidates"],
        "incomplete_reason": decision.get("reason", ""),
        "support_manifest_sha256": support_manifest_sha256(input_manifest),
        "base_model_dir": str(cfg.base_model_dir),
        "base_model_index_sha256": sha256_file(cfg.base_model_dir / "model_index.json"),
        "config_sha256": cfg.fingerprint(),
        "lora_scale": cfg.lora_scale,
        "timesteps": list(cfg.timesteps),
        "noise_seed_base": cfg.noise_seed_base,
        "mse_reduction": cfg.mse_reduction,
        "l1_alpha": cfg.l1_alpha,
        "use_cfg": cfg.use_cfg,
        "lora_resident": bool(cfg.resident_loras),
        "active_adapter_policy": "single_candidate_enable_held_out_always_disabled",
        "retrieval_time_sec": round(retrieval_time, 4),
        "retrieval_peak_vram_gb": round(peak_vram, 4),
        "retrieval_time_includes_base_load": False,
        "support_cached": True,
        "base_model_reused": base_reused,
        "selection_timestamp": utc_now(),
    }
    write_json(fold_dir / "selection.json", selection)

    env = collect_environment({
        "fold_id": class_name,
        "cuda_visible_note": getattr(engine, "cuda_note", ""),
        "base_load_seconds": engine.load_seconds,
        "peak_vram_gb": peak_vram,
    })
    write_json(fold_dir / "environment.json", env)

    summary = {
        "fold_id": class_name,
        "target_class": class_name,
        "status": decision["status"],
        "selected_lora": selection["selected_lora"] or "",
        "selected_lora_sha256": selection["selected_lora_sha256"] or "",
        "best_loss": _format_loss(selection["selected_loss"]),
        "runner_up_lora": selection["runner_up_lora"] or "",
        "runner_up_loss": _format_loss(selection["runner_up_loss"]),
        "loss_gap": _format_loss(selection["loss_gap"]),
        "relative_gap": _format_loss(selection["relative_gap"]),
        "candidate_count": len(candidates),
        "valid_candidate_count": decision["valid_candidate_count"],
        "failed_count": len(decision["failed_candidates"]),
        "retrieval_time_sec": round(retrieval_time, 4),
        "retrieval_peak_vram_gb": round(peak_vram, 4),
        "support_cached": True,
        "base_model_reused": base_reused,
    }
    append_or_replace_all_scores(cfg.selection_root / "candidate_scores_all.csv", class_name, csv_rows)
    write_summary_row(cfg.selection_root / "retrieval_summary.csv", summary)

    logger.info(
        "Fold %s → %s | selected=%s loss=%s time=%.1fs peak=%.2fGB",
        class_name,
        decision["status"],
        selection["selected_lora"],
        _format_loss(selection["selected_loss"]),
        retrieval_time,
        peak_vram,
    )
    return selection


def fold_is_complete(cfg: Phase1Config, class_name: str) -> bool:
    path = cfg.fold_dir(class_name) / "selection.json"
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return payload.get("status") == "selection_complete"


def run_phase1(
    cfg: Phase1Config,
    folds: list[str] | None = None,
    resume: bool = True,
    force: bool = False,
    dry_run: bool = False,
    cuda_note: str = "",
) -> int:
    selection_root = ensure_dir(cfg.selection_root)
    ensure_dir(selection_root / "logs")
    logger = setup_logger("b4.phase1", selection_root / "logs" / "phase1.log")

    experts = load_lora_manifest(cfg)
    inventory = build_data_inventory(cfg, experts)
    write_json(selection_root / "data_inventory.json", inventory)
    write_yaml(selection_root / "config.yaml", dump_run_config(cfg))
    write_json(selection_root / "environment.json", collect_environment({"cuda_visible_note": cuda_note}))
    assert_ready_for_loocv(inventory, cfg.expected_candidate_count)

    available = discover_classes(cfg)
    target_folds = available if not folds else folds
    unknown = [name for name in target_folds if name not in available]
    if unknown:
        raise KeyError(f"未知 Fold: {unknown}；可用: {available}")

    logger.info("B4 阶段一 | version=%s | folds=%s", cfg.selection_version, ",".join(target_folds))
    if dry_run:
        logger.info("dry-run：已完成数据清单与映射校验，不加载底模")
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA，B4 阶段一需要 GPU")
    device = torch.device("cuda", 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    engine = RetrievalEngine(cfg, device=device, verbose=True)
    engine.cuda_note = cuda_note
    engine.load_base()
    engine.mount_all_loras(experts)

    try:
        for index, class_name in enumerate(target_folds):
            if resume and not force and fold_is_complete(cfg, class_name):
                logger.info("跳过已完成 Fold: %s", class_name)
                continue
            logger.info("==== Fold %d/%d %s ====", index + 1, len(target_folds), class_name)
            run_one_fold(
                cfg,
                engine,
                experts,
                class_name,
                logger,
                base_reused=True,
            )
    finally:
        engine.unload()
    logger.info("阶段一结束，结果目录: %s", selection_root)
    return 0
