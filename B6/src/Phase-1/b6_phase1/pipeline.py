from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

from .artifacts import (
    GEN_SNAPSHOT_FIELDS,
    NA,
    SEED_MAP_FIELDS,
    cma_trace_fields,
    collect_environment,
    dump_run_config,
    ensure_dir,
    format_loss,
    load_json_if_exists,
    negative_prompt_sha256,
    say,
    setup_logger,
    utc_now,
    write_candidate_scores_csv,
    write_csv,
    write_json,
    write_square_matrix_csv,
    write_summary_row,
    write_weights_sha256,
    write_yaml,
)
from .cma_optimizer import run_cma
from .config import Phase1Config
from .data import (
    LoRAExpert,
    assert_ready_for_loocv,
    build_data_inventory,
    build_fold_input_manifest,
    build_seed_map_rows,
    candidates_for_fold,
    discover_classes,
    load_lora_manifest,
    load_support_pairs,
    support_manifest_sha256,
)
from .engine import RetrievalEngine
from .hashing import sha256_file, sha256_json, sha256_weights
from .objective import attach_probe_batch, build_support_cache
from .retrieve import run_retrieve


def fold_is_complete(root: Path, class_name: str) -> bool:
    payload = load_json_if_exists(root / f"fold_{class_name}" / "weights.json")
    if not payload:
        return False
    return payload.get("status") in {"adapt_complete", "fallback_b4"}


def write_global_sidecars(cfg: Phase1Config, root: Path, experts: list[LoRAExpert], cuda_note: str) -> None:
    inventory = build_data_inventory(cfg, experts)
    write_json(root / "data_inventory.json", inventory)
    write_yaml(root / "config.yaml", dump_run_config(cfg))
    write_json(root / "environment.json", collect_environment({"cuda_visible_note": cuda_note}))
    seed_rows = build_seed_map_rows(cfg, experts)
    write_csv(root / "seed_map.csv", SEED_MAP_FIELDS, seed_rows)
    assert_ready_for_loocv(inventory, cfg)
    notes = inventory.get("rank_alpha_notes") or []
    if notes:
        say("⚠️  rank/alpha 与协议不完全一致: " + " ; ".join(notes))
    say(f"📦 数据清单已写入 {root / 'data_inventory.json'}")
    say(f"🌱 seed_map.csv 共 {len(seed_rows)} 行（按 Prompts 文件名排序，不读正文）")


def rebuild_global_matrices(cfg: Phase1Config, root: Path, experts: list[LoRAExpert]) -> None:
    names = [e.class_name for e in experts]
    retrieve_cells: dict[tuple[str, str], Any] = {}
    weight_cells: dict[tuple[str, str], Any] = {}
    for expert in experts:
        fold_dir = root / f"fold_{expert.class_name}"
        retrieve = load_json_if_exists(fold_dir / "retrieve.json")
        weights = load_json_if_exists(fold_dir / "weights.json")
        if retrieve:
            for row in retrieve.get("ranking") or []:
                cand = str(row.get("class_name") or "")
                loss = row.get("loss")
                if cand:
                    retrieve_cells[(expert.class_name, cand)] = format_loss(loss) if loss is not None else NA
        if weights:
            selected = list(weights.get("selected_order") or [])
            w = list(weights.get("w") or [])
            for name, value in zip(selected, w):
                weight_cells[(expert.class_name, str(name))] = format_loss(value)
    write_square_matrix_csv(root / "retrieve_matrix.csv", names, retrieve_cells)
    write_square_matrix_csv(root / "weight_matrix_20x19.csv", names, weight_cells)


def _csv_candidate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    dumped = []
    for row in rows:
        item = dict(row)
        item["loss"] = format_loss(row.get("loss"))
        dumped.append(item)
    return dumped


def run_one_fold(
    cfg: Phase1Config,
    engine: RetrievalEngine,
    experts: list[LoRAExpert],
    class_name: str,
    root: Path,
    logger,
    compose_if_retrieve_weak: bool = True,
) -> dict[str, Any]:
    fold_dir = ensure_dir(cfg.fold_dir(class_name, root=root))
    log_dir = ensure_dir(fold_dir / "logs")
    fold_logger = setup_logger(f"b6.phase1.{class_name}", log_dir / "fold.log")
    started = time.time()
    engine.reset_peak_vram()

    support = load_support_pairs(cfg, class_name)
    excluded, candidates = candidates_for_fold(experts, class_name)
    if len(candidates) != cfg.expected_candidate_count:
        raise RuntimeError(
            f"{class_name}: 候选数为 {len(candidates)}，协议要求 {cfg.expected_candidate_count}"
        )
    engine.hold_out(excluded.class_name)

    input_manifest = build_fold_input_manifest(cfg, class_name, support, excluded, candidates)
    write_json(fold_dir / "input_manifest.json", input_manifest)
    write_yaml(fold_dir / "run_config.yaml", dump_run_config(cfg, extra={
        "fold_id": class_name,
        "negative_prompt_sha256": negative_prompt_sha256(cfg),
        "base_model_index_sha256": sha256_file(cfg.base_model_dir / "model_index.json"),
        "support_manifest_sha256": support_manifest_sha256(input_manifest),
    }))

    say(f"\n{'═' * 64}")
    say(f"🚢 Fold {class_name} | 排除目标专家 {excluded.file_name} | 候选 {len(candidates)}")
    say(f"{'═' * 64}")
    fold_logger.info("Fold %s exclude=%s candidates=%d", class_name, excluded.file_name, len(candidates))

    cache = build_support_cache(engine, cfg, support)
    attach_probe_batch(engine, cache, cfg)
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
        "note": "同一组 ε 复用于 19 个专家与后续 CMA",
        "probe_on_gpu": bool(cache.gpu is not None),
        "n_probe_items": len(cache.items) * len(cache.timesteps),
    })

    experts_by_class = {e.class_name: e for e in experts}
    retrieve = run_retrieve(cfg, engine, cache, excluded, candidates, experts_by_class)
    retrieve_payload = dict(retrieve["payload"])
    write_candidate_scores_csv(fold_dir / "candidate_scores.csv", _csv_candidate_rows(retrieve["rows"]))
    write_json(fold_dir / "item_losses.json", retrieve["item_losses"])
    write_json(fold_dir / "retrieve.json", retrieve_payload)
    retrieve_sha256 = sha256_file(fold_dir / "retrieve.json")
    retrieve_payload["retrieve_sha256"] = retrieve_sha256
    write_json(fold_dir / "retrieve.json", retrieve_payload)

    selected = retrieve["selected_experts"]
    if not selected:
        raise RuntimeError(f"{class_name}: Top-M 为空")

    if not retrieve_payload.get("g0_pass") and not compose_if_retrieve_weak:
        say("🛑 G0 未过关，按校准闸门跳过 CMA")
        tops = [e.class_name for e in selected] + ["", "", ""]
        summary = {
            "fold_id": class_name,
            "target_class": class_name,
            "status": "retrieve_weak",
            "M": len(selected),
            "top1": tops[0],
            "top2": tops[1],
            "top3": tops[2],
            "n_eval": 0,
            "mse": "",
            "mse_at_zero": format_loss(retrieve["mse_at_zero"]),
            "mse_top1": format_loss(retrieve["mse_top1"]),
            "mse_equal": "",
            "gap": format_loss(retrieve["gap"]),
            "retrieve_time_sec": round(float(retrieve["retrieve_time_sec"]), 4),
            "cma_time_sec": 0.0,
            "adapt_peak_vram_gb": round(float(engine.peak_vram_gb()), 4),
            "cma_seed": "",
            "w_sha256": "",
        }
        write_summary_row(root / "adapt_summary.csv", summary)
        rebuild_global_matrices(cfg, root, experts)
        return {
            "weights": {},
            "retrieve": retrieve_payload,
            "summary": summary,
            "g0_pass": False,
            "g1_pass": False,
        }

    def on_snapshot(generation: int, info: dict[str, Any]) -> None:
        write_json(fold_dir / f"weights_at_gen{generation}.json", {
            "fold_id": class_name,
            "n_gen": generation,
            "n_eval": info.get("n_eval"),
            "selected_order": [e.class_name for e in selected],
            "w": info.get("w"),
            "mse_rec": info.get("mse_rec"),
            "mse_best_seen": info.get("mse_best_seen"),
            "best_seen_w": info.get("best_seen_w"),
            "sigma": info.get("sigma"),
            "note": "过程快照，阶段二只读终态 weights.json",
        })

    cma = run_cma(
        cfg,
        engine,
        cache,
        excluded,
        selected,
        mse_at_zero=float(retrieve["mse_at_zero"]),
        mse_top1=retrieve["mse_top1"],
        on_snapshot=on_snapshot,
    )
    write_csv(fold_dir / "cma_trace.csv", cma_trace_fields(len(selected)), cma["trace"])
    write_csv(fold_dir / "gen_snapshot.csv", GEN_SNAPSHOT_FIELDS, cma["snapshots"])

    w_sha256 = sha256_weights(cma["w"])
    fallback = {
        "used": cma["status"] == "fallback_b4",
        "selected_lora": selected[0].file_name,
        "selected_class": selected[0].class_name,
        "scale": cfg.b4_reference_scale,
        "reason": "" if cma["g1_pass"] else "mse(w) 未同时优于 mse(0) 与 mse(Top-1)",
    }
    weights_payload = {
        "protocol": cfg.protocol,
        "adapt_version": cfg.adapt_version,
        "fold_id": class_name,
        "target_class": class_name,
        "target_expert_id": excluded.expert_id,
        "target_class_id": excluded.class_id,
        "status": cma["status"],
        "M": len(selected),
        "M_config": cfg.M,
        "selected_order": [e.class_name for e in selected],
        "selected_files": [e.file_name for e in selected],
        "selected_expert_ids": [e.expert_id for e in selected],
        "w": cma["w"],
        "retrieve_scale": cfg.retrieve_scale,
        "popsize": cfg.popsize,
        "n_gen": cfg.n_gen,
        "budget": cfg.budget,
        "sigma0": cfg.sigma0,
        "extra_global_scale": cfg.extra_global_scale,
        "n_eval": cma["n_eval"],
        "mse": cma["mse"],
        "mse_at_zero": retrieve["mse_at_zero"],
        "mse_top1": retrieve["mse_top1"],
        "mse_top1_b4": retrieve.get("mse_top1_b4"),
        "mse_equal": cma["mse_equal"],
        "oracle": retrieve_payload.get("oracle"),
        "g0_better_than_zero": retrieve_payload.get("g0_better_than_zero"),
        "g0_gap_1pct": retrieve_payload.get("g0_gap_1pct"),
        "cma_init": cma["x0"],
        "mix_mode": cfg.mix_mode,
        "mix_total_scale": cfg.mix_total_scale,
        "mse_best_seen": cma["best_seen_mse"],
        "best_seen_w": cma["best_seen_w"],
        "gap": retrieve["gap"],
        "retrieve_status": retrieve_payload["status"],
        "fallback": fallback,
        "cma_seed": cma["cma_seed"],
        "cma_x0": cma["x0"],
        "box": list(cfg.box),
        "retrieve_sha256": retrieve_sha256,
        "w_sha256": w_sha256,
        "g1_vs_zero": cma["g1_vs_zero"],
        "g1_vs_top1": cma["g1_vs_top1"],
        "timestamp": utc_now(),
        "note": (
            f"status=fallback_b4 时阶段二不得使用 w，改用 fallback.selected_lora + scale={cfg.b4_reference_scale}."
            if fallback["used"] else
            "阶段二只读本文件：set_adapters(selected_order, w)。"
        ),
    }
    write_json(fold_dir / "weights.json", weights_payload)
    file_sha = write_weights_sha256(fold_dir / "weights.json")

    env = collect_environment({
        "fold_id": class_name,
        "cuda_visible_note": getattr(engine, "cuda_note", ""),
        "base_load_seconds": engine.load_seconds,
        "peak_vram_gb": engine.peak_vram_gb(),
        "weights_file_sha256": file_sha,
    })
    write_json(fold_dir / "environment.json", env)

    tops = [e.class_name for e in selected] + ["", "", ""]
    summary = {
        "fold_id": class_name,
        "target_class": class_name,
        "status": cma["status"],
        "M": len(selected),
        "top1": tops[0],
        "top2": tops[1],
        "top3": tops[2],
        "n_eval": cma["n_eval"],
        "mse": format_loss(cma["mse"]),
        "mse_at_zero": format_loss(retrieve["mse_at_zero"]),
        "mse_top1": format_loss(retrieve["mse_top1"]),
        "mse_equal": format_loss(cma["mse_equal"]),
        "gap": format_loss(retrieve["gap"]),
        "retrieve_time_sec": round(float(retrieve["retrieve_time_sec"]), 4),
        "cma_time_sec": round(float(cma["cma_time_sec"]), 4),
        "adapt_peak_vram_gb": round(float(engine.peak_vram_gb()), 4),
        "cma_seed": cma["cma_seed"],
        "w_sha256": w_sha256,
    }
    write_summary_row(root / "adapt_summary.csv", summary)
    rebuild_global_matrices(cfg, root, experts)

    elapsed = time.time() - started
    logger.info(
        "Fold %s → %s | top=%s | mse=%s gap=%s time=%.1fs peak=%.2fGB",
        class_name,
        cma["status"],
        ",".join(e.class_name for e in selected),
        format_loss(cma["mse"]),
        format_loss(retrieve["gap"]),
        elapsed,
        engine.peak_vram_gb(),
    )
    say(
        f"💾 已写入 {fold_dir / 'weights.json'} | status={cma['status']} | "
        f"检索 {retrieve['retrieve_time_sec']:.1f}s + CMA {cma['cma_time_sec']:.1f}s | "
        f"峰值 {engine.peak_vram_gb():.2f}GB"
    )
    if cache.gpu:
        cache.gpu.clear()
        cache.gpu = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "weights": weights_payload,
        "retrieve": retrieve_payload,
        "summary": summary,
        "g0_pass": bool(retrieve_payload.get("g0_pass")),
        "g1_pass": bool(cma["g1_pass"]),
    }


def prepare_engine(cfg: Phase1Config, cuda_note: str) -> RetrievalEngine:
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA，B6 阶段一需要 GPU")
    device = torch.device("cuda", 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    engine = RetrievalEngine(cfg, device=device, verbose=True)
    engine.cuda_note = cuda_note
    engine.load_base()
    return engine


def run_folds(
    cfg: Phase1Config,
    folds: list[str] | None,
    *,
    root: Path,
    resume: bool,
    force: bool,
    dry_run: bool,
    cuda_note: str,
    logger_name: str,
    log_name: str,
    compose_if_retrieve_weak: bool = True,
) -> dict[str, Any]:
    ensure_dir(root)
    ensure_dir(root / "logs")
    logger = setup_logger(logger_name, root / "logs" / log_name)

    experts = load_lora_manifest(cfg)
    write_global_sidecars(cfg, root, experts, cuda_note)

    available = discover_classes(cfg)
    target_folds = available if not folds else list(folds)
    unknown = [name for name in target_folds if name not in available]
    if unknown:
        raise KeyError(f"未知 Fold: {unknown}；可用: {available}")
    missing_map = [name for name in target_folds if name not in {e.class_name for e in experts}]
    if missing_map:
        raise KeyError(f"manifest 无精确映射: {missing_map}")

    say(f"🧭 计划折: {', '.join(target_folds)}")
    if dry_run:
        say("🧪 dry-run：数据与映射已校验，不加载底模、不跑检索/CMA")
        logger.info("dry-run complete")
        return {"dry_run": True, "folds": target_folds, "results": {}}

    engine = prepare_engine(cfg, cuda_note)
    engine.mount_all_loras(experts)
    results: dict[str, Any] = {}
    try:
        for index, class_name in enumerate(target_folds, start=1):
            if resume and not force and fold_is_complete(root, class_name):
                say(f"⏭️  跳过已完成折 {class_name}（weights.json 终态已存在）")
                logger.info("skip complete fold %s", class_name)
                payload = load_json_if_exists(root / f"fold_{class_name}" / "weights.json") or {}
                retrieve = load_json_if_exists(root / f"fold_{class_name}" / "retrieve.json") or {}
                results[class_name] = {
                    "weights": payload,
                    "retrieve": retrieve,
                    "g0_pass": bool(retrieve.get("g0_pass")),
                    "g1_pass": payload.get("status") == "adapt_complete",
                    "skipped": True,
                }
                continue
            say(f"\n🚀 [{index}/{len(target_folds)}] 开始 {class_name}")
            results[class_name] = run_one_fold(
                cfg,
                engine,
                experts,
                class_name,
                root,
                logger,
                compose_if_retrieve_weak=compose_if_retrieve_weak,
            )
    finally:
        engine.unload()
        say("🧹 已释放底模与 LoRA 显存")
    rebuild_global_matrices(cfg, root, experts)
    logger.info("完成，结果目录 %s", root)
    return {"dry_run": False, "folds": target_folds, "results": results}


def freeze_config_copy(cfg: Phase1Config, dest_root: Path) -> str:
    payload = dump_run_config(cfg, extra={"frozen_at": utc_now()})
    dest = dest_root / "config.yaml"
    write_yaml(dest, payload)
    digest = sha256_json(payload)
    (dest_root / "config.yaml.sha256").write_text(digest + "\n", encoding="utf-8")
    say(f"🔒 已冻结 {dest} | sha256={digest[:12]}…")
    return digest


def judge_pilot(cfg: Phase1Config, results: dict[str, Any]) -> dict[str, Any]:
    """3 折过关规则：PassengerFerry / RescueVessels 必须 G0；至少 2 折 adapt_complete。"""
    required_g0 = list(cfg.pilot_required_g0_folds)
    g0_failed: list[str] = []
    adapt_ok: list[str] = []
    fallback: list[str] = []
    details: dict[str, Any] = {}
    for name, bundle in results.items():
        retrieve = bundle.get("retrieve") or {}
        weights = bundle.get("weights") or {}
        g0 = bool(bundle.get("g0_pass", retrieve.get("g0_pass")))
        status = str(weights.get("status") or "")
        g1 = status == "adapt_complete"
        details[name] = {
            "g0_pass": g0,
            "g0_better_than_zero": retrieve.get("g0_better_than_zero"),
            "g0_gap_1pct": retrieve.get("g0_gap_1pct"),
            "g1_pass": g1,
            "status": status or retrieve.get("status"),
            "gap": retrieve.get("gap"),
            "mse": weights.get("mse"),
            "mse_at_zero": weights.get("mse_at_zero", retrieve.get("mse_at_zero")),
            "mse_top1": weights.get("mse_top1", retrieve.get("mse_top1")),
            "mse_equal": weights.get("mse_equal"),
            "oracle": retrieve.get("oracle"),
            "w": weights.get("w"),
            "top_m": [
                item.get("class_name") for item in (retrieve.get("top_m") or [])
            ],
            "preregistered_hit": retrieve.get("preregistered_hit"),
        }
        if name in required_g0 and not g0:
            g0_failed.append(name)
        if g1:
            adapt_ok.append(name)
        elif status == "fallback_b4":
            fallback.append(name)

    promote = (not g0_failed) and (len(adapt_ok) >= int(cfg.pilot_min_adapt_complete))
    if g0_failed:
        reason = f"G0 未过关: {g0_failed}，不上 20 折"
    elif len(adapt_ok) < int(cfg.pilot_min_adapt_complete):
        reason = (
            f"adapt_complete 仅 {len(adapt_ok)} 折，少于 {cfg.pilot_min_adapt_complete}，不上 20 折"
        )
    else:
        reason = (
            f"3 折可用：G0 必过折 {required_g0} 已过关，"
            f"adapt_complete={adapt_ok}，fallback={fallback}"
        )
    return {
        "promote": promote,
        "reason": reason,
        "required_g0_folds": required_g0,
        "g0_failed": g0_failed,
        "adapt_complete": adapt_ok,
        "fallback_b4": fallback,
        "folds": details,
    }
