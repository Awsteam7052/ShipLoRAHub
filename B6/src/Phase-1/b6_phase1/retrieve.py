from __future__ import annotations

import time
from typing import Any

from .artifacts import format_loss, say
from .config import Phase1Config
from .data import LoRAExpert
from .engine import RetrievalEngine
from .lora_compose import compose_disabled
from .objective import SupportCache, evaluate_candidate, evaluate_mse


def relative_gap(mse_zero: float | None, best_loss: float | None, eps: float) -> float | None:
    if mse_zero is None or best_loss is None:
        return None
    return (float(mse_zero) - float(best_loss)) / (abs(float(mse_zero)) + float(eps))


def rank_rows(rows: list[dict[str, Any]], tie_break: str) -> list[dict[str, Any]]:
    if tie_break != "expert_id_asc":
        raise ValueError(f"未知 tie_break 规则: {tie_break}")

    def sort_key(row: dict[str, Any]) -> tuple:
        ok = row["status"] == "ok" and row["loss"] is not None
        loss = float(row["loss"]) if ok else float("inf")
        expert_id = int(row["expert_id"])
        name = str(row["candidate_class"])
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


def select_top_m(rows: list[dict[str, Any]], m: int) -> list[dict[str, Any]]:
    ranked = [row for row in rows if row.get("rank") not in ("", None)]
    ranked = sorted(ranked, key=lambda r: int(r["rank"]))
    return ranked[: int(m)]


def run_retrieve(
    cfg: Phase1Config,
    engine: RetrievalEngine,
    cache: SupportCache,
    target: LoRAExpert,
    candidates: list[LoRAExpert],
    experts_by_class: dict[str, LoRAExpert],
) -> dict[str, Any]:
    started = time.time()
    say(f"🧊 底模对照 mse(0) | 目标折 {target.class_name} 专家保持 disable")
    compose_disabled(engine)
    zero_result = evaluate_mse(engine, cache, cfg, fill_failed=False)
    if zero_result.status != "ok" or zero_result.loss is None:
        raise RuntimeError(f"mse(0) 失败: {zero_result.error}")
    mse_at_zero = float(zero_result.loss)
    say(f"   mse(0) = {format_loss(mse_at_zero)}")

    rows: list[dict[str, Any]] = []
    item_losses: dict[str, Any] = {"__zero__": {
        "status": zero_result.status,
        "mean_loss": mse_at_zero,
        "error": zero_result.error,
        "items": zero_result.item_losses,
    }}

    oracle: dict[str, Any] = {
        "enabled": bool(cfg.oracle_target),
        "class_name": target.class_name,
        "file": target.file_name,
        "scale": cfg.retrieve_scale,
        "loss": None,
        "gap": None,
        "status": "skipped",
        "error": "",
        "used_for_selection": False,
    }
    if cfg.oracle_target:
        say(f"🩺 目标专模诊断（不进 Top-M）| {target.class_name} scale={cfg.retrieve_scale}")
        try:
            engine.activate_lora_oracle(target, cfg.retrieve_scale)
            oracle_result = evaluate_candidate(engine, cache, cfg)
            oracle["status"] = oracle_result.status
            oracle["error"] = oracle_result.error
            oracle["loss"] = oracle_result.loss
            if oracle_result.status == "ok" and oracle_result.loss is not None:
                oracle["gap"] = relative_gap(mse_at_zero, float(oracle_result.loss), cfg.relative_gap_epsilon)
            item_losses["__oracle__"] = {
                "status": oracle_result.status,
                "mean_loss": oracle_result.loss,
                "error": oracle_result.error,
                "items": oracle_result.item_losses,
                "used_for_selection": False,
            }
            mark = "✅" if oracle_result.status == "ok" else "❌"
            say(
                f"   {mark} oracle mse={format_loss(oracle_result.loss)} "
                f"gap={format_loss(oracle.get('gap'))}"
            )
        except Exception as exc:
            oracle["status"] = "failed"
            oracle["error"] = f"{type(exc).__name__}: {exc}"
            say(f"   ❌ 目标专模诊断失败: {oracle['error']}")
        finally:
            compose_disabled(engine)

    for index, expert in enumerate(candidates, start=1):
        if expert.class_name == target.class_name:
            raise RuntimeError(f"{target.class_name}: 目标 LoRA 进入了候选评测，违反留一协议")
        cand_started = time.time()
        say(f"🔍 [{index:02d}/{len(candidates)}] {expert.class_name}  scale={cfg.retrieve_scale}")
        try:
            engine.activate_lora(expert, cfg.retrieve_scale)
            result = evaluate_candidate(engine, cache, cfg)
        except Exception as exc:
            from .objective import CandidateLossResult
            result = CandidateLossResult(None, "failed", f"{type(exc).__name__}: {exc}", [])
        finally:
            try:
                compose_disabled(engine)
            except Exception as clear_exc:
                say(f"⚠️  disable LoRA 失败: {clear_exc}")

        elapsed = time.time() - cand_started
        rows.append({
            "fold_id": target.class_name,
            "target_class": target.class_name,
            "expert_id": expert.expert_id,
            "candidate_class": expert.class_name,
            "file": expert.file_name,
            "sha256": expert.sha256,
            "loss": result.loss,
            "rank": "",
            "status": result.status,
            "error": result.error,
            "elapsed_sec": round(elapsed, 4),
        })
        item_losses[expert.class_name] = {
            "status": result.status,
            "mean_loss": result.loss,
            "error": result.error,
            "items": result.item_losses,
        }
        mark = "✅" if result.status == "ok" else "❌"
        say(f"   {mark} loss={format_loss(result.loss) or result.error}  ⏱️ {elapsed:.2f}s")

    rows = rank_rows(rows, cfg.tie_break)
    valid = [row for row in rows if row["status"] == "ok" and row["loss"] is not None]
    if cfg.require_all_candidates and len(valid) < cfg.expected_candidate_count:
        say(f"⚠️  有效候选 {len(valid)} < {cfg.expected_candidate_count}，仍按已成功项排序")
    if len(valid) < 1:
        raise RuntimeError(f"{target.class_name}: 19 个候选全部失败，无法检索")

    top_m = select_top_m(rows, cfg.M)
    if len(top_m) < cfg.M:
        say(f"⚠️  有效 Top 不足 M={cfg.M}，实际 {len(top_m)}")
    selected_experts = [experts_by_class[row["candidate_class"]] for row in top_m]

    best_loss = float(top_m[0]["loss"]) if top_m else None
    gap = relative_gap(mse_at_zero, best_loss, cfg.relative_gap_epsilon)
    better_than_zero = (
        best_loss is not None
        and float(best_loss) < float(mse_at_zero) - float(cfg.g1_mse_atol)
    )
    g0_gap_1pct = gap is not None and float(gap) >= float(cfg.g0_gap_1pct)
    if cfg.g0_better_than_zero:
        g0_pass = bool(better_than_zero)
    else:
        g0_pass = gap is not None and float(gap) >= float(cfg.g0_gap_threshold)
    retrieve_status = "retrieve_ok" if g0_pass else "retrieve_weak"

    mse_top1 = None
    mse_top1_b4 = None
    if selected_experts:
        if abs(float(cfg.top1_scale) - float(cfg.retrieve_scale)) <= 1e-12:
            mse_top1 = best_loss
            say(
                f"🥇 对照 mse(Top-1) 复用检索分 | {selected_experts[0].class_name} "
                f"w={cfg.top1_scale} → {format_loss(mse_top1)}"
            )
        else:
            say(f"🥇 对照 mse(Top-1) | {selected_experts[0].class_name} w={cfg.top1_scale}")
            try:
                engine.activate_lora(selected_experts[0], cfg.top1_scale)
                top1_result = evaluate_candidate(engine, cache, cfg)
                mse_top1 = top1_result.loss if top1_result.status == "ok" else best_loss
            finally:
                compose_disabled(engine)
        if abs(float(cfg.b4_reference_scale) - float(cfg.top1_scale)) > 1e-12:
            say(
                f"📎 B4 口径对照 | {selected_experts[0].class_name} "
                f"w={cfg.b4_reference_scale}"
            )
            try:
                engine.activate_lora(selected_experts[0], cfg.b4_reference_scale)
                b4_result = evaluate_candidate(engine, cache, cfg)
                mse_top1_b4 = b4_result.loss if b4_result.status == "ok" else None
            finally:
                compose_disabled(engine)
            say(f"   mse(Top-1, B4 {cfg.b4_reference_scale:g}) = {format_loss(mse_top1_b4)}")

    retrieve_time = time.time() - started
    expected = [str(x) for x in cfg.preregistered_neighbors.get(target.class_name, [])]
    hit = [name for name in expected if name in {e.class_name for e in selected_experts}]

    payload = {
        "protocol": cfg.protocol,
        "fold_id": target.class_name,
        "M": int(cfg.M),
        "candidate_order": [e.class_name for e in candidates],
        "ranking": [
            {
                "rank": row["rank"],
                "class_name": row["candidate_class"],
                "expert_id": row["expert_id"],
                "file": row["file"],
                "sha256": row["sha256"],
                "loss": row["loss"],
                "status": row["status"],
            }
            for row in rows
        ],
        "top_m": [
            {
                "rank": row["rank"],
                "class_name": row["candidate_class"],
                "expert_id": row["expert_id"],
                "file": row["file"],
                "sha256": row["sha256"],
                "loss": row["loss"],
                "retrieve_scale": cfg.retrieve_scale,
            }
            for row in top_m
        ],
        "mse_at_zero": mse_at_zero,
        "mse_top1": mse_top1,
        "mse_top1_b4": mse_top1_b4,
        "retrieve_scale": cfg.retrieve_scale,
        "top1_scale": cfg.top1_scale,
        "b4_reference_scale": cfg.b4_reference_scale,
        "gap": gap,
        "g0_better_than_zero": better_than_zero,
        "g0_gap_1pct": g0_gap_1pct,
        "g0_pass": g0_pass,
        "oracle": oracle,
        "retrieve_time_sec": round(retrieve_time, 4),
        "status": retrieve_status,
        "preregistered": expected,
        "preregistered_hit": hit,
        "valid_candidate_count": len(valid),
        "failed_candidates": [row["candidate_class"] for row in rows if row["status"] != "ok"],
    }
    gap_text = format_loss(gap) if gap is not None else "?"
    flag = "🟢" if g0_pass else "🟡"
    say(
        f"{flag} G0 {retrieve_status} | minL<mse(0)={better_than_zero} | "
        f"gap={gap_text} | gap>=1%={g0_gap_1pct} | Top-{len(top_m)}="
        + ", ".join(e.class_name for e in selected_experts)
    )
    if expected:
        say(f"📌 预注册命中 {len(hit)}/{len(expected)}: {hit or '无'}")
    if oracle.get("loss") is not None:
        say(
            f"🩺 oracle vs 冠军: {format_loss(oracle['loss'])} vs {format_loss(best_loss)} "
            f"| 仅诊断"
        )
    return {
        "rows": rows,
        "item_losses": item_losses,
        "selected_experts": selected_experts,
        "payload": payload,
        "mse_at_zero": mse_at_zero,
        "mse_top1": mse_top1,
        "mse_top1_b4": mse_top1_b4,
        "gap": gap,
        "retrieve_time_sec": retrieve_time,
    }
